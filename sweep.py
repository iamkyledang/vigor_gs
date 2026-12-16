"""
VIGOR-GS Step 4a: plane sweep for the transmission depth behind the glass (utils/parallax.py), for every training view.

    python sweep.py -m <model> [--sweep_hypotheses 64] [--sweep_offsets 2,4,6,8]

Needs <model>/interface/ (Phase I-a) and <model>/glass_geometry.json. Writes <model>/sweep/<image>.pt (crop box and
float16 crops: depth, confidence c, target T~ in linear RGB, glass region), sweep/summary.json (per-view and mean
confidence, sigma, the Phase I iteration it was made from) and sweep/preview/<image>.png (image | target | c).
"""

import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams, SweepParams, load_model_args
from scene import Scene
from utils.color_utils import linear2srgb
from utils.glass_geometry import first_hit
from utils.model_io import direct_pass_for, load_glass, load_interface, occlusion_settings
from utils.parallax import sweep_view

SWEEP = 'sweep'


def sweep_summary(model_path):
    path = os.path.join(model_path, SWEEP, 'summary.json')
    return json.load(open(path)) if os.path.exists(path) else None


def load_sweep(model_path):
    """{image_name: record} of a finished sweep, or {} (records are on the CPU)."""
    summary = sweep_summary(model_path)
    if summary is None:
        return {}
    folder = os.path.join(model_path, SWEEP)
    return {name: torch.load(os.path.join(folder, name + '.pt')) for name in summary['views']}


def _preview(path, cam, record):
    y0, y1, x0, x1 = record['box']
    image = linear2srgb(cam.original_linear[:, y0:y1, x0:x1]).clamp(0, 1).cpu()
    target = linear2srgb(record['target'].float()).clamp(0, 1)
    confidence = record['confidence'].float()[None].repeat(3, 1, 1)
    row = torch.cat([image, target, confidence], 2).permute(1, 2, 0).numpy()
    Image.fromarray((row * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def run(model_args, pipe, params):
    scene = Scene(model_args, load_clean=False)
    field, deformation, iteration = load_interface(model_args, scene)
    patches, record = load_glass(model_args)
    settings = record.get('settings', {'ablate_occlusion': True})
    direct_pass = direct_pass_for(field, deformation, pipe, patches, settings, capacity=1)
    cameras = scene.getTrainCameras()
    offsets = [int(k) for k in str(params.sweep_offsets).split(',') if k.strip()]
    offsets = sorted({sign * k for k in offsets for sign in (-1, 1)})
    folder = os.path.join(model_args.model_path, SWEEP)
    os.makedirs(os.path.join(folder, 'preview'), exist_ok=True)
    views, stats = [], {}
    preview_every = max(1, len(cameras) // 6)
    for index, cam in enumerate(tqdm(cameras, desc='Plane sweep')):
        direct = direct_pass(cam)
        geometry = first_hit(cam, patches, pipe.ray_epsilon, occlusion_settings(settings, direct), direct.get('glass_map'))
        neighbours = [cameras[index + k] for k in offsets if 0 <= index + k < len(cameras)]
        out = sweep_view(cam, neighbours, geometry, direct['depth'][0], direct['alpha'][0], params.sweep_far * scene.extent,
                         params.sweep_hypotheses, params.sweep_percentile, params.sweep_window)
        if out is None:
            continue
        torch.save(out, os.path.join(folder, cam.image_name + '.pt'))
        views.append(cam.image_name)
        stats[cam.image_name] = {k: out[k] for k in ('sigma', 'mean_confidence', 'low_confidence', 'evidence')}
        if index % preview_every == 0:
            _preview(os.path.join(folder, 'preview', cam.image_name + '.png'), cam, out)
    summary = {'iteration': iteration, 'views': views, 'per_view': stats, 'settings': vars(params),
               'mean_confidence': float(np.mean([s['mean_confidence'] for s in stats.values()])) if stats else None,
               'low_confidence': float(np.mean([s['low_confidence'] for s in stats.values()])) if stats else None}
    with open(os.path.join(folder, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    return summary


def parse(argv, known=False):
    parser = ArgumentParser(description='VIGOR-GS Step 4a: plane sweep for the transmission behind the glass')
    model, pipeline, sweep = ModelParams(parser, sentinel=True), PipelineParams(parser), SweepParams(parser)
    args, unknown = parser.parse_known_args(argv) if known else (parser.parse_args(argv), [])
    if not args.model_path:
        parser.error('-m is required')
    model_args = model.extract(args)
    model_args.model_path = os.path.abspath(model_args.model_path)
    return load_model_args(model_args), pipeline.extract(args), sweep.extract(args)


def main(argv=None, known=False):
    model_args, pipe, params = parse(sys.argv[1:] if argv is None else argv, known)
    summary = run(model_args, pipe, params)
    print(f'[ INFO ] plane sweep: {len(summary["views"])} views with glass, mean confidence {summary["mean_confidence"]}, '
          f'low-confidence share {summary["low_confidence"]}')


if __name__ == '__main__':
    main()
