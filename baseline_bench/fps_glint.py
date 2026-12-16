"""
FPS of a GLINT run (its own code and environment: run from the GLINT folder).

    python fps_glint.py --prepared <run>/_prepared --checkpoint <run>/checkpoints/latest.pt --ratio 1.0 --out fps.json

The views are glint.evaluate_dataset's: GlintDataset.from_config(<prepared>/config.yaml, split='val') at --ratio (the
ratio the run trained at), without the training-only inputs (sky masks, neighbours, priors). Timed per view, as
evaluate_dataset renders one image: render_glint_transport(camera, checkpoint, OptiX tracer). Moving the sample to the
GPU is outside the timed region.
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

import torch

import fps_common


def main():
    cli = ArgumentParser()
    cli.add_argument('--prepared', required=True, type=Path)
    cli.add_argument('--checkpoint', required=True, type=Path)
    cli.add_argument('--ratio', required=True, type=float)
    cli.add_argument('--out', required=True)
    cli.add_argument('--label', default='GLINT')
    cli.add_argument('--warmup', type=int, default=1)
    cli.add_argument('--repeats', type=int, default=3)
    opts = cli.parse_args()

    from glint.checkpoint import load_glint_checkpoint
    from glint.dataset import GlintDataset
    from glint.optix_backend import OptixSurfelTracer
    from glint.transport import render_glint_transport

    dataset = GlintDataset.from_config(opts.prepared / 'config.yaml', split='val', load_sky_mask=False, load_neighbors=False,
                                       load_stable_normal=False, diffren_params=(), ratio=opts.ratio, data_root=opts.prepared)
    samples = [dataset[i] for i in range(len(dataset))]  # CPU; moved to the GPU per view, untimed
    device = torch.device('cuda')
    checkpoint = load_glint_checkpoint(opts.checkpoint, device=device, trust_checkpoint=True)
    tracer = OptixSurfelTracer(ray_chunk_size=0)
    tracer.eval()

    def prepare(sample):
        return sample.to(device)

    def run(sample):
        render_glint_transport(sample.camera, checkpoint, tracer, render_transmission_direct=False)

    height, width = samples[0].rgb.shape[:2]
    with torch.inference_mode():
        fps_common.measure(opts.label, samples, run, (width, height), opts.out, prepare=prepare, warmup=opts.warmup,
                           repeats=opts.repeats, extra={'method': 'GLINT', 'model': str(opts.checkpoint), 'ratio': opts.ratio})


if __name__ == '__main__':
    sys.exit(main())
