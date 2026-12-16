"""
Render speed (FPS) of trained VIGOR-GS models (the main runs, output/<model>/), measured again on this GPU.

    python measure_fps_main.py output/vsgd_0758_r1_v2 output/wayvescene101_scene_001_r2_v2 output/3dfrontt_scene_1_r1_v2
                               [--resolution N] [--warmup 1] [--repeats 3] [--force]

What is timed is exactly render.py's test pass, the state results.json scores (test/ours_<iteration>): the composite of
the joint stage's interface and reflection when joint/ exists (render.py's load_interface(joint=True) and
load_reflection), every frame rendered (direct pass not cached), CUDA events around the render call of one test view,
loading and saving excluded. On top of render.py's single pass: `--warmup` untimed passes over the test views, then
`--repeats` timed passes; FPS = 1000 / mean ms over all timed frames (the same timing as measure_fps.py, the
ablations' FPS). Only functions that render.py itself uses are called, so this runs on the code the model was
rendered with.

--resolution N renders the test views at another -r than the model's (e.g. VSGD trained at -r 1, timed at the -r 2
size of a baseline table). The record is then kept apart (fps_<gpu>_r<N>.json) and results.json is not touched. At the
model's own resolution the timing is also written over render_stats.json test/ours_<iteration> (the earlier timing is
kept once under 'previous') and the 'FPS' of results.json. No renders are written; no other metric changes.

Writes <model>/fps_<gpu>[_r<N>].json per model (not measured again unless --force) and, next to the models,
fps_main_<gpu>[_r<N>].md: one row per model with this GPU's FPS and the FPS the model had before.
Other programs on the GPU slow the frames down: the GPU's utilization and memory in use before each run are recorded.
"""

import gc
import json
import os
import re
import subprocess
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def gpu_slug(name):
    """'NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition' -> 'nvidia_rtx_pro_6000_blackwell_max_q_workstation_edition'."""
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def gpu_load():
    """Utilization (%) and memory in use (MB) of the GPU before a measurement, from nvidia-smi (None if unavailable)."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                             text=True, capture_output=True, timeout=30).stdout.strip().splitlines()[0]
        utilization, memory = (float(v) for v in out.split(','))
        return {'utilization_percent': utilization, 'memory_used_mb': memory}
    except Exception:  # noqa: BLE001  (a missing or odd nvidia-smi only loses this note)
        return None


def write_json_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def model_args_for(model, resolution=None):
    """render.py's model settings: the saved config of the model, -r replaced when `resolution` is given."""
    from arguments import ModelParams, load_model_args

    parser = ArgumentParser()
    params = ModelParams(parser, sentinel=True)
    argv = ['-m', str(model)] + (['-r', str(resolution)] if resolution else [])
    args = params.extract(parser.parse_args(argv))
    args.model_path = str(Path(model).resolve())
    return load_model_args(args)


def composite_frames(model_args):
    """render.py's test pass without saving: (test cameras, frame(cam) -> composite, method name ours_<iteration>)."""
    from gaussian_renderer.composition import render_composite
    from render import load_reflection
    from scene import Scene
    from utils.model_io import direct_pass_for, load_glass, load_interface

    world = Scene(model_args, load_clean=False)
    interface, interface_deformation, _ = load_interface(model_args, world, joint=True)
    patches, glass_record = load_glass(model_args)
    reflection, reflection_deformation, (optical, constant, reflectance), config, iteration = load_reflection(model_args, world, len(patches))
    settings = glass_record.get('settings', {'ablate_occlusion': True})
    direct_pass = direct_pass_for(interface, interface_deformation, config, patches, settings, capacity=1)  # every frame rendered

    def frame(cam):
        return render_composite(cam, direct_pass(cam), reflection, reflection_deformation, patches, settings, config, config,
                                optical, constant, reflectance=reflectance)['composite']

    return world.getTestCameras(), frame, f'ours_{iteration}'


def time_frames(cameras, frame, warmup, repeats):
    """Per-frame CUDA-event times (ms) of `repeats` passes over the views, after `warmup` untimed passes."""
    import torch

    with torch.no_grad():
        for _ in range(warmup):
            for cam in cameras:
                frame(cam)
            torch.cuda.synchronize()
        passes = []
        for _ in range(repeats):
            milliseconds = []
            for cam in cameras:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                frame(cam)
                end.record()
                torch.cuda.synchronize()
                milliseconds.append(begin.elapsed_time(end))
            passes.append(milliseconds)
    return passes


def measure(model, resolution, warmup, repeats):
    import torch

    model_args = model_args_for(model, resolution)
    cameras, frame, method = composite_frames(model_args)
    if not cameras:
        raise RuntimeError(f'{model}: no test views')
    width, height = cameras[0].image_width, cameras[0].image_height
    load = gpu_load()
    torch.cuda.reset_peak_memory_stats()
    passes = time_frames(cameras, frame, warmup, repeats)
    timed = np.concatenate([np.asarray(p) for p in passes])
    stats_path = Path(model) / 'render_stats.json'
    reported = json.loads(stats_path.read_text()).get('test', {}).get(method, {}) if stats_path.exists() else {}
    reported = reported.get('previous', reported)  # the value before any overwrite by this script
    return {
        'model': str(Path(model).resolve()), 'method': method, 'resolution': model_args.resolution, 'size': [width, height],
        'gpu': torch.cuda.get_device_name(), 'frames': len(cameras), 'warmup_passes': warmup, 'timed_passes': repeats,
        'mean_ms': float(timed.mean()), 'fps': 1000.0 / float(timed.mean()),
        'median_ms': float(np.median(timed)), 'std_ms': float(timed.std()),
        'fps_per_pass': [1000.0 / float(np.mean(p)) for p in passes],
        'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20, 'gpu_before': load,
        'measured': time.strftime('%Y-%m-%d %H:%M:%S %z'),
        'reported_fps': reported.get('fps'), 'reported_gpu': reported.get('gpu'),
    }


def overwrite_fps(model, record):
    """The timing over render_stats.json test/<method> (earlier timing kept once under 'previous') and results.json FPS."""
    folder, method = Path(model), record['method']
    timing = {'frames': record['frames'], 'mean_ms': record['mean_ms'], 'fps': record['fps'], 'gpu': record['gpu'],
              'peak_vram_mb': record['peak_vram_mb'], 'source': f'measure_fps_main.py {record["measured"]} '
              f'({record["warmup_passes"]} warm-up + {record["timed_passes"]} timed passes)'}
    stats_path, results_path = folder / 'render_stats.json', folder / 'results.json'
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    old = (stats.get('test') or {}).get(method) or {}
    previous = old.get('previous') or ({k: v for k, v in old.items() if k != 'previous'} or None)
    stats.setdefault('test', {})[method] = {**timing, 'previous': previous}
    write_json_atomic(stats_path, stats)
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    if method in results:
        results[method]['FPS'] = record['fps']
        write_json_atomic(results_path, results)
    else:
        print(f'[fps] {folder}: no {method} in results.json; only render_stats.json updated', flush=True)


def write_table(out, records, gpu):
    lines = [f'# Render FPS of the main runs on {gpu}', '',
             f'Written {time.strftime("%Y-%m-%d %H:%M")} by measure_fps_main.py: render.py\'s test pass (joint-stage composite, '
             'every frame rendered), CUDA events around one test-view render, untimed warm-up pass(es), then timed passes; '
             'FPS = 1000 / mean ms. "Previous FPS" is the single-pass timing render.py wrote when the model was scored.', '',
             '| Model | Folder | -r | Size | Views | FPS | ms / frame (± std) | Previous FPS |', '|---|---|---|---|---|---|---|---|']
    for r in records:
        previous = '—' if r.get('reported_fps') is None else f'{r["reported_fps"]:.3f}'
        lines.append(f'| {Path(r["model"]).name} | {r["method"]} | {r["resolution"]} | {r["size"][0]}x{r["size"][1]} | {r["frames"]} | '
                     f'{r["fps"]:.3f} | {r["mean_ms"]:.1f} ± {r["std_ms"]:.1f} | {previous} |')
    busy = [r for r in records if (r.get('gpu_before') or {}).get('utilization_percent', 0) > 10]
    if busy:
        lines += ['', 'Warning: the GPU was busy (utilization > 10 %) before ' + ', '.join(Path(r['model']).name for r in busy)
                  + '; another program may have slowed these frames. Measure them again with --force when the GPU is free.']
    out.write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(f'[fps] table: {out}', flush=True)


def main(argv=None):
    parser = ArgumentParser(description='Render FPS of trained VIGOR-GS models, measured again on this GPU')
    parser.add_argument('models', nargs='+', help='model folders (output/<model>)')
    parser.add_argument('--resolution', type=int, default=None, help="-r to render at (default: each model's own)")
    parser.add_argument('--warmup', type=int, default=1, help='untimed passes over the test views first')
    parser.add_argument('--repeats', type=int, default=3, help='timed passes over the test views')
    parser.add_argument('--force', action='store_true', help='measure again models that already have their fps json')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.repeats < 1 or args.warmup < 0:
        parser.error('--repeats must be at least 1 and --warmup at least 0')

    import torch

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available')
    gpu = torch.cuda.get_device_name()
    slug = gpu_slug(gpu)
    suffix = f'_r{args.resolution}' if args.resolution else ''
    print(f'[fps] {gpu}; {len(args.models)} models; warm-up {args.warmup}, timed passes {args.repeats}', flush=True)

    records, failed = [], []
    for model in args.models:
        model = Path(model).resolve()
        own = json.loads((model / 'config.json').read_text()).get('resolution')
        native = args.resolution is None or args.resolution == own
        path = model / f'fps_{slug}{"" if native else suffix}.json'
        if path.exists() and not args.force:
            records.append(json.loads(path.read_text()))
            print(f'[fps] {model.name}: measured before ({records[-1]["fps"]:.3f} FPS), not measured again', flush=True)
        else:
            print(f'[fps] {model.name} ...', flush=True)
            try:
                record = measure(model, args.resolution, args.warmup, args.repeats)
            except (Exception, SystemExit) as error:  # noqa: BLE001  (one model's missing file must not stop the others)
                failed.append(f'{model.name}: {type(error).__name__}: {error}')
                print(f'[fps] {model.name} FAILED: {type(error).__name__}: {error}', flush=True)
                continue
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            write_json_atomic(path, record)
            records.append(record)
            print(f'[fps] {model.name}: {record["fps"]:.3f} FPS ({record["mean_ms"]:.1f} ± {record["std_ms"]:.1f} ms, '
                  f'{record["frames"]} views x {args.repeats}, {record["size"][0]}x{record["size"][1]}); '
                  f'render.py had {record["reported_fps"]}', flush=True)
        if native:
            overwrite_fps(model, records[-1])
    if records:
        write_table(Path(args.models[0]).resolve().parent / f'fps_main_{slug}{suffix}.md', records, gpu)
    if failed:
        print('[fps] failed:\n  ' + '\n  '.join(failed), flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
