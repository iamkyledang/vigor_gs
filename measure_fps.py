"""
Render speed (FPS) of the ablation runs, measured again on one GPU, every variant the same way, and written over the
FPS the runs held: render_stats.json (test/<method>: fps, mean_ms, gpu, ...; the earlier timing is kept once under
'previous') and the 'FPS' of results.json, so ablations.py --report shows the new values. No renders are written and
no other metric changes (per_view.json is not touched).

    python measure_fps.py --root <runs> --data <vigor_gs_data> [--scenes vsgd,wayve,3dfront] [--only full,...]
                          [--repeats 3] [--warmup 1] [--force] [--profile kaggle_t4]

Why: the FPS of the ablation report comes from the GPU each run was rendered on (Kaggle / Colab T4 for most, the lab
RTX PRO 6000 for 3dfront/no_separation), so the column mixes GPUs. Here every variant is rendered on the GPU this runs
on, with the same timing as render.py: CUDA events around the render of one test view (the composite, or the direct
image of no_separation), loading and saving excluded, every frame rendered (no cache). On top of render.py's single
pass: `--warmup` untimed passes over the test views first, then `--repeats` timed passes; FPS = 1000 / mean ms over all
timed frames.

What is rendered (the state that was scored, ablations.py):
    full, no_virtual_camera, fixed_f0, no_factorization   render.py's composite after the joint stage (test/joint_<P2>)
    no_joint             full's Phase II model (interface/latest.pth + reflection/latest.pth, test/ours_<P2>)
    no_reflection_field  train_no_reflection_field.py's composite after its joint stage: G_I of joint/interface.pth,
                         mirrored and rendered every frame, alpha of joint/alpha.pth (test/joint_<P2>)
    no_separation        the direct image of Phase I (test/direct_<P1>)

Needs per run: config.json, glass_geometry.json and the .pth files above (render.py's), and the scenes under --data
(the scene path recorded in a run's config is replaced by --data's, so runs trained elsewhere load here).

Writes <root>/<scene>/<variant>/fps_<gpu>.json (a run that has it is not measured again, unless --force; its value
is still written over the run's FPS) and, next to <root>, fps_<gpu>.md / fps_<gpu>.csv: one row per run with this
GPU's FPS and the FPS the run had before (and its GPU). no_joint is the Phase II model of full: its FPS is also
written to full's test/ours_<P2> entry (the same model).
Other programs on the GPU slow the frames down: the GPU's utilization and memory in use before each run are recorded.
"""

import csv
import gc
import json
import re
import subprocess
import sys
import time
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np

import ablations
import hypothesis_common as hc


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


def model_args_for(model, scene):
    """render.py's model settings of a run, with this machine's scene folder and the plan's resolution."""
    from arguments import ModelParams, load_model_args

    parser = ArgumentParser()
    params = ModelParams(parser, sentinel=True)
    source, resolution = hc.SCENES[scene]
    args = params.extract(parser.parse_args(['-m', str(model), '-s', str(source), '-r', str(resolution)]))
    args.model_path = str(Path(model).resolve())
    return load_model_args(args)


def composite_frames(model, scene, joint):
    """render.py's composite: the joint stage's interface and reflection (joint=True) or the Phase II model."""
    import render
    from gaussian_renderer.composition import render_composite
    from scene import Scene
    from utils.model_io import direct_pass_for, load_glass, load_interface

    model_args = model_args_for(model, scene)
    world = Scene(model_args, load_clean=False)
    interface, interface_deformation, _ = load_interface(model_args, world, joint=joint)
    patches, glass_record = load_glass(model_args)
    reflection, reflection_deformation, (optical, constant, reflectance), config, _ = render.load_reflection(
        model_args, world, len(patches), joint=joint)
    settings = glass_record.get('settings', {'ablate_occlusion': True})
    direct_pass = direct_pass_for(interface, interface_deformation, config, patches, settings, capacity=1)

    def frame(cam):
        return render_composite(cam, direct_pass(cam), reflection, reflection_deformation, patches, settings, config, config,
                                optical, constant, reflectance=reflectance)['composite']

    return world.getTestCameras(), frame


def direct_frames(model, scene):
    """render.py --direct_only: the direct image of Phase I (no_separation)."""
    from gaussian_renderer.interface import render_interface
    from scene import Scene
    from utils.model_io import load_interface

    model_args = model_args_for(model, scene)
    world = Scene(model_args, load_clean=False)
    interface, interface_deformation, _ = load_interface(model_args, world, joint=False)
    pipe = Namespace(depth_ratio=json.loads((Path(model) / 'interface' / 'config.json').read_text())['depth_ratio'], debug=False)

    def frame(cam):
        return render_interface(cam, interface, interface_deformation, pipe)['direct']

    return world.getTestCameras(), frame


def mirrored_frames(model, scene, spec, schedule):
    """train_no_reflection_field.py's test render after its joint stage (render_test with LiveMirroredInterface)."""
    import torch
    import train_reflection
    from gaussian_renderer.composition import build_blend
    from scene import Scene
    from scene.deformation import Deformation
    from scene.gaussian_model import interface_field
    from train_no_reflection_field import LiveMirroredInterface, compose, reflection_of
    from utils.checkpoint_utils import load_checkpoint, restore_phase
    from utils.model_io import direct_pass_for, load_glass

    root = Path(model)
    argv = hc.reflection_argv(scene, model, spec, schedule) + ['-s', str(hc.SCENES[scene][0])]  # the run's own Phase II flags
    model_args, pipe, params, _, _ = train_reflection.parse(argv, known=True)
    world = Scene(model_args, load_clean=False)
    patches, record = load_glass(model_args)
    settings = record.get('settings', {'ablate_occlusion': True})
    field, scale_dim = interface_field(model_args)
    deformation = Deformation(scale_dim, model_args, world.center, world.extent, static=model_args.static_interface)
    restore_phase(load_checkpoint(str(root / 'joint' / 'interface.pth')), field, deformation)
    blend = [module.cuda() if module is not None else None for module in build_blend(params, world.center, world.extent, len(patches))]
    state = torch.load(root / 'joint' / 'alpha.pth', map_location='cpu', weights_only=False)
    for name, module in zip(('optical', 'constant', 'reflectance'), blend):
        if module is not None:
            if name in state['modules']:
                module.load_state_dict(state['modules'][name])
            module.eval().requires_grad_(False)
    mirrored = LiveMirroredInterface(field, deformation, patches, settings.get('glass_margin', 0.0))
    direct_pass = direct_pass_for(field, deformation, pipe, patches, settings, capacity=1)

    def no_cache(cam, geometry):
        return reflection_of(cam, geometry, mirrored, patches)

    def frame(cam):
        return compose(cam, direct_pass, no_cache, patches, settings, params, pipe, blend)['composite']

    return world.getTestCameras(), frame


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


def measure(root, scene, name, warmup, repeats):
    """One run: which model and state is rendered, then the timing. Returns the record written to fps_<gpu>.json."""
    import torch

    spec = ablations.VARIANTS[name]
    schedule = hc.scene_schedule(ablations.STATE['schedule'], scene)
    method = hc.method_name(spec, schedule)
    if spec.results_of:  # no_joint: the Phase II model of full (the no_joint folder holds no weights)
        model, mode = Path(root) / scene / spec.results_of, 'composite_phase2'
        cameras, frame = composite_frames(model, scene, joint=False)
    elif spec.phase1_only:
        model, mode = Path(root) / scene / name, 'direct'
        cameras, frame = direct_frames(model, scene)
    elif spec.alpha_only:
        if not spec.joint:
            raise SystemExit('only the joint stage of no_reflection_field is measured (the scored state of this suite)')
        model, mode = Path(root) / scene / name, 'mirrored_joint'
        cameras, frame = mirrored_frames(model, scene, spec, schedule)
    else:
        model, mode = Path(root) / scene / name, 'composite_joint' if spec.joint else 'composite_phase2'
        cameras, frame = composite_frames(model, scene, joint=spec.joint)
    if not cameras:
        raise RuntimeError(f'{scene}: no test views')
    load = gpu_load()
    torch.cuda.reset_peak_memory_stats()
    passes = time_frames(cameras, frame, warmup, repeats)
    timed = np.concatenate([np.asarray(p) for p in passes])
    stats_path = Path(root) / scene / name / 'render_stats.json'
    reported = json.loads(stats_path.read_text()).get('test', {}).get(method, {}) if stats_path.exists() else {}
    reported = reported.get('previous', reported)  # the value before any overwrite by this script
    return {
        'scene': scene, 'variant': name, 'method': method, 'mode': mode, 'model': str(model),
        'gpu': torch.cuda.get_device_name(), 'frames': len(cameras), 'warmup_passes': warmup, 'timed_passes': repeats,
        'mean_ms': float(timed.mean()), 'fps': 1000.0 / float(timed.mean()),
        'median_ms': float(np.median(timed)), 'std_ms': float(timed.std()),
        'fps_per_pass': [1000.0 / float(np.mean(p)) for p in passes],
        'peak_vram_mb': torch.cuda.max_memory_allocated() / 2**20, 'gpu_before': load,
        'measured': time.strftime('%Y-%m-%d %H:%M:%S %z'),
        'reported_fps': reported.get('fps'), 'reported_gpu': reported.get('gpu'),
    }


def overwrite_fps(root, record):
    """The measured timing over the run's render_stats.json test/<method> and the FPS of its results.json; for no_joint
    also over full's test/ours_<P2> (the same Phase II model). The first earlier timing is kept under 'previous'."""
    folders = [Path(root) / record['scene'] / record['variant']]
    if record['mode'] == 'composite_phase2' and Path(record['model']).resolve() != folders[0].resolve():
        folders.append(Path(record['model']))  # no_joint -> full
    timing = {'frames': record['frames'], 'mean_ms': record['mean_ms'], 'fps': record['fps'], 'gpu': record['gpu'],
              'peak_vram_mb': record['peak_vram_mb'], 'source': f'measure_fps.py {record["measured"]} '
              f'({record["warmup_passes"]} warm-up + {record["timed_passes"]} timed passes)'}
    method = record['method']
    for folder in folders:
        stats_path, results_path = folder / 'render_stats.json', folder / 'results.json'
        stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        old = (stats.get('test') or {}).get(method) or {}
        previous = old.get('previous') or ({k: v for k, v in old.items() if k != 'previous'} or None)
        stats.setdefault('test', {})[method] = {**timing, 'previous': previous}
        hc.write_json_atomic(stats_path, stats)
        results = json.loads(results_path.read_text()) if results_path.exists() else {}
        if method in results:
            results[method]['FPS'] = record['fps']
            hc.write_json_atomic(results_path, results)
        else:
            print(f'[fps] {folder}: no {method} in results.json; only render_stats.json updated', flush=True)


def write_tables(root, records, slug, gpu):
    """fps_<gpu>.md and fps_<gpu>.csv next to the runs folder."""
    out = Path(root).parent
    columns = ('scene', 'variant', 'method', 'frames', 'fps', 'mean_ms', 'std_ms', 'reported_fps', 'reported_gpu')
    with open(out / f'fps_{slug}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    lines = [f'# Render FPS of the ablations on {gpu}', '',
             f'Written {time.strftime("%Y-%m-%d %H:%M")} by measure_fps.py. Every run rendered on this GPU, the same way '
             '(CUDA events around one test-view render, untimed warm-up pass, then timed passes; FPS = 1000 / mean ms). '
             'These values replace the runs\' FPS (render_stats.json, results.json); "Previous FPS" is what they held before, '
             'measured on the GPU named next to it.', '',
             '| Scene | Variant | Folder | Views | FPS | ms / frame (± std) | Previous FPS | Previous GPU |', '|---|---|---|---|---|---|---|---|']
    for r in records:
        reported = '—' if r.get('reported_fps') is None else f'{r["reported_fps"]:.3f}'
        lines.append(f'| {r["scene"]} | {r["variant"]} | {r["method"]} | {r["frames"]} | {r["fps"]:.3f} | '
                     f'{r["mean_ms"]:.1f} ± {r["std_ms"]:.1f} | {reported} | {r.get("reported_gpu") or "—"} |')
    busy = [r for r in records if (r.get('gpu_before') or {}).get('utilization_percent', 0) > 10]
    if busy:
        lines += ['', 'Warning: the GPU was busy (utilization > 10 %) before ' + ', '.join(f'{r["scene"]}/{r["variant"]}' for r in busy)
                  + '; another program may have slowed these frames. Measure them again with --force when the GPU is free.']
    (out / f'fps_{slug}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)
    print(f'[fps] tables: {out / f"fps_{slug}.md"}, {out / f"fps_{slug}.csv"}', flush=True)


def main(argv=None):
    parser = ArgumentParser(description='Render FPS of the ablation runs, measured again on this GPU')
    parser.add_argument('--root', required=True, help='the runs folder (<scene>/<variant>/)')
    parser.add_argument('--data', required=True, help='folder holding VSGD/0758, WayveScene101/scene_001, 3D-FRONT-T/scene_1')
    parser.add_argument('--profile', default='kaggle_t4', choices=sorted(ablations.PROFILES))
    parser.add_argument('--scenes', default=','.join(ablations.ALL_SCENES))
    parser.add_argument('--only', default='', help='comma-separated subset of the variants')
    parser.add_argument('--warmup', type=int, default=1, help='untimed passes over the test views first')
    parser.add_argument('--repeats', type=int, default=3, help='timed passes over the test views')
    parser.add_argument('--force', action='store_true', help='measure again runs that already have fps_<gpu>.json')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.repeats < 1 or args.warmup < 0:
        parser.error('--repeats must be at least 1 and --warmup at least 0')

    import torch

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available')
    root = Path(args.root).resolve()
    ablations.apply_profile(args.profile, root, args.data)
    names = [n for n in ablations.NAMES if not args.only or n in args.only.split(',')]
    scenes = [s for s in args.scenes.split(',') if s]
    gpu = torch.cuda.get_device_name()
    slug = gpu_slug(gpu)
    print(f'[fps] {gpu}; {len(scenes)} scenes x {len(names)} variants; warm-up {args.warmup}, timed passes {args.repeats}', flush=True)

    records, failed = [], []
    for scene in scenes:
        for name in names:
            path = root / scene / name / f'fps_{slug}.json'
            if path.exists() and not args.force:
                records.append(json.loads(path.read_text()))
                overwrite_fps(root, records[-1])
                print(f'[fps] {scene}/{name}: measured before ({records[-1]["fps"]:.3f} FPS), not measured again', flush=True)
                continue
            print(f'[fps] {scene}/{name} ...', flush=True)
            try:
                record = measure(root, scene, name, args.warmup, args.repeats)
            except (Exception, SystemExit) as error:  # noqa: BLE001  (a missing file of one run must not stop the others)
                failed.append(f'{scene}/{name}: {type(error).__name__}: {error}')
                print(f'[fps] {scene}/{name} FAILED: {type(error).__name__}: {error}', flush=True)
                continue
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            hc.write_json_atomic(path, record)
            overwrite_fps(root, record)
            records.append(record)
            print(f'[fps] {scene}/{name}: {record["fps"]:.3f} FPS ({record["mean_ms"]:.1f} ± {record["std_ms"]:.1f} ms, '
                  f'{record["frames"]} views x {args.repeats}); report had {record["reported_fps"]} on {record["reported_gpu"]}', flush=True)
    if records:
        write_tables(root, records, slug, gpu)
    if failed:
        print('[fps] failed:\n  ' + '\n  '.join(failed), flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
