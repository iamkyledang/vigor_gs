"""
VIGOR-GS on this laptop (RTX 3060 Laptop, 6 GB): the three scenes, `full` and the five ablations of
run_ablations.MAIN_SUITE, with a shortened iteration schedule per scene (SCENES).

    source setup_local.sh --env                       # CUDA 11.7, gcc-11, caches off /home
    python local_run.py --dry_run                     # iterations and commands; nothing runs
    python local_run.py --variants full               # the full run of every scene
    python local_run.py                               # everything (fulls of all scenes first, then the ablations)
    nohup python local_run.py > output/local/run.log 2>&1 &

Length. The iteration counts in SCENES are rough estimates for a `full` run of about 1-2 hours per scene on this
laptop. The ablations use the same count (they must, to be comparable), so each adds its own time on top: about the
same as a full run for no_factorization, less for the others. `--iterations N` overrides every scene.

What runs. For every scene, `full` (Phase I -> glass patches -> Phase II -> test renders with components -> metrics)
and then each ablation. As in run_ablations.py, an ablation that changes only Phase II or the glass selection copies
the Phase I of `full`, so its difference from `full` comes from that change alone; `no_separation` and
`no_factorization` train their own Phase I with the same schedule. All variants of a scene use the same schedule:
a shorter ablation would not be comparable with its reference.

Schedule. Both phases get the same iteration count N (SCENES). Every iteration-based setting of the 30k-iteration defaults is scaled by N / 30000 (warm-up,
densification window, presence resets, time-noise decay, learning-rate decay), so a short run follows the same
course as a long one, only coarser. The test split is evaluated once per phase, at its end.

Resolution. All three scenes at -r 2 on this laptop: VSGD 964 x 540, WayveScene101 1636 x 612, 3D-FRONT-T 480 x 270.
(The lab runs keep -r 1 for VSGD and 3D-FRONT-T, run_ablations.SCENE_RESOLUTIONS.) VSGD and Wayve at -r 2 are the sizes
the RT-Splatting / Deformable 3DGS / viet_huynh numbers were scored at, so they compare directly; 3D-FRONT-T at -r 2
does not (its baselines are at 960 x 540). `--resolution 3dfront=1` overrides one scene.

Memory (6 GB, about 0.5-0.9 GB taken by the desktop). The point caps and the reflection tile budget are lowered
(LOCAL_CAPS). The 8 x 256 deformation network keeps the activations of every Gaussian for the backward pass, so memory
grows with the point count: a local VSGD run logged 2.15 GB at 183k interface Gaussians, so the 250k cap stays near
3 GB, and Phase II (100k reflection Gaussians, two renders per iteration, 32M tile entries) stays in the same range.

Outputs: output/local/<scene>/<variant>/ (a model folder as train.py writes it, plus glass_diagnosis.json),
output/local/<scene>/summary.csv (the five metrics, as run_ablations.py), output/local/status.json (state, time and
error of every run). A finished variant (results.json present) is skipped; an interrupted one resumes its phases.
A failed variant is recorded and the next one starts: one out-of-memory error does not end an overnight run.
"""

import gc
import json
import os
import shlex
import sys
import time
import traceback
from argparse import ArgumentParser
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = REPO.parent / 'vigor_gs_data'
CACHE = REPO.parent / '.cache' / 'vigor_local'
# /home is nearly full: LPIPS / VGG weights and temporary files go next to the repo (as setup_local.sh does).
os.environ.setdefault('TORCH_HOME', str(CACHE / 'torch'))

# Iterations per phase: rough estimates for a `full` run of about 1-2 hours on this laptop at -r 2 with LOCAL_CAPS.
# Basis: VSGD Phase I measured at ~0.13 s/it (183k Gaussians); Phase II assumed 2-3x slower per iteration (lab ratio);
# Wayve has about twice the pixels of the other two. Adjust after a first run (training.jsonl logs elapsed_seconds).
SCENES = {
    'vsgd': {'path': DATA / 'VSGD' / '0758', 'resolution': 2, 'iterations': 10000},
    'wayve': {'path': DATA / 'WayveScene101' / 'scene_001', 'resolution': 2, 'iterations': 6000},
    '3dfront': {'path': DATA / '3D-FRONT-T' / 'scene_1', 'resolution': 2, 'iterations': 11000},
}
LOCAL_CAPS = ['--max_interface_points', '250000', '--max_reflection_points', '100000', '--reflection_init_points', '20000',
              '--max_tile_entries', '32000000', '--cache_views', '24']
FULL_SCHEDULE = 30000  # the iteration count the defaults in arguments/__init__.py are written for
MIN_ITERATIONS = 1000  # below this the schedule is too coarse to mean anything (warm-up, resets and densification collapse)


def scaled(value, iterations, minimum=1):
    return max(minimum, int(round(value * iterations / FULL_SCHEDULE)))


def phase_schedule(iterations, phase):
    """
    The iteration-based settings of one phase for a run of `iterations`, scaled from the 30k defaults. Densification
    keeps its interval (100) and starts at 500 at most; checkpoints are frequent enough to resume after a crash.
    """
    flags = {
        'iterations': iterations,
        'position_lr_max_steps': iterations,
        'densify_from_iter': min(500, scaled(500, iterations)),
        'densify_until_iter': scaled(20000 if phase == 'interface' else 15000, iterations),  # the Phase I default is 20k (2026-11-23)
        'presence_reset_interval': scaled(3000, iterations, minimum=300),
        'time_noise_until': scaled(20000, iterations),
        'warm_up': scaled(3000 if phase == 'interface' else 1000, iterations),
        'test_interval': iterations,  # one test evaluation per phase, at its end
        'checkpoint_interval': max(250, iterations // 8),
    }
    if phase == 'interface':
        flags['surface_from_iter'] = scaled(1000, iterations)
    return [token for key, value in flags.items() for token in (f'--{key}', str(value))]


class Status:
    """output/local/status.json: what ran, how long it took, and why a run failed."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def set(self, scene, variant, **values):
        self.data.setdefault(scene, {}).setdefault(variant, {}).update(values)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))


def variant_argv(scene, variant, root, iterations, resolution):
    """The train.py command line of one variant (the same composition as run_ablations.run_variant)."""
    from run_ablations import VARIANTS

    _, model_flags, glass_flags, reflection_flags = VARIANTS[variant]
    argv = ['-s', str(SCENES[scene]['path']), '-m', str(root / variant), '-r', str(resolution)] + LOCAL_CAPS + model_flags
    argv.append('--interface_args=' + shlex.join(phase_schedule(iterations, 'interface')))
    argv.append('--reflection_args=' + shlex.join(phase_schedule(iterations, 'reflection') + list(reflection_flags or [])))
    if glass_flags:
        argv.append('--glass_args=' + shlex.join(glass_flags))
    return argv


def source_argv(scene, source, root, iterations, resolution):
    """Phase I only, for the source of copied variants."""
    from run_ablations import VARIANTS

    argv = ['-s', str(SCENES[scene]['path']), '-m', str(root / source), '-r', str(resolution), '--only_interface'] + LOCAL_CAPS + VARIANTS[source][1]
    return argv + ['--interface_args=' + shlex.join(phase_schedule(iterations, 'interface'))]


def method_name(variant, iterations):
    """The test render folder (and results.json key) a finished variant has: direct_<N> without Phase II, else ours_<N>."""
    from run_ablations import VARIANTS

    return f'{"direct" if "--ignore_clean_images" in VARIANTS[variant][1] else "ours"}_{iterations}'


def finished(model, variant, iterations):
    """
    True when the variant was trained, rendered and scored with this schedule: results.json exists and holds the
    method of the planned iteration count (a results.json of another schedule does not count).
    """
    path = model / 'results.json'
    if not path.exists():
        return False
    try:
        return method_name(variant, iterations) in json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return False


def phase_one_complete(model, iterations):
    """True when <model>/interface/latest.pth reached `iterations` (an interrupted Phase I is not complete)."""
    from train import checkpoint_iteration

    done = checkpoint_iteration(str(model / 'interface' / 'latest.pth'))
    return done is not None and done >= iterations


def ensure_copied_phase_one(scene, variant, source, root, iterations, resolution):
    """
    The complete Phase I of `source` in the folder of `variant`. A missing or interrupted source Phase I is trained
    (resumed) first; a missing or incomplete copy is replaced, so every copied variant starts from the same field.
    """
    import shutil

    import train

    if not phase_one_complete(root / source, iterations):
        print(f'[local_run] Phase I of {scene}/{source} is missing or unfinished: training it first', flush=True)
        train.main(source_argv(scene, source, root, iterations, resolution))
    target = root / variant
    if not phase_one_complete(target, iterations):
        shutil.rmtree(target / 'interface', ignore_errors=True)
        (target / 'interface').parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root / source / 'interface', target / 'interface')
        shutil.copy(root / source / 'config.json', target / 'config.json')


def check_plan(scene_root, iterations, resolution):
    """
    Every variant of a scene must share one schedule: Phase I is copied between them and resumed runs continue their
    checkpoints. The schedule is written to <scene>/local_plan.json on first use; a different one later is an error.
    """
    path = scene_root / 'local_plan.json'
    plan = {'iterations': iterations, 'resolution': resolution}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != plan:
            raise SystemExit(f'{path} holds {saved}, this run asks for {plan}: the variants of a scene must share one schedule. '
                             f'Use another --root, or delete {scene_root} to start that scene over.')
        return
    scene_root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2))


def run_one(scene, variant, root, iterations, resolution, status, dry_run=False):
    """Train, render, score and diagnose one variant. Returns True on success; errors are recorded, not raised."""
    import diagnose_glass
    import train
    from run_ablations import VARIANTS

    model = root / variant
    diagnosable = '--ignore_clean_images' not in VARIANTS[variant][1]
    if finished(model, variant, iterations):
        print(f'[local_run] {scene}/{variant}: already finished ({method_name(variant, iterations)} in results.json), skipped', flush=True)
        if not dry_run and diagnosable and not (model / 'glass_diagnosis.json').exists():
            try:  # the run stopped between the metrics and the diagnosis
                diagnose_glass.main(['-m', str(model), '--iteration', str(iterations)])
            except Exception as error:
                print(f'[local_run] glass diagnosis of {scene}/{variant} failed: {error}', flush=True)
        if not dry_run:
            status.set(scene, variant, state='done')
        return True
    source = VARIANTS[variant][0]
    argv = variant_argv(scene, variant, root, iterations, resolution)
    if dry_run:
        if source != variant:
            print(f'  {variant}: copies Phase I of {source}')
        print(f'  python train.py {shlex.join(argv)}')
        return True

    started = time.time()
    status.set(scene, variant, state='running', started=time.strftime('%Y-%m-%d %H:%M:%S'), error=None)
    print(f'\n[local_run] ===== {scene}/{variant} ({iterations} iterations per phase, -r {resolution}) =====', flush=True)
    try:
        if source != variant:
            ensure_copied_phase_one(scene, variant, source, root, iterations, resolution)
        train.main(argv)
        if diagnosable:
            diagnose_glass.main(['-m', str(model), '--iteration', str(iterations)])
        status.set(scene, variant, state='done', minutes=round((time.time() - started) / 60, 1))
        return True
    except KeyboardInterrupt:
        status.set(scene, variant, state='interrupted', minutes=round((time.time() - started) / 60, 1))
        raise
    except (Exception, SystemExit) as error:  # SystemExit: a step refuses to run (e.g. glass patches not accepted)
        traceback.print_exc()
        status.set(scene, variant, state='failed', minutes=round((time.time() - started) / 60, 1), error=f'{type(error).__name__}: {error}')
        print(f'[local_run] {scene}/{variant} FAILED, continuing with the next run', flush=True)
        return False
    finally:
        import torch

        gc.collect()
        torch.cuda.empty_cache()


def summarize(scene, root, variants, iterations):
    from run_ablations import summarize as write_summary

    names = [v for v in variants if finished(root / v, v, iterations)]
    if names:
        print(f'\n[local_run] {scene}: {root / "summary.csv"}')
        write_summary(str(root), [v for v in names if v != 'full'])


def check_environment():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available: activate the local environment (source setup_local.sh --env) and use .conda/bin/python')
    import gaussian_renderer  # noqa: F401  (puts the in-place diff_surfel_anych build on sys.path)
    import diff_surfel_anych  # noqa: F401
    import simple_knn._C  # noqa: F401

    free, total = torch.cuda.mem_get_info()
    print(f'[local_run] {torch.cuda.get_device_name(0)}: {free / 2**30:.1f} of {total / 2**30:.1f} GB free', flush=True)
    if free < 4.5 * 2**30:
        print('[local_run] WARNING: less than 4.5 GB free on the GPU; close other GPU programs or expect out-of-memory errors', flush=True)


def parse_resolutions(values):
    resolutions = {scene: spec['resolution'] for scene, spec in SCENES.items()}
    for value in values:
        scene, _, factor = value.partition('=')
        if scene not in SCENES or not factor.isdigit() or int(factor) < 1:
            raise SystemExit(f'--resolution {value!r}: expected <scene>=<factor>, scene one of {", ".join(SCENES)}')
        resolutions[scene] = int(factor)
    return resolutions


def main(argv=None):
    from run_ablations import MAIN_SUITE, VARIANTS

    parser = ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--scenes', default=','.join(SCENES), help=f'comma-separated, from {", ".join(SCENES)}')
    parser.add_argument('--variants', default=','.join(('full',) + MAIN_SUITE), help='comma-separated names of run_ablations.VARIANTS')
    parser.add_argument('--iterations', type=int, default=None, help='iterations per phase for every scene, instead of SCENES')
    parser.add_argument('--resolution', action='append', default=[], metavar='SCENE=R', help='override the -r of one scene, e.g. vsgd=2')
    parser.add_argument('--root', default=str(REPO / 'output' / 'local'))
    parser.add_argument('--order', choices=('fulls_first', 'by_scene'), default='fulls_first',
                        help='fulls_first: the full run of every scene, then the ablations (main numbers early); by_scene: one scene at a time')
    parser.add_argument('--dry_run', action='store_true', help='print the schedule and commands only')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    variants = list(dict.fromkeys(v.strip() for v in args.variants.split(',') if v.strip()))
    unknown = [s for s in scenes if s not in SCENES] + [v for v in variants if v not in VARIANTS]
    if unknown:
        raise SystemExit(f'unknown scene or variant: {", ".join(unknown)}')
    if args.iterations is not None and args.iterations < MIN_ITERATIONS:
        raise SystemExit(f'--iterations must be at least {MIN_ITERATIONS}')
    resolutions = parse_resolutions(args.resolution)
    for scene in scenes:
        if not (SCENES[scene]['path'] / 'colmap' / 'frames.json').exists():
            raise SystemExit(f'{SCENES[scene]["path"]} has no colmap/frames.json')

    plan = {scene: args.iterations or SCENES[scene]['iterations'] for scene in scenes}
    print('[local_run] plan')
    for scene in scenes:
        print(f'  {scene:8s} -r {resolutions[scene]}  {plan[scene]} iterations per phase  variants: {", ".join(variants)}', flush=True)

    tasks = [(s, v) for s in scenes for v in variants]
    if args.order == 'fulls_first':
        tasks.sort(key=lambda task: (task[1] != 'full', scenes.index(task[0]), variants.index(task[1])))
    root = Path(args.root)
    status = Status(root / 'status.json')
    if args.dry_run:
        for scene, variant in tasks:
            run_one(scene, variant, root / scene, plan[scene], resolutions[scene], status, dry_run=True)
        return

    for scene in scenes:
        check_plan(root / scene, plan[scene], resolutions[scene])
    os.chdir(REPO)
    check_environment()
    failures = []
    for scene, variant in tasks:
        if not run_one(scene, variant, root / scene, plan[scene], resolutions[scene], status):
            failures.append(f'{scene}/{variant}')
    for scene in scenes:
        summarize(scene, root / scene, variants, plan[scene])
    print(f'\n[local_run] finished; status in {root / "status.json"}')
    if failures:
        print(f'[local_run] failed: {", ".join(failures)} (see status.json and the log above)')


if __name__ == '__main__':
    sys.path.insert(0, str(REPO))
    main()
