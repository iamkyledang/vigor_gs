"""
Shared runner of the hypothesis tests H1.py - H4.py and the ablation suite ablations.py. No repository file is changed
and the `full` configuration is the repository default: everything below is a command-line setting or happens inside
this process (or in the new script train_no_reflection_field.py).

    H1.py  hybrid (3DGS) vs surfel (2DGS) interface          own folder output/hypotheses/h1/
    H2.py  mirrored virtual camera: full_rays vs pinhole / no virtual camera     \
    H3.py  multi-plane + soft gating: full vs single_patch / hard_gating          > share output/hypotheses/shared/
    H4.py  mirrored rasterizer vs custom ray kernel: full vs full_rays + render test /
    ablations.py  full vs no_factorization / no_virtual_camera / fixed_f0 / no_reflection_field (same shared folder
                  on this laptop; its own profile on Kaggle, ablations_kaggle_t4.py)

H1-H4 and ablations.py run on VSGD 0758, WayveScene101 scene_001 and 3D-FRONT-T scene_1 (DEFAULT_SCENES). The scripts
sharing a folder share one `full` per scene, trained once by whichever script needs it first. Every variant of a scene
therefore starts from the identical Phase I, plane sweep and glass planes, so a difference between two variants comes
from the one setting they differ in.

Settings on top of the repository defaults (identical for every variant of a folder):
  - Schedule: Phase I and Phase II iteration counts per folder (optionally per scene); every iteration-based default of
    the 30k schedule is scaled with them (local_run.phase_schedule): warm-up, densification window, presence resets,
    time noise, learning rate decay. Phase I-a / I-b split at the default sweep_at 0.5.
  - Laptop caps of local_run.py: 250k interface / 100k reflection Gaussians, 20k reflection seeds. Resolutions on the
    laptop: VSGD -r 2 (964 x 540), WayveScene101 -r 2 (1636 x 612), 3D-FRONT-T -r 2 (480 x 270).
    3D-FRONT-T's baselines are scored at 960 x 540, so its numbers here compare between variants only. Tile budget 64M (the
    repository default) for the ray kernel.
  - WayveScene101: 60k reflection Gaussians for every variant (SCENE_CAPS). With 100k, the ray kernel's Phase II ran out
    of the 6 GB at about 83k (4.06 GB allocated plus a 406 MB tile sort, 2026-11-25 probe); it ran at 69k (3.7 GB peak).
    Raster variants get the same cap so that full vs full_rays (H4) and the H2 / H3 variants stay comparable.
  - --cache_views per scene (SCENE_CAPS): the frozen Phase I renders of the training views stay in host RAM (about
    4 MB per view at 0.13 MP, 16 MB at 0.5 MP, 32 MB at 1 MP). This only avoids re-rendering a frozen field; results are unchanged.
  - Phase II variants stop after Phase II (no Step 4b joint stage): the chain is train.py's up to Phase II, then
    render.py --components, metrics.py and diagnose_glass.py. The joint stage would add about 30 % to every variant and
    acts on the interface, not on what the variants test.
  - hard_gating (H3) is applied in this process only: the frozen direct pass is built without the Phase I glass map,
    so first_hit selects planes by their voted supports alone (no soft-gating band). A later plain render.py of that
    folder would use soft gating again; its folder holds hypothesis_variant.json saying so.

Time estimates (no measurement on this laptop with the current code; see TIME_MODEL): per-iteration costs scaled from
the lab VSGD run of the current code (Phase I 0.155 s/it, Phase II 0.64 s/it on the lab GPU; L4 Phase II 2.19 s/it,
joint 1.19 x Phase II) and the laptop's Step 2 check (Phase II 0.38 -> 0.75 s/it at 100k reflection Gaussians with a
24-view cache, 2026-11-23). Expect +-30 %; training.jsonl logs elapsed_seconds for a better estimate afterwards.

Outputs: <root>/<scene>/<variant>/ (model folders), <root>/plan.json (the schedule; another one is refused),
<root>/status.json (state, minutes and error of every run), <OUTPUT>/<key>_report.{md,json}.
A finished variant (results.json holding its method) is skipped; an interrupted one resumes its phases. A failed
variant is recorded and the next one starts. Several processes may share a folder when each has its own GPU
(CUDA_VISIBLE_DEVICES) and they never run the same variant (ablations_kaggle_t4.py): status.json and plan.json are
updated under a file lock, copies of a Phase I are atomic.
"""

import fcntl
import gc
import json
import os
import shlex
import shutil
import sys
import time
import traceback
from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
DATA = REPO.parent / 'vigor_gs_data'
OUTPUT = REPO / 'output' / 'hypotheses'
# /home is nearly full: LPIPS / VGG weights go next to the repo, as setup_local.sh and local_run.py do.
os.environ.setdefault('TORCH_HOME', str(REPO.parent / '.cache' / 'vigor_local' / 'torch'))
# Wayve's raster Phase II ran out of memory with 5.03 GB reserved but only 3.66 GB allocated (fragmentation): stop the
# caching allocator from splitting large blocks. Allocator behaviour only; set before torch initialises CUDA.
# torch >= 2.9 reads PYTORCH_ALLOC_CONF and warns that PYTORCH_CUDA_ALLOC_CONF is deprecated unless the new name is
# set; older torch (2.0 on the laptop) reads only the old name. Both get the same value (the caller's, if any).
_ALLOC_CONF = os.environ.get('PYTORCH_ALLOC_CONF') or os.environ.get('PYTORCH_CUDA_ALLOC_CONF') or 'max_split_size_mb:128'
os.environ['PYTORCH_ALLOC_CONF'] = os.environ['PYTORCH_CUDA_ALLOC_CONF'] = _ALLOC_CONF

SCENES = {  # name: (scene folder, -r)
    'vsgd': (DATA / 'VSGD' / '0758', 2),
    'wayve': (DATA / 'WayveScene101' / 'scene_001', 2),
    '3dfront': (DATA / '3D-FRONT-T' / 'scene_1', 2),
}
DEFAULT_SCENES = ('vsgd', 'wayve', '3dfront')  # H1-H4 and ablations.py
CAPS = ('--max_interface_points', '250000', '--max_reflection_points', '100000', '--reflection_init_points', '20000',
        '--max_tile_entries', '64000000')
# Per-scene flags after CAPS: host-RAM cache of the frozen Phase I renders (all training views where RAM allows).
SCENE_CAPS = {
    'vsgd': ('--cache_views', '130'),  # 117 training views x 16 MB
    # 160 training views x 32 MB would be 5 GB; 100 keeps it near 3 GB. 60k reflection Gaussians: see the docstring.
    'wayve': ('--cache_views', '100', '--max_reflection_points', '60000'),
    '3dfront': ('--cache_views', '150'),  # 137 training views x 4 MB (-r 2)
}
CHECKPOINT_INTERVAL = None  # None: local_run.phase_schedule's (iterations / 8); an int overrides it in both phases
RENDER_VIDEO = True  # render.py's comparison.mp4 of the test views (False: --no_video)
SWEEP_AT = 0.5  # the repository default (InterfaceOptimizationParams.sweep_at); not passed, only used to name Phase I-a
GLASS_FILE = 'glass_geometry.json'
GLASS_MARKER = 'hypothesis_glass.json'  # which glass flags and Phase I iteration the folder's glass_geometry.json came from


@dataclass(frozen=True)
class Variant:
    source: str  # the variant that owns the Phase I (itself, or 'full' whose Phase I is copied)
    model: tuple = ()  # ModelParams flags (architecture; only for variants with their own Phase I)
    glass: tuple = None  # None: keep the source's final glass; a tuple: extract again with these flags
    reflection: tuple = ()  # Phase II flags
    phase1_only: bool = False  # H1: stop after Phase I, render the direct image B
    hard_gating: bool = False  # H3: first_hit without the soft-gating band (applied in this process)
    alpha_only: bool = False  # ablation no_reflection_field: train_no_reflection_field.py instead of Phase II
    joint: bool = False  # ablations.py (joint profiles): the joint stage after Phase II, scored as test/joint_<phase2>
    results_of: str = None  # ablation no_joint: no training; the Phase II results (test/ours_<phase2>) of this variant
    # Residual separation (2026-11-29): (key, value) pairs written into config.json and interface/config.json of the
    # copied Phase I (the architecture of the reused Phase I changes its name only: no_separation's Phase I is the
    # residual Phase I, so ignore_clean_images -> False, separation -> 'residual').
    phase1_config: tuple = ()
    share_phase2: bool = False  # copy the finished Phase II (reflection/) of `source` too: only the joint stage differs
    # A reference trained elsewhere (the main experiment's model): never trained here; its results.json /
    # per_view.json are copied into the folder beforehand. method: its test folder / results key (e.g. ours_30000).
    external: bool = False
    method: str = None

    def own_glass_source(self, variants):
        """False when the source has no glass planes to copy or extract (no_separation)."""
        return '--ignore_clean_images' not in variants[self.source].model

    def renderer(self):
        if self.alpha_only:
            return 'alpha_only'
        flags = list(self.reflection)
        if '--pinhole_virtual_camera' in flags:
            return 'rays'  # the pinhole ablation always uses the ray kernel
        if '--reflection_renderer' in flags:
            return flags[flags.index('--reflection_renderer') + 1]
        return 'raster'  # the repository default


# H2-H4 (and ablations.py on the laptop): one folder, one schedule, one `full`.
SHARED_ROOT = OUTPUT / 'shared'
SHARED_SCHEDULE = {'phase1': 10000, 'phase2': 5000}
SHARED_VARIANTS = {
    'full': Variant('full'),  # the repository defaults: hybrid interface, raster reflection, multi-plane + soft gating
    'full_rays': Variant('full', reflection=('--reflection_renderer', 'rays')),  # H2 control, H4
    'pinhole_rays': Variant('full', reflection=('--pinhole_virtual_camera',)),  # H2 (always rays)
    'no_virtual_camera_rays': Variant('full', reflection=('--ablate_virtual_camera', '--reflection_renderer', 'rays')),  # H2
    'single_patch': Variant('full', glass=('--max_patches', '1')),  # H3
    'hard_gating': Variant('full', hard_gating=True),  # H3
}

# Seconds per iteration and fixed minutes on this laptop (estimates; module docstring). Wayve at -r 2 has twice the
# pixels of VSGD; 3D-FRONT-T at -r 2 a quarter (its -r 1 figures scaled down; the per-Gaussian work does not shrink).
TIME_MODEL = {
    'phase1': {'vsgd': 0.20, 'wayve': 0.26, '3dfront': 0.14},
    # Wayve measured 2026-11-25: raster 1.08 s/it to 98k reflection Gaussians, rays 2.3 s/it at 57-83k; at the 60k cap
    # a little less is assumed.
    'raster': {'vsgd': 0.55, 'wayve': 0.95, '3dfront': 0.40},
    'rays': {'vsgd': 0.60, 'wayve': 1.9, '3dfront': 0.45},
    'alpha_only': {'vsgd': 0.04, 'wayve': 0.06, '3dfront': 0.03},  # cached reflection: only alpha trains
    'phase1_steps_min': {'vsgd': 18, 'wayve': 25, '3dfront': 12},  # glass extraction twice + plane sweep
    'evaluate_min': {'vsgd': 8, 'wayve': 11, '3dfront': 5},  # Phase II seeding + test render with components + LPIPS + diagnosis
    'alpha_only_min': {'vsgd': 8, 'wayve': 11, '3dfront': 5},  # reflection renders of every view + test render + scoring
    'extract_min': 4,
    'direct_eval_min': {'vsgd': 4, 'wayve': 6, '3dfront': 2},  # H1: direct test render + metrics
    'render_test_min': {'vsgd': 3, 'wayve': 5, '3dfront': 2},  # H4: one test render (no video) + metrics
}


def scene_schedule(schedule, scene):
    """A folder's schedule is {'phase1', 'phase2'} for every scene, or {scene: {'phase1', 'phase2'}}."""
    return schedule if 'phase1' in schedule else schedule[scene]


# ---------------------------------------------------------------- bookkeeping

@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_json_atomic(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


class Status:
    """<root>/status.json; every update re-reads the file under a lock, so parallel workers keep each other's entries."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = self._read()

    def _read(self):
        try:
            return json.loads(self.path.read_text()) if self.path.exists() else {}
        except json.JSONDecodeError:
            return {}

    def set(self, scene, variant, **values):
        with file_lock(self.path.with_name(self.path.name + '.lock')):
            self.data = self._read()
            self.data.setdefault(scene, {}).setdefault(variant, {}).update(values)
            write_json_atomic(self.path, self.data)


@contextmanager
def gpu_lock():
    """One hypothesis process per GPU: they share it and the `full` folders. CUDA_VISIBLE_DEVICES names the GPU."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = os.environ.get('CUDA_VISIBLE_DEVICES', 'all').replace(',', '_') or 'all'
    path = OUTPUT / f'.lock-gpu-{device}'
    handle = open(path, 'w')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f'Another hypothesis process holds {path}: wait for it to finish (they share the GPU and the full runs).')
    try:
        handle.write(str(os.getpid()))
        handle.flush()
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def check_plan(root, schedule):
    """The settings of a folder, written once; another set is refused. Scene folders are stored without their root, so
    a copy of the folder on another machine (Kaggle sessions) keeps its plan."""
    plan = {'schedule': schedule, 'caps': list(CAPS), 'scene_caps': {s: list(v) for s, v in SCENE_CAPS.items()},
            'checkpoint_interval': CHECKPOINT_INTERVAL,
            'scenes': {s: [f'{Path(p).parent.name}/{Path(p).name}', r] for s, (p, r) in SCENES.items()}}
    path = Path(root) / 'plan.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path.with_name('plan.json.lock')):
        if path.exists():
            saved = json.loads(path.read_text())
            if saved != plan:
                raise SystemExit(f'{path} holds other settings:\n  saved {json.dumps(saved)}\n  now   {json.dumps(plan)}\n'
                                 f'The variants of a folder must share one plan. Delete {root} to start over with this one.')
            return
        write_json_atomic(path, plan)


def phase_one_iterations_done(model):
    from train import checkpoint_iteration

    return checkpoint_iteration(str(Path(model) / 'interface' / 'latest.pth'))


def phase_one_complete(model, schedule):
    done = phase_one_iterations_done(model)
    return done is not None and done >= schedule['phase1']


def method_name(spec, schedule):
    """The test render folder and results.json key of a finished variant."""
    if spec.method:
        return spec.method
    if spec.phase1_only:
        return f'direct_{schedule["phase1"]}'
    return f'joint_{schedule["phase2"]}' if spec.joint else f'ours_{schedule["phase2"]}'


def phase_two_method(schedule):
    """The test render folder of the Phase II model (before any joint stage)."""
    return f'ours_{schedule["phase2"]}'


def finished(model, method):
    path = Path(model) / 'results.json'
    if not path.exists():
        return False
    try:
        return method in json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return False


def glass_ready(model, schedule):
    """True when <model> holds the glass planes of its final Phase I (written after its Phase I is complete)."""
    marker = Path(model) / GLASS_MARKER
    try:
        return marker.exists() and json.loads(marker.read_text()).get('source') == f'phase_i_iteration_{schedule["phase1"]}'
    except (json.JSONDecodeError, OSError):
        return False


# ---------------------------------------------------------------- command lines

def base_argv(scene, model, spec):
    """Flags every step of one variant gets (train.py's `later`: no -s, the scene comes from the model config)."""
    return ['-m', str(model), '-r', str(SCENES[scene][1]), *CAPS, *SCENE_CAPS.get(scene, ()), *spec.model]


def _checkpoint_override():
    return [] if CHECKPOINT_INTERVAL is None else ['--checkpoint_interval', str(CHECKPOINT_INTERVAL)]


def phase_one_argv(scene, model, spec, schedule):
    """train.py up to the end of Phase I: Phase I-a, glass planes, plane sweep, Phase I-b (finished steps skipped)."""
    from local_run import phase_schedule

    flags = phase_schedule(schedule['phase1'], 'interface') + _checkpoint_override()
    return (['-s', str(SCENES[scene][0])] + base_argv(scene, model, spec)
            + ['--interface_args=' + shlex.join(flags), '--only_interface'])


def reflection_argv(scene, model, spec, schedule):
    from local_run import phase_schedule

    return base_argv(scene, model, spec) + phase_schedule(schedule['phase2'], 'reflection') + _checkpoint_override() + list(spec.reflection)


# ---------------------------------------------------------------- steps

def read_glass(model):
    path = Path(model) / GLASS_FILE
    try:
        return json.loads(path.read_text()) if path.exists() else None
    except json.JSONDecodeError:
        return None


def glass_summary(record):
    if record is None:
        return None
    return {'source': record.get('source'), 'accepted': record.get('accepted'), 'planes': len(record.get('patches', [])),
            **{k: record.get('quality', {}).get(k) for k in ('coverage', 'precision')}}


def ensure_glass(scene, model, spec, schedule):
    """The glass planes of the final Phase I, extracted with the variant's glass flags (once)."""
    import extract_glass

    final = f'phase_i_iteration_{schedule["phase1"]}'
    wanted = {'flags': list(spec.glass or ()), 'source': final}
    marker = Path(model) / GLASS_MARKER
    record = read_glass(model)
    if record is not None and record.get('source') == final and marker.exists() and json.loads(marker.read_text()) == wanted:
        return
    extract_glass.main(base_argv(scene, model, spec) + list(spec.glass or ()), known=True)  # SystemExit if rejected
    write_json_atomic(marker, wanted)


def train_phase_one(scene, model, spec, schedule):
    import train

    if not phase_one_complete(model, schedule):
        train.main(phase_one_argv(scene, model, spec, schedule))


def _copy_atomic(source, target, copy):
    """`copy(source, temporary)`, then rename: an interrupted copy never looks complete."""
    temporary = target.with_name(target.name + '.copying')
    if temporary.is_dir():
        shutil.rmtree(temporary)
    elif temporary.exists():
        temporary.unlink()
    copy(source, temporary)
    if target.is_dir():
        shutil.rmtree(target)
    os.replace(temporary, target)


def _rewrite_config(path, overrides):
    config = json.loads(Path(path).read_text())
    config.update(overrides)
    write_json_atomic(path, config)


def copy_phase_one(source, target, schedule, keep_glass, overrides=()):
    """
    The finished Phase I of `source` (interface/ and the plane-sweep summary, which tells train.py the sweep is done;
    the per-view sweep maps are only needed to train Phase I-b, which is finished); with keep_glass, also its final
    glass planes. overrides: (key, value) pairs written into the copy's config.json and interface/config.json.
    """
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    if not phase_one_complete(target, schedule):
        overrides = dict(overrides)

        def copy_rewritten(copy, name):
            def run(src, dst):
                copy(src, dst)
                if overrides:
                    _rewrite_config(Path(dst) / name if name else dst, overrides)
            return run

        # config.json first, interface/ last (rewritten inside its temporary copy): a finished-looking Phase I
        # (interface/latest.pth) always comes with its rewritten configs.
        _copy_atomic(source / 'config.json', target / 'config.json', copy_rewritten(shutil.copy, None))
        if (source / 'sweep' / 'summary.json').exists():
            (target / 'sweep').mkdir(exist_ok=True)
            shutil.copy(source / 'sweep' / 'summary.json', target / 'sweep' / 'summary.json')
        _copy_atomic(source / 'interface', target / 'interface', copy_rewritten(shutil.copytree, 'config.json'))
    if keep_glass and not glass_ready(target, schedule):
        _copy_atomic(source / GLASS_FILE, target / GLASS_FILE, shutil.copy)
        _copy_atomic(source / GLASS_MARKER, target / GLASS_MARKER, shutil.copy)


def copy_phase_two(source, target, schedule):
    """The finished Phase II (reflection/: weights, config, training log) of `source`, for a variant whose only
    difference is its joint stage. Its test render and scores are made again in `target` (a few minutes)."""
    source, target = Path(source), Path(target)
    done = None
    if (target / 'reflection' / 'latest.pth').exists():
        from train import checkpoint_iteration

        done = checkpoint_iteration(str(target / 'reflection' / 'latest.pth'))
    if done is not None and done >= schedule['phase2']:
        return
    if not finished(source, phase_two_method(schedule)):
        raise RuntimeError(f'{source} has no scored Phase II ({phase_two_method(schedule)}) yet: run {source.name} first')
    _copy_atomic(source / 'reflection', target / 'reflection', shutil.copytree)


@contextmanager
def gating(hard):
    """hard: build the frozen direct pass without the Phase I glass map (no soft-gating band) in Phase II and render."""
    if not hard:
        yield
        return
    import render
    import train_reflection
    from utils import model_io

    original = model_io.direct_pass_for

    def without_band(*args, **kwargs):
        direct_pass = original(*args, **kwargs)
        direct_pass.glass_map = False  # first_hit gets no glass map: supports only
        return direct_pass

    train_reflection.direct_pass_for = render.direct_pass_for = without_band
    try:
        yield
    finally:
        train_reflection.direct_pass_for = render.direct_pass_for = original


def run_reflection_variant(scene, model, spec, schedule):
    """Phase I (trained or already copied), glass, Phase II, test render with components, metrics, glass diagnosis."""
    import diagnose_glass
    import metrics
    import render
    import train
    import train_reflection

    train_phase_one(scene, model, spec, schedule)
    ensure_glass(scene, model, spec, schedule)
    if spec.hard_gating:
        (Path(model) / 'hypothesis_variant.json').write_text(json.dumps(
            {'hard_gating': True, 'note': 'Phase II and the test render used first_hit without the soft-gating band '
                                          '(hypothesis_common.gating); a plain render.py of this folder uses soft gating.'}, indent=2))
    with gating(spec.hard_gating):
        train.run_phase(train_reflection, reflection_argv(scene, model, spec, schedule), 'reflection', str(model))
        scored = finished(model, phase_two_method(schedule))
        if not scored:
            if (Path(model) / 'joint').exists():  # render.py would render the joint state under the Phase II name
                raise RuntimeError(f'{model}/joint exists but the Phase II test renders were never scored; move joint/ away to redo them')
            render.main(['-m', str(model), '--skip_train', '--components'] + ([] if RENDER_VIDEO else ['--no_video']))
    if not scored:
        metrics.evaluate([str(model)])
        diagnose_glass.main(['-m', str(model), '--iteration', str(schedule['phase2'])])
    if spec.joint:
        run_joint_stage(scene, model, spec, schedule)


def run_joint_stage(scene, model, spec, schedule):
    """train_joint.py after the finished Phase II, then the test render as test/joint_<phase2>, metrics, glass diagnosis.
    The Phase II renders and scores (test/ours_<phase2>) stay as they are."""
    import diagnose_glass
    import metrics
    import render
    import train_joint

    method = method_name(spec, schedule)
    argv = reflection_argv(scene, model, spec, schedule)
    opt = train_joint.parse(argv, known=True)[1]
    total = train_joint.joint_iterations(schedule['phase2'], opt.joint_fraction)
    if (train_joint.joint_done(str(model)) or 0) < total:
        if opt.lambda_sep > 0:
            import sweep as sweep_step

            if sweep_step.sweep_summary(str(model)) is None:  # residual: the sweep of the final Phase I and its planes
                sweep_step.main(base_argv(scene, model, spec), known=True)
                release_gpu_cache()
        train_joint.main(argv, known=True)
    render.main(['-m', str(model), '--skip_train', '--components', '--method', method] + ([] if RENDER_VIDEO else ['--no_video']))
    metrics.evaluate([str(model)])
    diagnose_glass.main(['-m', str(model), '--method', method])


def run_alpha_only_variant(scene, model, spec, schedule):
    """no_reflection_field: glass, train_no_reflection_field.py (alpha only, reflection = mirrored G_I), metrics, diagnosis."""
    import diagnose_glass
    import metrics
    import train_no_reflection_field

    train_phase_one(scene, model, spec, schedule)
    ensure_glass(scene, model, spec, schedule)
    argv = reflection_argv(scene, model, spec, schedule)
    if not finished(model, phase_two_method(schedule)):
        train_no_reflection_field.main(argv, known=True)
        metrics.evaluate([str(model)])
        diagnose_glass.main(['-m', str(model), '--iteration', str(schedule['phase2'])])
    if spec.joint:  # G_I and alpha together, R re-rendered from the current G_I (train_no_reflection_field.joint_training)
        method = train_no_reflection_field.main(argv + ['--joint'], known=True)
        metrics.evaluate([str(model)])
        diagnose_glass.main(['-m', str(model), '--method', method])


def copy_results(source, target, method):
    """
    no_joint: the scored Phase II model of `source` copied into `target` (no training): its test/<method> renders,
    results, per-view scores, render timing, glass planes and diagnosis, and the training logs the cost table reads.
    results.json is written last, so an interrupted copy never looks finished.
    """
    source, target = Path(source), Path(target)
    if not finished(source, method):
        raise RuntimeError(f'{source} has no scored {method} yet; run it first')
    (target / 'test').mkdir(parents=True, exist_ok=True)
    _copy_atomic(source / 'test' / method, target / 'test' / method, shutil.copytree)
    for name in ('config.json', GLASS_FILE, GLASS_MARKER, 'glass_diagnosis.json'):
        if (source / name).exists():
            shutil.copy(source / name, target / name)
    for phase in ('interface', 'reflection', 'alpha_only'):
        for name in ('training.jsonl', 'config.json'):
            if (source / phase / name).exists():
                (target / phase).mkdir(exist_ok=True)
                shutil.copy(source / phase / name, target / phase / name)
    stats = json.loads((source / 'render_stats.json').read_text()) if (source / 'render_stats.json').exists() else {}
    write_json_atomic(target / 'render_stats.json', {'test': {method: stats.get('test', {}).get(method)}})
    write_json_atomic(target / 'results_of.json', {'source': source.name, 'method': method,
                                                     'note': 'a copy of the Phase II model of the source (before its joint stage)'})
    write_json_atomic(target / 'per_view.json', {method: json.loads((source / 'per_view.json').read_text())[method]})
    write_json_atomic(target / 'results.json', {method: json.loads((source / 'results.json').read_text())[method]})


def release_gpu_cache():
    """Unreferenced tensors of a finished step back to the GPU (HAMi's per-container limit counts cached blocks)."""
    import torch

    gc.collect()
    torch.cuda.empty_cache()


def run_phase_one_variant(scene, model, spec, schedule):
    """H1: Phase I (with its Phase I-a glass check), the final glass check, the direct test render and metrics.
    ablations.py no_separation (--ignore_clean_images): Phase I on the original images, the direct test render and
    metrics only (such a model has no glass planes)."""
    import extract_glass
    import metrics
    import render

    video = [] if RENDER_VIDEO else ['--no_video']
    if '--ignore_clean_images' in spec.model:
        train_phase_one(scene, model, spec, schedule)
        release_gpu_cache()  # the training's cached blocks, before the test render and the metrics
        render.main(['-m', str(model), '--skip_train', '--direct_only'] + video)
        metrics.evaluate([str(model)])
        return
    path = Path(model) / 'h1_glass_quality.json'
    quality = json.loads(path.read_text()) if path.exists() else {}
    first = f'phase_i_iteration_{max(1, int(round(schedule["phase1"] * SWEEP_AT)))}'
    try:
        train_phase_one(scene, model, spec, schedule)
    finally:  # also when the Phase I-a planes are rejected (train.py stops there)
        record = read_glass(model)
        if record is not None and record.get('source') == first:
            quality['phase_ia'] = glass_summary(record)
            path.write_text(json.dumps(quality, indent=2))
    if 'final' not in quality:
        try:
            extract_glass.main(base_argv(scene, model, spec), known=True)
        except SystemExit as error:  # rejected planes are a result here, not a failure
            print(f'[hypotheses] final glass of {model}: {error}', flush=True)
        quality['final'] = glass_summary(read_glass(model))
        path.write_text(json.dumps(quality, indent=2))
    render.main(['-m', str(model), '--skip_train', '--direct_only'])
    metrics.evaluate([str(model)])


def render_test(root, scene, name, renderer, schedule):
    """
    H4: the trained model `name` rendered with `renderer`, in a copy of its folder whose reflection/config.json names
    that renderer (render.py renders with the trained config). Returns the copy.
    """
    import metrics
    import render

    source = Path(root) / scene / name
    clone = Path(root) / scene / 'render_test' / f'{name}__{renderer}'
    method = f'ours_{schedule["phase2"]}'
    if finished(clone, method):
        return clone
    shutil.rmtree(clone, ignore_errors=True)
    (clone / 'interface').mkdir(parents=True)
    (clone / 'reflection').mkdir()
    shutil.copy(source / 'config.json', clone / 'config.json')
    shutil.copy(source / GLASS_FILE, clone / GLASS_FILE)
    for phase in ('interface', 'reflection'):
        shutil.copy(source / phase / 'latest.pth', clone / phase / 'latest.pth')
    shutil.copy(source / 'interface' / 'config.json', clone / 'interface' / 'config.json')
    config = json.loads((source / 'reflection' / 'config.json').read_text())
    config['reflection_renderer'] = renderer
    config['model_path'] = str(clone)
    (clone / 'reflection' / 'config.json').write_text(json.dumps(config, indent=2))
    render.main(['-m', str(clone), '--skip_train', '--no_video'])
    metrics.evaluate([str(clone)])
    return clone


def run_variant(root, scene, name, variants, schedule, status):
    """Train, render and score one variant. True on success; errors are recorded, not raised."""
    import torch

    spec = variants[name]
    model = Path(root) / scene / name
    method = method_name(spec, schedule)
    if finished(model, method):
        print(f'[hypotheses] {scene}/{name}: finished ({method} in results.json), skipped', flush=True)
        status.set(scene, name, state='done')
        return True
    print(f'\n[hypotheses] ===== {scene}/{name} (Phase I {schedule["phase1"]}'
          + ('' if spec.phase1_only else f', Phase II {schedule["phase2"]}, {spec.renderer()}')
          + (', joint stage' if spec.joint else '') + (f', results of {spec.results_of}' if spec.results_of else '') + ') =====', flush=True)
    started = time.time()
    status.set(scene, name, state='running', started=time.strftime('%Y-%m-%d %H:%M:%S'), error=None)
    try:
        if spec.external:
            raise RuntimeError(f'{scene}/{name} is a reference trained elsewhere: copy its results.json and per_view.json '
                               f'(with {method}) into {model}; it is never trained here')
        if spec.results_of:
            copy_results(Path(root) / scene / spec.results_of, model, method)
            status.set(scene, name, state='done', minutes=round((time.time() - started) / 60, 1))
            return True
        if spec.source != name:
            source_model = Path(root) / scene / spec.source
            source_spec = variants[spec.source]
            if spec.share_phase2 and not finished(source_model, phase_two_method(schedule)):
                raise RuntimeError(f'{scene}/{name} shares the Phase II of {spec.source}, which is not scored yet: run {spec.source} first')
            train_phase_one(scene, source_model, source_spec, schedule)
            if spec.own_glass_source(variants):
                ensure_glass(scene, source_model, source_spec, schedule)
            copy_phase_one(source_model, model, schedule, keep_glass=spec.glass is None and spec.own_glass_source(variants),
                           overrides=spec.phase1_config)
            if spec.share_phase2:
                copy_phase_two(source_model, model, schedule)
        if spec.phase1_only:
            run_phase_one_variant(scene, model, spec, schedule)
        elif spec.alpha_only:
            run_alpha_only_variant(scene, model, spec, schedule)
        else:
            run_reflection_variant(scene, model, spec, schedule)
        status.set(scene, name, state='done', minutes=round((time.time() - started) / 60, 1))
        return True
    except KeyboardInterrupt:
        status.set(scene, name, state='interrupted', minutes=round((time.time() - started) / 60, 1))
        raise
    except (Exception, SystemExit) as error:  # SystemExit: a step refuses to run (e.g. glass planes rejected)
        traceback.print_exc()
        status.set(scene, name, state='failed', minutes=round((time.time() - started) / 60, 1), error=f'{type(error).__name__}: {error}')
        print(f'[hypotheses] {scene}/{name} FAILED, continuing with the next run', flush=True)
        return False
    finally:
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- time estimate

JOINT_FRACTION = 0.3  # ReflectionOptimizationParams.joint_fraction (the repository default; not passed)


def variant_seconds(scene, spec, schedule, phase_one=True, phase_two=True):
    """Estimated seconds of one variant on one scene (TIME_MODEL); phase_one: include its own Phase I; phase_two: its
    Phase II (False: only the joint stage is left)."""
    m = TIME_MODEL
    if spec.results_of:
        return 60.0
    total = 0.0
    if spec.joint:
        steps = JOINT_FRACTION * schedule['phase2']
        if spec.alpha_only:
            total += steps * m.get('alpha_joint', m['phase1'])[scene] * 2 + 60 * m['alpha_only_min'][scene]
        else:
            factor = m.get('joint_factor', 1.4)
            factor = factor[scene] if isinstance(factor, dict) else factor  # per scene (lab_main) or one value
            total += steps * m[spec.renderer()][scene] * factor + 60 * m['evaluate_min'][scene]
    if not phase_two:
        return total
    if spec.share_phase2:  # Phase II copied: its test render and scores only (plus the joint stage above)
        return total + 60 * m['evaluate_min'][scene]
    separates = '--ignore_clean_images' not in spec.model  # no_separation: no glass planes, no plane sweep
    if phase_one:
        total += schedule['phase1'] * m['phase1'][scene] + (60 * m['phase1_steps_min'][scene] if separates else 0)
    if spec.phase1_only:
        return total + 60 * ((m['extract_min'] if separates else 0) + m['direct_eval_min'][scene])
    if spec.alpha_only:
        return total + schedule['phase2'] * m['alpha_only'][scene] + 60 * m['alpha_only_min'][scene]
    total += schedule['phase2'] * m[spec.renderer()][scene] + 60 * m['evaluate_min'][scene]
    if spec.glass is not None:
        total += 60 * m['extract_min']
    return total


def estimate_seconds(root, scenes, names, variants, schedule, render_tests=0):
    """Remaining time of the given variants (finished ones and finished Phase I count zero)."""
    total, phase_one_done = 0.0, set()
    for scene in scenes:
        sched = scene_schedule(schedule, scene)
        for name in names:
            spec = variants[name]
            if spec.external or finished(Path(root) / scene / name, method_name(spec, sched)):
                continue
            owner = Path(root) / scene / spec.source
            copied = variants[spec.source].source != spec.source  # the owner's Phase I is itself a copy (residual_ramp)
            needs_phase_one = not copied and (scene, spec.source) not in phase_one_done and not phase_one_complete(owner, sched)
            phase_one_done.add((scene, spec.source))
            phase_two_left = not (spec.joint and finished(Path(root) / scene / name, phase_two_method(sched)))
            total += variant_seconds(scene, spec, sched, needs_phase_one, phase_two_left)
        total += render_tests * 60 * TIME_MODEL['render_test_min'][scene]
    return total


def print_estimate(title, seconds):
    hours = seconds / 3600
    print(f'[hypotheses] {title}: about {hours:.1f} h remaining (range {0.75 * hours:.1f}-{1.3 * hours:.1f} h)', flush=True)


# ---------------------------------------------------------------- statistics and reports

HIGHER_IS_BETTER = {'PSNR': True, 'SSIM': True, 'LPIPS': False, 'PSNR-M': True, 'SSIM-M': True, 'LPIPS-M': False, 'PSNR out-of-mask': True}


@dataclass(frozen=True)
class Prediction:
    """
    The predicted value of A - B for one metric. kind 'better': A beats B (direction by metric), predicted mean in
    [low, high]. kind 'equal': |A - B| < margin.
    """
    kind: str
    low: float
    high: float
    margin: float = 0.0


@dataclass(frozen=True)
class Comparison:
    a: str  # the variant the hypothesis expects to be better (or equal, for 'equal')
    b: str
    predictions: dict = field(default_factory=dict)  # {scene: {metric: Prediction}}


def per_view(model, method):
    path = Path(model) / 'per_view.json'
    if not path.exists():
        return None
    return json.loads(path.read_text()).get(method)


def paired(a_views, b_views, metric, resamples=10000, seed=0):
    """A - B per view: mean, bootstrap 95% CI of the mean, views where A is better, view count."""
    names = sorted(set(a_views) & set(b_views))
    deltas = np.array([a_views[n][metric] - b_views[n][metric] for n in names
                       if a_views[n].get(metric) is not None and b_views[n].get(metric) is not None], dtype=np.float64)
    if len(deltas) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = deltas[rng.integers(0, len(deltas), (resamples, len(deltas)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    better = int((deltas > 0).sum() if HIGHER_IS_BETTER.get(metric, True) else (deltas < 0).sum())
    return {'mean': float(deltas.mean()), 'ci': [float(low), float(high)], 'a_better_views': better, 'views': int(len(deltas))}


def verdict(stats, metric, prediction):
    """'confirmed' / 'refuted' / 'inconclusive' from the bootstrap CI of A - B."""
    if stats is None:
        return 'missing'
    low, high = stats['ci']
    if prediction.kind == 'equal':
        if -prediction.margin < low and high < prediction.margin:
            return 'confirmed'
        if low > prediction.margin or high < -prediction.margin:
            return 'refuted'
        return 'inconclusive'
    sign = 1 if HIGHER_IS_BETTER.get(metric, True) else -1
    low, high = sorted((sign * low, sign * high))
    if low > 0:
        return 'confirmed'
    if high < 0:
        return 'refuted'
    return 'inconclusive'


def compare(root, scenes, comparison, method_a, method_b=None):
    """Rows of one comparison: every predicted metric of every scene."""
    rows = []
    for scene in scenes:
        a = per_view(Path(root) / scene / comparison.a, method_a)
        b = per_view(Path(root) / scene / comparison.b, method_b or method_a)
        for metric, prediction in comparison.predictions.get(scene, {}).items():
            stats = paired(a, b, metric) if a and b else None
            rows.append({'scene': scene, 'comparison': f'{comparison.a} - {comparison.b}', 'metric': metric,
                         'predicted': (('|d| < %.2f' % prediction.margin) if prediction.kind == 'equal'
                                       else f'≥ {prediction.low:+.2f}' if prediction.high == float('inf')
                                       else f'{prediction.low:+.2f} .. {prediction.high:+.2f}'),
                         'kind': prediction.kind, 'stats': stats, 'verdict': verdict(stats, metric, prediction),
                         'in_predicted_range': None if stats is None else bool(prediction.low <= stats['mean'] <= prediction.high)})
    return rows


def _load_png(path, gray=False):
    from PIL import Image

    image = np.asarray(Image.open(path), dtype=np.float64)
    if gray and image.ndim == 3:
        image = image[..., 0]
    return image


def _psnr(sse, count):
    return float(10 * np.log10(255.0 ** 2 / (sse / count))) if count else None


def region_split(folder_a, folder_b):
    """
    H3: glass pixels by coverage, from the --components renders of A (multi-plane) and B (single plane): 'new' =
    covered by A only, 'both', 'neither', 'b_only'. Per region: pixel share, PSNR of A and B (pooled over views),
    and the share of the total glass error reduction (SSE_B - SSE_A) that falls in it.
    """
    folder_a, folder_b = Path(folder_a), Path(folder_b)
    names = sorted(set(p.name for p in (folder_a / 'renders').glob('*.png')) & set(p.name for p in (folder_b / 'renders').glob('*.png')))
    regions = ('new', 'both', 'neither', 'b_only')
    sse = {r: [0.0, 0.0] for r in regions}
    count = {r: 0 for r in regions}
    for name in names:
        gt = _load_png(folder_a / 'gt' / name)
        render_a, render_b = _load_png(folder_a / 'renders' / name), _load_png(folder_b / 'renders' / name)
        glass = _load_png(folder_a / 'glass_masks' / name, True) > 127
        valid_path = folder_a / 'valid_masks' / name
        if valid_path.exists():
            glass &= _load_png(valid_path, True) > 127
        covered_a = _load_png(folder_a / 'patches' / name).sum(-1) > 0
        covered_b = _load_png(folder_b / 'patches' / name).sum(-1) > 0
        masks = {'new': glass & covered_a & ~covered_b, 'both': glass & covered_a & covered_b,
                 'neither': glass & ~covered_a & ~covered_b, 'b_only': glass & ~covered_a & covered_b}
        error_a, error_b = ((render_a - gt) ** 2).sum(-1), ((render_b - gt) ** 2).sum(-1)
        for region, mask in masks.items():
            sse[region][0] += float(error_a[mask].sum())
            sse[region][1] += float(error_b[mask].sum())
            count[region] += int(mask.sum()) * 3
    pixels = sum(count.values())
    reduction = sum(sse[r][1] - sse[r][0] for r in regions)
    return {'views': len(names), 'glass_pixels': pixels // 3,
            'regions': {r: {'pixel_share': count[r] / pixels if pixels else None,
                            'psnr_a': _psnr(sse[r][0], count[r]), 'psnr_b': _psnr(sse[r][1], count[r]),
                            'share_of_gain': (sse[r][1] - sse[r][0]) / reduction if reduction else None} for r in regions}}


def agreement(folder_x, folder_y):
    """H4: PSNR between two renders of the same views (pooled), on all pixels and on the glass mask."""
    folder_x, folder_y = Path(folder_x), Path(folder_y)
    names = sorted(set(p.name for p in (folder_x / 'renders').glob('*.png')) & set(p.name for p in (folder_y / 'renders').glob('*.png')))
    sse_all = sse_glass = 0.0
    count_all = count_glass = 0
    for name in names:
        x, y = _load_png(folder_x / 'renders' / name), _load_png(folder_y / 'renders' / name)
        glass = _load_png(folder_x / 'glass_masks' / name, True) > 127
        error = ((x - y) ** 2).sum(-1)
        sse_all += float(error.sum())
        count_all += error.size * 3
        sse_glass += float(error[glass].sum())
        count_glass += int(glass.sum()) * 3
    return {'views': len(names), 'psnr_all': _psnr(sse_all, count_all), 'psnr_glass': _psnr(sse_glass, count_glass)}


def phase_cost(model, phase):
    """From <model>/<phase>/training.jsonl: total seconds (summed over resumed sessions), peak VRAM, final points,
    and seconds per iteration over the first and last fifth of the iterations."""
    path = Path(model) / phase / 'training.jsonl'
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        return None
    sessions = {}
    for row in rows:
        sessions.setdefault(row.get('session_id'), []).append(row)
    total = sum(max(r.get('elapsed_seconds', 0.0) for r in group) for group in sessions.values())
    longest = max(sessions.values(), key=len)
    timed = [(r['iteration'], r['elapsed_seconds']) for r in longest if 'elapsed_seconds' in r and 'iteration' in r]

    def rate(part):
        if len(part) < 2 or part[-1][0] == part[0][0]:
            return None
        return (part[-1][1] - part[0][1]) / (part[-1][0] - part[0][0])

    fifth = max(2, len(timed) // 5)
    return {'seconds': total, 'peak_vram_mb': max((r.get('peak_vram_mb', 0.0) for r in rows), default=None),
            'points': rows[-1].get('points'), 'iterations': rows[-1].get('iteration'),
            'seconds_per_iteration_first_fifth': rate(timed[:fifth]), 'seconds_per_iteration_last_fifth': rate(timed[-fifth:])}


def result(model, method):
    path = Path(model) / 'results.json'
    return json.loads(path.read_text()).get(method) if path.exists() else None


def _fmt(value, digits=3):
    return '—' if value is None else (f'{value:.{digits}f}' if isinstance(value, float) else str(value))


def comparison_table(rows):
    lines = ['| Scene | A − B | Metric | Predicted | Measured mean [95% CI] | A better (views) | In range | Verdict |',
             '|---|---|---|---|---|---|---|---|']
    for row in rows:
        s = row['stats']
        measured = '—' if s is None else f'{s["mean"]:+.3f} [{s["ci"][0]:+.3f}, {s["ci"][1]:+.3f}]'
        views = '—' if s is None else f'{s["a_better_views"]}/{s["views"]}'
        in_range = '—' if row['in_predicted_range'] is None else ('yes' if row['in_predicted_range'] else 'no')
        lines.append(f'| {row["scene"]} | {row["comparison"]} | {row["metric"]} | {row["predicted"]} | {measured} | {views} | {in_range} | **{row["verdict"]}** |')
    return '\n'.join(lines)


def means_table(root, scenes, names, method, columns=('PSNR', 'SSIM', 'LPIPS', 'PSNR-M', 'SSIM-M', 'LPIPS-M', 'PSNR out-of-mask', 'FPS')):
    """`method`: one name, or a function scene -> name (per-scene schedules)."""
    lines = ['| Scene | Variant | ' + ' | '.join(columns) + ' |', '|' + '---|' * (len(columns) + 2)]
    for scene in scenes:
        key = method(scene) if callable(method) else method
        for name in names:
            values = result(Path(root) / scene / name, key) or {}
            lines.append(f'| {scene} | {name} | ' + ' | '.join(_fmt(values.get(c)) for c in columns) + ' |')
    return '\n'.join(lines)


def write_report(key, title, sections, data):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    text = f'# {title}\n\nWritten {time.strftime("%Y-%m-%d %H:%M")} by {key}.py.\n\n' + '\n\n'.join(sections) + '\n'
    (OUTPUT / f'{key}_report.md').write_text(text)
    (OUTPUT / f'{key}_report.json').write_text(json.dumps(data, indent=2, default=str))
    print('\n' + text, flush=True)
    print(f'[hypotheses] report: {OUTPUT / (key + "_report.md")}', flush=True)


VERDICT_RULE = ('Verdict rule: from the per-view differences A − B on the same test views, 10 000 bootstrap resamples of '
                'the mean. "better" predictions: **confirmed** when the 95% CI lies entirely on A\'s side of 0, **refuted** '
                'when it lies entirely on B\'s side, otherwise **inconclusive**. "equal" predictions: confirmed when the CI '
                'lies inside ±margin. One seed per variant: the CI covers the spread over views, not over training runs.')


# ---------------------------------------------------------------- main

def check_environment():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available: run `source setup_local.sh --env` and use .conda/bin/python')
    import gaussian_renderer  # noqa: F401  (puts the in-place diff_surfel_anych build on sys.path)
    import diff_surfel_anych  # noqa: F401
    import gsplat  # noqa: F401
    import simple_knn._C  # noqa: F401

    free, total = torch.cuda.mem_get_info()
    print(f'[hypotheses] {torch.cuda.get_device_name(0)}: {free / 2**30:.1f} of {total / 2**30:.1f} GB free', flush=True)
    if free < 4.5 * 2**30:
        print('[hypotheses] WARNING: less than 4.5 GB free on the GPU; close other GPU programs or expect out-of-memory errors', flush=True)


def main(key, description, root, schedule, variants, names, report, render_tests=0, extra_runs=None, argv=None, default_scenes=None):
    """
    The command line of one script. `names`: its variants, in run order per scene; `report(scenes)` writes its
    report; `extra_runs(scenes, status)` runs after the variants (the H4 render test). `schedule`: one for every scene
    or one per scene (scene_schedule).
    """
    default_scenes = tuple(default_scenes or DEFAULT_SCENES)
    parser = ArgumentParser(description=description)
    parser.add_argument('--scenes', default=','.join(default_scenes), help=f'comma-separated, from {", ".join(SCENES)} (default: {",".join(default_scenes)})')
    parser.add_argument('--only', default='', help=f'comma-separated subset of the variants ({", ".join(names)})')
    parser.add_argument('--order', choices=('scene', 'variant'), default='scene',
                        help='scene: every variant of a scene, then the next scene (default); variant: a variant on every scene, then the next variant')
    parser.add_argument('--dry_run', action='store_true', help='print the plan, the commands and the time estimate; nothing runs')
    parser.add_argument('--report', action='store_true', help='only write the report from the finished runs')
    parser.add_argument('--no_report', action='store_true', help='do not write the report at the end (parallel workers)')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    scenes = [s.strip() for s in args.scenes.split(',') if s.strip()]
    unknown = [s for s in scenes if s not in SCENES]
    if unknown:
        raise SystemExit(f'unknown scenes {unknown}; expected some of {list(SCENES)}')
    if args.only:
        chosen = [n.strip() for n in args.only.split(',') if n.strip()]
        wrong = [n for n in chosen if n not in names]
        if wrong:
            raise SystemExit(f'--only {wrong}: not variants of this script ({", ".join(names)})')
        names = tuple(n for n in names if n in chosen)
    for scene in scenes:
        if not (SCENES[scene][0] / 'colmap' / 'frames.json').exists():
            raise SystemExit(f'{SCENES[scene][0]} has no colmap/frames.json')
    os.chdir(REPO)
    root = Path(root)

    if args.report:
        report(scenes)
        return
    print(f'[hypotheses] {key}: {description}')
    print(f'[hypotheses] folder {root}')
    for scene in scenes:
        sched = scene_schedule(schedule, scene)
        joint = any(variants[n].joint for n in names)
        print(f'[hypotheses] {scene} (-r {SCENES[scene][1]}): Phase I {sched["phase1"]} iterations'
              + ('' if sched.get('phase2') is None else f', Phase II {sched["phase2"]} iterations'
                 + (f' + joint stage {round(JOINT_FRACTION * sched["phase2"])}' if joint else ' (no joint stage)')))
        for name in names:
            spec = variants[name]
            model = root / scene / name
            state = 'finished' if finished(model, method_name(spec, sched)) else 'to run'
            if state == 'to run' and spec.joint and finished(model, phase_two_method(sched)):
                state = 'to run (Phase II done; joint stage left)'
            source = (f' (copies the Phase II results of {spec.results_of})' if spec.results_of
                      else '' if spec.source == name else f' (Phase I copied from {spec.source})')
            print(f'  {scene}/{name}: {state}{source}')
            if args.dry_run and state.startswith('to run') and spec.results_of is None:
                if spec.joint and state != 'to run':
                    tool = 'train_no_reflection_field.py --joint' if spec.alpha_only else 'train_joint.py'
                    print(f'    joint:   python {tool} {shlex.join(reflection_argv(scene, model, spec, sched))}')
                    continue
                if spec.source != name:
                    print(f'    Phase I: python train.py {shlex.join(phase_one_argv(scene, root / scene / spec.source, variants[spec.source], sched))}')
                else:
                    print(f'    Phase I: python train.py {shlex.join(phase_one_argv(scene, model, spec, sched))}')
                if spec.glass is not None:
                    print(f'    glass:   python extract_glass.py {shlex.join(base_argv(scene, model, spec) + list(spec.glass))}')
                if spec.alpha_only:
                    print(f'    alpha:   python train_no_reflection_field.py {shlex.join(reflection_argv(scene, model, spec, sched))}')
                elif not spec.phase1_only:
                    print(f'    Phase II: python train_reflection.py {shlex.join(reflection_argv(scene, model, spec, sched))}'
                          + ('   [hard gating, in-process]' if spec.hard_gating else ''))
                if spec.joint:
                    tool = 'train_no_reflection_field.py --joint' if spec.alpha_only else 'train_joint.py'
                    print(f'    joint:   python {tool} {shlex.join(reflection_argv(scene, model, spec, sched))}')
    print_estimate(key, estimate_seconds(root, scenes, names, variants, schedule, render_tests))
    if args.dry_run:
        return

    with gpu_lock():
        check_plan(root, schedule)
        check_environment()
        status = Status(root / 'status.json')
        failures = []
        runs = [(scene, name) for name in names for scene in scenes] if args.order == 'variant' else \
               [(scene, name) for scene in scenes for name in names]
        print('[hypotheses] run order: ' + ', '.join(f'{scene}/{name}' for scene, name in runs), flush=True)
        for scene, name in runs:
            if not run_variant(root, scene, name, variants, scene_schedule(schedule, scene), status):
                failures.append(f'{scene}/{name}')
        if extra_runs is not None:
            failures += extra_runs(scenes, status)
    if not args.no_report:
        report(scenes)
    if failures:
        print(f'[hypotheses] failed: {", ".join(failures)} (see {root / "status.json"} and the log above)', flush=True)
