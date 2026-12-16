"""
Baseline reruns on Kaggle (GPU T4 x2) for a fair comparison: every method at the same per-dataset resolution
(VSGD -r 1, WayveScene101 -r 2, 3D-FRONT-T -r 1), each with its own code, defaults and iteration count.

Jobs now (2026-12-09), each pinned to its T4 (JOB_GPU): GPU 0 Deformable 3DGS VSGD/0806 -r 1 then VSGD/0763 -r 1, GPU 1
Deformable 3DGS WayveScene101/scene_025 -r 2. The user's rules: a session ends as soon as one GPU has finished its jobs
(END_WHEN_ONE_GPU_DONE; --kaggle_auto then waits for a rebalance), and --kaggle_auto stops a session at 10 min of quota
left and starts the next one (it may run its full 12 h). Controlled from the user's Windows computer since 2026-12-09
(rclone + kaggle CLI there; push with RERUNS_SKIP_INPUTS=1 to keep the inputs already on Drive).
Jobs of 2026-12-06, each pinned to its T4 (JOB_GPU):
    GPU 0, one after another: Deformable 3DGS VSGD/0806 -r 1, WayveScene101/scene_025 -r 2, VSGD/0763 -r 1 (they ran
        out of memory on the 6 GB laptop GPU; resumed from its checkpoints); the session ends when all three are done.
    GPU 1: glint_wayve_r2_scale (below) -- moved to the lab GPU on 2026-12-06 (RUN_ELSEWHERE): GPU 1 has no job.
Earlier jobs:
    spectromotion_wayve_r2   SpectroMotion   WayveScene101/scene_001  -r 2        (was -r 1; finished 2026-12-06)
    glint_3dfront_r1         GLINT           3D-FRONT-T/scene_1       ratio 1.0   (was 0.5; the authors' scene YAML
                                                                                    otherwise: spatial_scale 4.27,
                                                                                    perceptual loss from 45k)
    deformable_wayve_r2      Deformable 3DGS WayveScene101/scene_001  -r 2        (was -r 1; now run locally, see
                                                                                    RUN_ELSEWHERE)
    glint_wayve_r2_scale     GLINT           WayveScene101/scene_001  ratio 0.5, spatial_scale 30.898 (was GLINT's
                                                                                    default 1.0; 30.898 = the 3DGS
                                                                                    camera extent of the scene)
The VSGD reruns (RT-Splatting -r 1, GLINT -r 1 with spatial_scale 6.81) need more than 16 GB and run on Modal.

Checkpoints: every 1000 iterations in every job (GLINT --save-every 1000, SpectroMotion --checkpoint_interval 1000,
Deformable 3DGS D3G_CHECKPOINT_INTERVAL=1000 with its resume patch). A session ends when every job is finished, or
when Kaggle stops it (12 h); the next session pulls the runs back from Drive and every job resumes from its last
checkpoint. The script itself sets no time limits: Drive sync every PUSH_MINUTES is its only periodic action.

ON THIS COMPUTER (kaggle CLI logged in once with `kaggle auth login`)
    cd /mnt/passport/Lighting_GS/vigor_gs_quan_dang/baseline_bench
    python reruns_kaggle_t4.py --kaggle_push      # uploads what changed, starts a session (GPU T4 x2, internet on)
    python reruns_kaggle_t4.py --kaggle_status    # session state, quota, job states, last log lines
    python reruns_kaggle_t4.py --kaggle_logs      # follow the live log (Ctrl+C stops following, not the run)
  Run --kaggle_push again whenever a session has ended, until --kaggle_status reports all jobs finished.
  Or let this computer do it (background, survives closing the terminal; the computer must stay on):
    python reruns_kaggle_t4.py --kaggle_auto_detach   # start the watcher and show its log
    python reruns_kaggle_t4.py --kaggle_auto_attach   # show its log again;  --kaggle_auto_stop ends it
  The watcher starts a session whenever none runs and quota is left, and checks every session: when the weekly GPU
  quota is down to 15 min (RERUNS_STOP_MINUTES), it asks the running session to stop (it copies the runs to Drive and
  ends) and starts the next one with those minutes left. Kaggle lets a session that started inside the quota run its
  full 12 h, about 42 h a week instead of 30. A session that started with 15 min or less left is not stopped.
  The stop is the one deliberate time-based action, by quota; the jobs lose at most their work since the last
  checkpoint (1000 iterations).
  --upload_bundle uploads the inputs without starting a session; --refresh_rclone renews the Drive token dataset
  after `rclone config reconnect gdrive:`.

Drive (rclone remote gdrive), DACN_HK261/results/baselines_summary/reruns/:
    inputs/    code of GLINT, SpectroMotion, Deformable-3D-Gaussians and the two scenes (from vigor_gs_data)
    envs/      the built conda environments (built once on Kaggle, about 1 h; restored in later sessions)
    runs/<Method>/<Scene>_<setting>/   models, checkpoints, test renders, results.json
    logs/, status.json, kaggle_sessions.json
"""

import datetime
import hashlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

DRIVE = os.environ.get('RERUNS_DRIVE', 'gdrive:DACN_HK261/results/baselines_summary/reruns')
DRIVE_INPUTS, DRIVE_ENVS, DRIVE_RUNS, DRIVE_LOGS = (f'{DRIVE}/{name}' for name in ('inputs', 'envs', 'runs', 'logs'))
KAGGLE_USER = os.environ.get('KAGGLE_USER', 'dangmauanhquan')
KERNEL = f'{KAGGLE_USER}/baseline-reruns-t4'
RCLONE_DATASET = f'{KAGGLE_USER}/vigor-gs-rclone'  # private: the [gdrive] section of rclone.conf (shared with the ablations)
ACCELERATOR = 'NvidiaTeslaT4'  # GPU T4 x2
PUSH_MINUTES = 10  # Drive sync interval (the only periodic action)
HEARTBEAT_MINUTES = 10  # progress print interval
POLL_SECONDS = 30
MIN_FREE_RAM_GB = 8  # a second job starts only with this much host RAM available
MAX_ATTEMPTS = 2  # launches of one job per session before it is left for the next session
RCLONE_VERSION = 'v1.68.2'
CHECKPOINT_INTERVAL = 1000
# --kaggle_auto (this computer) checks every session: when the weekly GPU quota left is down to AUTO_STOP_MINUTES, the
# running session is asked (STOP_FLAG on Drive) to stop its jobs, copy everything to Drive and end, and the next session
# starts with those few minutes left; Kaggle lets a session that started inside the quota run its full 12 h. A session
# that itself started within AUTO_STOP_MINUTES of the quota is not stopped (stopping it would leave no quota to restart).
STOP_FLAG = f'{DRIVE}/control/stop.json'
STOP_CHECK_SECONDS = 60  # how often a session looks for STOP_FLAG
AUTO_STOP_MINUTES = float(os.environ.get('RERUNS_STOP_MINUTES', '10'))  # the user's choice, 2026-12-09 (was 15)
AUTO_POLL_SECONDS = 300
AUTO_MIN_PUSH_GAP_MINUTES = 15  # a new session is not pushed sooner than this after the previous push

HOME = Path('/kaggle/bl')  # every session sees the same absolute paths (conda envs and run records hold them)
WORKSPACE = HOME / 'Lighting_GS'  # the repositories and datasets/, laid out as on the lab computer
DATASETS = WORKSPACE / 'datasets'
CONDA = HOME / 'miniforge3'
RUNS, LOGS, PREPARED = HOME / 'runs', HOME / 'logs', HOME / 'glint_prepared'
OPTIX_DIR = HOME / 'nvidia_userlibs'  # libnvoptix / libnvidia-rtcore of this session's driver, when the image lacks them

REPOS = {'glint': 'GLINT', 'spectromotion': 'SpectroMotion', 'deformable': 'Deformable-3D-Gaussians', 'rt': 'vigor_gs_viet_huynh'}
# (scene folder in vigor_gs_data, archive, GLINT needs it: its glint/diffrens/ preprocessing must be there).
# 3D-FRONT-T/scene_1 (data_3dfront_scene_1.tar) left with GLINT 3D-FRONT-T, which finished on Modal.
SCENES = {'wayve': ('WayveScene101/scene_001', 'data_wayve_scene_001.tar', True),
          'vsgd_0763': ('VSGD/0763', 'data_vsgd_0763.tar', False),
          'vsgd_0806': ('VSGD/0806', 'data_vsgd_0806.tar', False),
          'wayve_025': ('WayveScene101/scene_025', 'data_wayve_scene_025.tar', False),
          # 2026-12-09: RT-Splatting on the other scenes
          'wayve_005': ('WayveScene101/scene_005', 'data_wayve_scene_005.tar', False),
          '3dfront_2': ('3D-FRONT-T/scene_2', 'data_3dfront_scene_2.tar', False),
          '3dfront_3': ('3D-FRONT-T/scene_3', 'data_3dfront_scene_3.tar', False)}
CODE_SKIP_DIRS = {'.git', '.github', '.conda', '.cache', '.pytest_cache', '.build_tmp', '.pip_cache', '.pip_tmp', '.tmp',
                  '__pycache__', 'build', 'output', '.ipynb_checkpoints', 'dist'}
CODE_SKIP_SUFFIXES = ('.pyc', '.so', '.o', '.pth', '.pt', '.mp4', '.zip', '.tar', '.gz')

# Conda environments: what each consists of (relative to HOME) and the files whose change means a rebuild.
ENVS = {
    'base': {'paths': ['miniforge3'], 'exclude': ['miniforge3/envs/*', 'miniforge3/pkgs/*']},
    'spectromotion': {'paths': ['miniforge3/envs/spectromotion', 'Lighting_GS/SpectroMotion'],
                      'exclude': ['Lighting_GS/SpectroMotion/output', 'Lighting_GS/SpectroMotion/.cache/pip'],
                      'key_files': ['SpectroMotion/setup_colab_t4.sh', 'SpectroMotion/requirements.txt']},
    'glint': {'paths': ['Lighting_GS/GLINT'],
              'exclude': ['Lighting_GS/GLINT/results*', 'Lighting_GS/GLINT/.cache/pip', 'Lighting_GS/GLINT/.cache/tmp'],
              'key_files': ['GLINT/setup_colab_t4.sh', 'GLINT/requirements.txt', 'GLINT/pyproject.toml']},
    'deformable': {'paths': ['miniforge3/envs/deformable_gaussian_env', 'Lighting_GS/Deformable-3D-Gaussians'],
                   'exclude': ['Lighting_GS/Deformable-3D-Gaussians/output'],
                   'key_files': ['Deformable-3D-Gaussians/setup_colab_t4.sh']},
    'rt': {'paths': ['miniforge3/envs/rtsplat', 'Lighting_GS/vigor_gs_viet_huynh'],
           'exclude': ['Lighting_GS/vigor_gs_viet_huynh/output', 'Lighting_GS/vigor_gs_viet_huynh/.tmp'],
           'key_files': ['vigor_gs_viet_huynh/setup_colab_t4.sh', 'vigor_gs_viet_huynh/requirements.txt']},
}

# Activation (each repository's own T4 script) and the variables that point it at the Kaggle layout.
ACTIVATE = {
    'spectromotion': f'export SM_REPO={shlex.quote(str(WORKSPACE / "SpectroMotion"))} SM_CONDA_ROOT={shlex.quote(str(CONDA))}\n'
                     'source "$SM_REPO/setup_colab_t4.sh" --activate-only || exit 3\n',
    'deformable': f'export D3G_REPO={shlex.quote(str(WORKSPACE / "Deformable-3D-Gaussians"))} D3G_CONDA_ROOT={shlex.quote(str(CONDA))}\n'
                  'source "$D3G_REPO/setup_colab_t4.sh" --activate-only || exit 3\n',
    'rt': f'export RT_REPO={shlex.quote(str(WORKSPACE / "vigor_gs_viet_huynh"))} RT_CONDA_ROOT={shlex.quote(str(CONDA))}\n'
          'source "$RT_REPO/setup_colab_t4.sh" --activate-only || exit 3\n',
    'glint': f'export GLINT_WORK={shlex.quote(str(HOME))} GLINT_WORKSPACE={shlex.quote(str(WORKSPACE))} '
             f'GLINT_REPO={shlex.quote(str(WORKSPACE / "GLINT"))} GLINT_CONDA_ROOT={shlex.quote(str(CONDA))} GLINT_MIN_FREE_GB=15\n'
             f'export LD_LIBRARY_PATH={shlex.quote(str(OPTIX_DIR))}${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}\n',
}
GLINT_CHECK = r'''
import torch, gsplat.csrc, diff_surfel_tracing
from diff_surfel_tracing import SurfelTracer
assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5)
SurfelTracer()  # loads the OptiX module through the driver's libnvoptix
x = torch.randn(64, 64, device="cuda", requires_grad=True); x.square().mean().backward()
print("GLINT environment ok:", torch.__version__, torch.cuda.get_device_name())
'''
INSTALL = {
    'spectromotion': ACTIVATE['spectromotion'].split('\n')[0] + '\nbash "$SM_REPO/setup_colab_t4.sh" --install\n',
    'deformable': ACTIVATE['deformable'].split('\n')[0] + '\nbash "$D3G_REPO/setup_colab_t4.sh" --install\n',
    'rt': ACTIVATE['rt'].split('\n')[0] + '\nbash "$RT_REPO/setup_colab_t4.sh" --install\n',
    'glint': ACTIVATE['glint'] + 'bash "$GLINT_REPO/setup_colab_t4.sh" install\n',
}
CHECK = {
    'spectromotion': ACTIVATE['spectromotion'].split('\n')[0] + '\nbash "$SM_REPO/setup_colab_t4.sh" --check\n',
    'deformable': ACTIVATE['deformable'].split('\n')[0] + '\nbash "$D3G_REPO/setup_colab_t4.sh" --check\n',
    'rt': ACTIVATE['rt'].split('\n')[0] + '\nbash "$RT_REPO/setup_colab_t4.sh" --check\n',
    # The setup's own check also dry-runs a scene; after a restore, loading the extensions on the GPU is the test.
    'glint': ACTIVATE['glint'] + 'source "$GLINT_REPO/setup_colab_t4.sh" --activate-only || exit 3\ncd "$GLINT_REPO"\n'
             f'.conda/bin/python -c {shlex.quote(GLINT_CHECK)}\n',
}


GLINT_SCRIPTS = {'WayveScene101': 'run_wayvescene.py', '3D-FRONT-T': 'run_3DFRONTT.py'}


def glint_job(run, dataset, folder, scene, extra):
    """A GLINT run: outputs in RUNS/<run>/<folder>/<scene> (GLINT_COLAB_RESULTS_ROOT), _prepared links outside."""
    root = RUNS / run
    script = (ACTIVATE['glint'] + f'export GLINT_RESULTS_LOCAL={shlex.quote(str(root))} '
              f'GLINT_LOGS_LOCAL={shlex.quote(str(LOGS / "glint"))}\n'
              'source "$GLINT_REPO/setup_colab_t4.sh" --activate-only || exit 3\n'
              'cd "$GLINT_REPO"\n'
              f'.conda/bin/python -u {GLINT_SCRIPTS[dataset]} --scenes {scene} {extra} --ray-chunk-size 0 --num-workers 2 '
              f'--data-root {shlex.quote(str(DATASETS / dataset))} --output-root {shlex.quote(str(PREPARED / run))}\n')
    return script, root / folder / scene


# 2026-12-09: the laptop checkpoints carry a CUDA RNG state of another size ("RNG state is wrong size" on the T4). The
# code bundle on Drive predates the fix in train.py, so the job applies it in place (idempotent) before training.
D3G_RNG_PATCH = r'''
import pathlib
p = pathlib.Path("train.py"); s = p.read_text()
old = '    torch.cuda.set_rng_state(rng["cuda"].cpu())\n'
new = ('    try:  # a checkpoint from another GPU / torch build may carry a CUDA RNG state of another size\n'
       '        torch.cuda.set_rng_state(rng["cuda"].cpu())\n'
       '    except RuntimeError as error:\n'
       '        print("[resume] CUDA RNG state not restored ({}); training continues with a fresh CUDA RNG".format(error), flush=True)\n')
if old in s and "CUDA RNG state not restored" not in s:
    p.write_text(s.replace(old, new)); print("train.py: CUDA RNG restore made tolerant")
'''


def deformable_job(runner, dataset, run, scene, resolution):
    """A Deformable 3DGS scene through the repository's own runner (train -> render -> metrics), as
    Deformable-3D-Gaussians/run_remaining_scenes.py runs it locally; outputs in RUNS/<run>/<scene>."""
    return (f'export D3G_CHECKPOINT_INTERVAL={CHECKPOINT_INTERVAL} PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128\n'
            + ACTIVATE['deformable'] + 'cd "$D3G_REPO"\n'
            f'python -c {shlex.quote(D3G_RNG_PATCH)}\n'
            f'python -u {runner} --scenes {scene} -r {resolution} --data_root {shlex.quote(str(DATASETS / dataset))} '
            f'--output_root {shlex.quote(str(RUNS / run))}\n')


RT_ITERATIONS = 61000


def rt_job(folder, run, resolution):
    """An RT-Splatting scene with viet's code, as reruns_modal.py ran VSGD 0758 (the RT-Splatting rows' settings:
    61000 iterations, --init_until_iter 700 --norm_loss_from_iter 700, --ignore_clean_images), through train_resumable.py
    with a full checkpoint every CHECKPOINT_INTERVAL steps (also checkpoints/step_N.pth, for the Drive sync); then
    render.py (test split, no mesh) and metrics.py. A step whose output is already there is skipped (a resumed session)."""
    model, it = shlex.quote(str(RUNS / run)), RT_ITERATIONS
    return ('export RT_NUMBERED_CHECKPOINTS=1 PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128\n' + ACTIVATE['rt']
            + 'cd "$RT_REPO" || exit 3\nset -e\n'
            f'if [ ! -f {model}/point_cloud/iteration_{it}/point_cloud.ply ]; then\n'
            f'  python -u train_resumable.py -s {shlex.quote(str(DATASETS / folder))} -m {model} -r {resolution} --eval '
            f'--ignore_clean_images --data_device auto --data_vram_fraction 0.35 --iterations {it} --init_until_iter 700 --norm_loss_from_iter 700 '
            f'--test_iterations {it // 4} {it // 2} {it} --checkpoint_interval {CHECKPOINT_INTERVAL}\nfi\n'
            f'if [ ! -f {model}/.rendered_{it} ]; then\n'
            f'  python -u render.py -m {model} --skip_train --skip_mesh\n  touch {model}/.rendered_{it}\nfi\n'
            f'[ -f {model}/results.json ] || python -u metrics.py -m {model}\n')


# RT-Splatting on Kaggle (2026-12-09, the user's request): 3D-FRONT-T at -r 1, WayveScene101 at -r 2 (VSGD at -r 1
# needs more than the T4's 16 GB and runs on an L4).
RT_SCENES = (
    ('rt_3dfront_2_r1', '3D-FRONT-T/scene_2', 'RT-Splatting/3D-FRONT-T_scene_2_r1', 1),
    ('rt_3dfront_3_r1', '3D-FRONT-T/scene_3', 'RT-Splatting/3D-FRONT-T_scene_3_r1', 1),
    ('rt_wayve_005_r2', 'WayveScene101/scene_005', 'RT-Splatting/WayveScene101_scene_005_r2', 2),
    ('rt_wayve_025_r2', 'WayveScene101/scene_025', 'RT-Splatting/WayveScene101_scene_025_r2', 2),
)


# Deformable 3DGS scenes that ran out of memory on the user's 6 GB laptop GPU (2026-12-05) at the end of the 3000-step
# warm-up (a single 4.6-6.2 GiB allocation); they resume here from the laptop's checkpoints, copied to Drive.
DEFORMABLE_SCENES = (
    ('deformable_vsgd_0806_r1', 'run_VSGD.py', 'VSGD', 'Deformable 3DGS/VSGD_0806_r1', '0806', 1),
    ('deformable_wayve_025_r2', 'run_wayvescene.py', 'WayveScene101', 'Deformable 3DGS/WayveScene101_scene_025_r2', 'scene_025', 2),
    ('deformable_vsgd_0763_r1', 'run_VSGD.py', 'VSGD', 'Deformable 3DGS/VSGD_0763_r1', '0763', 1),
)
# The GPU each job runs on. 2026-12-09 (the user's split for the other scenes): GPU 0 runs VSGD 0806 then VSGD 0763,
# GPU 1 runs WayveScene101 scene_025 (about the same T4 hours each). A session with a single GPU ignores this.
# Changed the same day: WayveScene101 scene_025 runs out of memory after the warm-up on every attempt (a single 17-28 GiB
# allocation at iteration ~4700-4900 on the T4; 4.6-6.2 GiB at ~3000 on the laptop): taken off Kaggle (RUN_ELSEWHERE)
# until it is fixed, and VSGD 0763 moves to GPU 1.
JOB_GPU = {'deformable_vsgd_0806_r1': 0, 'deformable_vsgd_0763_r1': 1, 'deformable_wayve_025_r2': 1,
           # RT-Splatting after them (2026-12-09): GPU 0 is free first (Deformable VSGD 0806 resumed at ~6k steps)
           'rt_3dfront_2_r1': 0, 'rt_3dfront_3_r1': 0, 'rt_wayve_005_r2': 0, 'rt_wayve_025_r2': 1}
# The user's rule (2026-12-09): with two GPUs, the session ends as soon as one GPU has finished every job pinned to it
# (the other GPU's job goes to Drive and resumes later), so no session keeps running with an idle GPU; --kaggle_auto
# then does not start the next session by itself (the jobs are rebalanced over both GPUs first).
END_WHEN_ONE_GPU_DONE = True
GPU_DONE_PREFIX = 'one GPU finished its jobs'

JOBS = {}
for _name, _runner, _dataset, _run, _scene, _r in DEFORMABLE_SCENES:
    JOBS[_name] = {'env': 'deformable', 'run': _run, 'script': deformable_job(_runner, _dataset, _run, _scene, _r),
                   'model': RUNS / _run / _scene}
for _name, _folder, _run, _r in RT_SCENES:
    JOBS[_name] = {'env': 'rt', 'run': _run, 'script': rt_job(_folder, _run, _r), 'model': RUNS / _run}
for _name, _env, _run, _script, _result in (
    ('spectromotion_wayve_r2', 'spectromotion', 'SpectroMotion/WayveScene101_scene_001_r2',
     # SpectroMotion writes to <repo>/output/wayvescene101/<scene>; <repo>/output links to the run folder.
     ACTIVATE['spectromotion'] + 'cd "$SM_REPO"\n'
     f'python -u run_wayvescene.py --scenes scene_001 -r 2 --checkpoint_interval {CHECKPOINT_INTERVAL}\n',
     'wayvescene101/scene_001'),
    ('glint_3dfront_r1', 'glint', 'GLINT/3D-FRONT-T_scene_1_r1', None, None),
    ('deformable_wayve_r2', 'deformable', 'Deformable 3DGS/WayveScene101_scene_001_r2',
     f'export D3G_CHECKPOINT_INTERVAL={CHECKPOINT_INTERVAL}\n' + ACTIVATE['deformable'] + 'cd "$D3G_REPO"\n'
     f'python -u run_wayvescene.py --scenes scene_001 -r 2 --data_root {shlex.quote(str(DATASETS / "WayveScene101"))} '
     f'--output_root {shlex.quote(str(RUNS / "Deformable 3DGS/WayveScene101_scene_001_r2"))}\n',
     'scene_001'),
    ('glint_wayve_r2_scale', 'glint', 'GLINT/WayveScene101_scene_001_r2_scale30.9', None, None),
):
    if _env == 'glint':
        if _name == 'glint_3dfront_r1':
            _script, _model = glint_job(_run, '3D-FRONT-T', '3d-front-t', 'scene_1', '-r 1')
        else:
            _script, _model = glint_job(_run, 'WayveScene101', 'wayvescene101', 'scene_001', '-r 2 --spatial-scale 30.898')
    else:
        _model = RUNS / _run / _result
    JOBS[_name] = {'env': _env, 'run': _run, 'script': _script, 'model': _model}
# Moved to Modal (reruns_modal.py --jobs glint3dft, L4) on 2026-12-03 at step 44000: Kaggle neither runs it nor touches
# its run folder on Drive any more (OWN_RUNS below comes from JOBS).
# SpectroMotion WayveScene101 ran on Modal from step 27000 to 36840 on 2026-12-04 until the credit ran out; it is back
# here and the next session resumes from checkpoint_00036000.pth on Drive.
MOVED_TO_MODAL = ('glint_3dfront_r1',)
# Deformable 3DGS WayveScene101 -r 2 is trained on the user's own computer (2026-12-04): Kaggle neither runs it nor
# touches its run folder on Drive, and its environment is not restored.
# GLINT WayveScene101 continues on the lab GPU (ws-phieu-499, 2026-12-06) from step_007000.pt, synced to the same
# Drive run folder by glint_wayve_lab.sh: Kaggle must neither run it nor pull/push that folder.
RUN_ELSEWHERE = ('deformable_wayve_r2', 'glint_wayve_r2_scale', 'deformable_wayve_025_r2')
# Finished; their run folders on Drive are complete and no session pulls or pushes them again.
DONE = ('spectromotion_wayve_r2',)  # 2026-12-06 00:45 (Kaggle), ours_40000 in its results.json
# The session ends as soon as these jobs are finished (the user's choice, 2026-12-05/06): the other jobs stop, their runs
# go to Drive, and they resume from their last checkpoint in a later session. Empty: run until everything is finished.
SESSION_ENDS_WITH = ()  # 2026-12-09: replaced by END_WHEN_ONE_GPU_DONE
for _name in MOVED_TO_MODAL + RUN_ELSEWHERE + DONE:
    JOBS.pop(_name)

# Old checkpoints removed locally and on Drive (the newest KEEP stay).
PRUNE = [(JOBS[name]['model'] / 'checkpoints', 'checkpoint_*.pth', 2) for name in ('spectromotion_wayve_r2',) if name in JOBS]
# GLINT (step_NNNNNN.pt) and Deformable 3DGS (step_NNNNNN.pth) also keep their checkpoint as checkpoints/latest.pt(h),
# which they resume from. On Drive only the numbered files are kept (push_steps, the newest KEEP_STEPS): Drive served
# an old revision of an overwritten latest.pt for hours although every upload had landed. pull_steps turns the newest
# numbered file back into latest.pt(h) at the start of a session.
KEEP_STEPS = 2
STEP_PATTERNS = {'step_*.pt': 'latest.pt', 'step_*.pth': 'latest.pth'}
RCLONE_FILTERS = ['--exclude', '*.tmp', '--exclude', '*.partial', '--exclude', '*.write', '--exclude', '_prepared/**',
                  '--exclude', 'checkpoints/step_*.pt', '--exclude', 'checkpoints/step_*.pth',
                  '--exclude', 'checkpoints.previous_*/**', '--exclude', '*.lock']
PUSH_FILTERS = RCLONE_FILTERS + ['--exclude', 'checkpoints/latest.pt', '--exclude', 'checkpoints/latest.pth']
# Only this runner's own run folders are pulled and pushed. Pulling all of runs/ and pushing it back every 10 minutes
# overwrote the Modal GLINT run's newer files on Drive with this session's stale copies (its latest.pt reverted to an
# old 48 MB revision 35 times on 2026-12-02).
OWN_RUNS = sorted({job['run'] for job in JOBS.values()})


def say(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def run(command, check=True, env=None, cwd=None, capture=False):
    result = subprocess.run(command, env=env, cwd=cwd, text=True,
                            stdout=subprocess.PIPE if capture else None, stderr=subprocess.STDOUT if capture else None)
    if check and result.returncode != 0:
        tail = (result.stdout or '')[-3000:] if capture else ''
        raise RuntimeError(f'command failed ({result.returncode}): {" ".join(map(str, command))}\n{tail}')
    return result


# ====================================================================== this computer: inputs and Kaggle control

def lighting_gs():
    return Path(__file__).resolve().parents[2]


def code_included(relative, is_file):
    parts = Path(relative).parts
    if any(p in CODE_SKIP_DIRS or p.endswith('.egg-info') or p.startswith('build.before-') for p in parts):
        return False
    if len(parts) >= 2 and (parts[1].startswith('results') or parts[1].startswith('output')):
        return False  # results*/ and output*/ at the repository top level
    if parts[:2] == ('GLINT', 'GLINT'):  # a stray nested copy
        return False
    return not (is_file and relative.endswith(CODE_SKIP_SUFFIXES))


def data_included(relative):
    return 'clean_image' not in Path(relative).parts


def walk(root, base, keep):
    """(relative path, absolute path) of the files under root that `keep` accepts, pruning directories early."""
    for top, dirs, files in os.walk(root):
        rel_top = os.path.relpath(top, base)
        dirs[:] = sorted(d for d in dirs if keep(os.path.join(rel_top, d), False))
        for name in sorted(files):
            relative = os.path.join(rel_top, name)
            if keep(relative, True):
                yield relative, Path(top) / name


def bundle_items(only=None):
    """{archive name: (base folder, [top-level entries], filter on paths relative to base)}; `only`: just these archives."""
    root = lighting_gs()
    data = root / 'vigor_gs_data'
    items = {f'code_{name}.tar.gz': (root, [folder], code_included) for name, folder in REPOS.items()
             if only is None or f'code_{name}.tar.gz' in only}
    for key, (folder, archive, for_glint) in SCENES.items():
        if only is not None and archive not in only:
            continue
        if not (data / folder / 'colmap' / 'frames.json').exists() or not (data / folder / 'colmap' / 'split.json').exists():
            raise SystemExit(f'{data / folder} needs colmap/ (frames.json, split.json)')
        if for_glint and not (data / folder / 'glint' / 'diffrens' / 'manifest.json').exists():
            raise SystemExit(f'{data / folder} needs glint/diffrens/')
        entries = [f'{folder}/{e}' for e in ('colmap', 'glint', 'frames.csv', 'preprocess.json', 'preprocess_3D_FRONT_T.json')
                   if (data / folder / e).exists()]
        items[archive] = (data, entries, lambda relative, is_file: data_included(relative))
    return items


def inputs_fingerprint():
    h = hashlib.sha256()
    for archive, (base, entries, keep) in sorted(bundle_items().items()):
        for entry in entries:
            path = base / entry
            files = [(entry, path)] if path.is_file() else walk(path, base, keep)
            for relative, absolute in files:
                st = absolute.stat()
                h.update(f'{archive}|{relative}|{st.st_size}|{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def upload_bundle():
    stage = lighting_gs() / '.cache' / 'reruns_bundle'  # / is nearly full on this computer; the data disk is not
    stage.mkdir(parents=True, exist_ok=True)
    files = {}
    for archive, (base, entries, keep) in bundle_items().items():
        target = stage / archive
        say(f'packing {archive}')
        opened = tarfile.open(target, 'w:gz', compresslevel=1) if archive.endswith('.gz') else tarfile.open(target, 'w')
        with opened as tar:
            for entry in entries:
                path = base / entry
                if path.is_file():
                    tar.add(path, arcname=entry)
                    continue
                for relative, absolute in walk(path, base, keep):
                    tar.add(absolute, arcname=relative, recursive=False)
        files[archive] = {'bytes': target.stat().st_size, 'sha256': sha256(target)}
        say(f'  {archive}: {files[archive]["bytes"] / 2**20:.0f} MB')
    names = tarfile.open(stage / 'code_deformable.tar.gz').getnames()
    for needed in ('Deformable-3D-Gaussians/train.py', 'Deformable-3D-Gaussians/setup_colab_t4.sh'):
        if needed not in names:
            raise SystemExit(f'{needed} is missing from the code bundle')
    train = tarfile.open(stage / 'code_deformable.tar.gz').extractfile('Deformable-3D-Gaussians/train.py').read().decode()
    if 'D3G_CHECKPOINT_INTERVAL' not in train:
        raise SystemExit('Deformable-3D-Gaussians/train.py lacks the checkpoint/resume patch')
    names = tarfile.open(stage / 'code_glint.tar.gz').getnames()
    if 'GLINT/third_party/diff-surfel-tracing/third_party/optix/include/optix.h' not in names:
        raise SystemExit('GLINT bundle lacks the OptiX headers')
    manifest = {'created': time.strftime('%Y-%m-%d %H:%M:%S %z'), 'fingerprint': inputs_fingerprint(), 'files': files}
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    say(f'uploading to {DRIVE_INPUTS}')
    includes = [x for name in [*files, 'manifest.json'] for x in ('--include', name)]
    run(['rclone', 'copy', str(stage), DRIVE_INPUTS, *includes, '--transfers', '4', '--stats-one-line', '--stats', '30s'])
    run(['rclone', 'check', str(stage), DRIVE_INPUTS, '--one-way', *includes])
    say('inputs uploaded and verified')


def upload_some(archives):
    """Pack and upload only `archives` and add them to the manifest on Drive, leaving the other inputs as they are
    (2026-12-09: this computer lacks some of the other scenes, so --upload_bundle cannot repack everything). Sessions
    pushed with RERUNS_SKIP_INPUTS=1 then use the merged manifest."""
    items = bundle_items(set(archives))
    missing = set(archives) - set(items)
    if missing:
        raise SystemExit(f'unknown archives: {", ".join(sorted(missing))}')
    current = subprocess.run(['rclone', 'cat', f'{DRIVE_INPUTS}/manifest.json'], text=True, capture_output=True)
    if current.returncode != 0 or not current.stdout.strip():
        raise SystemExit(f'no manifest.json in {DRIVE_INPUTS}: run --upload_bundle once')
    manifest = json.loads(current.stdout)
    stage = lighting_gs() / '.cache' / 'reruns_bundle_some'
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for archive, (base, entries, keep) in items.items():
        target = stage / archive
        say(f'packing {archive}')
        opened = tarfile.open(target, 'w:gz', compresslevel=1) if archive.endswith('.gz') else tarfile.open(target, 'w')
        with opened as tar:
            for entry in entries:
                path = base / entry
                if path.is_file():
                    tar.add(path, arcname=Path(entry).as_posix())
                    continue
                for relative, absolute in walk(path, base, keep):
                    tar.add(absolute, arcname=Path(relative).as_posix(), recursive=False)
        manifest['files'][archive] = {'bytes': target.stat().st_size, 'sha256': sha256(target)}
        say(f'  {archive}: {target.stat().st_size / 2**20:.0f} MB')
    manifest['created'] = time.strftime('%Y-%m-%d %H:%M:%S %z')
    manifest['partial_update'] = sorted(items)
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    say(f'uploading {len(items)} archives to {DRIVE_INPUTS}')
    includes = [x for name in items for x in ('--include', name)]
    run(['rclone', 'copy', str(stage), DRIVE_INPUTS, *includes, '--transfers', '4', '--stats-one-line', '--stats', '30s'])
    run(['rclone', 'check', str(stage), DRIVE_INPUTS, '--one-way', *includes])
    run(['rclone', 'copyto', str(stage / 'manifest.json'), f'{DRIVE_INPUTS}/manifest.json'])  # last: the archives are there
    say('archives uploaded and verified; manifest.json updated')


def kaggle_env():
    """The kaggle CLI refuses a world-readable state folder (the NTFS disk shows mode 777): use a private /tmp one."""
    if os.name == 'nt':  # Windows (2026-12-09): no os.getuid; the user's own temp folder is private already
        return dict(os.environ)
    private = Path('/tmp') / f'kaggle-cli-{os.getuid()}'
    private.mkdir(mode=0o700, exist_ok=True)
    private.chmod(0o700)
    return dict(os.environ, TMPDIR=str(private))


def kaggle(*args, check=True):
    if shutil.which('kaggle') is None:
        raise SystemExit('The kaggle CLI is not installed: pip install --user kaggle')
    result = subprocess.run(['kaggle', *map(str, args)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=kaggle_env())
    output = result.stdout or ''
    if result.returncode != 0 and ('Authentication required' in output or 'kaggle auth login' in output):
        raise SystemExit('Not logged in to Kaggle: run `kaggle auth login` once, then this command again.')
    if check and result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(map(str, args))} failed:\n{output[-2000:]}')
    return output


def gdrive_section():
    path = Path(os.environ.get('RCLONE_CONFIG') or Path.home() / '.config' / 'rclone' / 'rclone.conf')
    lines, keep = [], False
    for line in path.read_text().splitlines():
        if line.strip().startswith('['):
            keep = line.strip() == '[gdrive]'
        if keep:
            lines.append(line)
    if not lines:
        raise SystemExit(f'{path} has no [gdrive] section')
    return '\n'.join(lines) + '\n'


def ensure_rclone_dataset(stage, refresh=False):
    folder = stage / 'rclone_dataset'
    folder.mkdir(parents=True, exist_ok=True)
    conf = folder / 'rclone.conf'
    conf.write_text(gdrive_section())
    conf.chmod(0o600)
    (folder / 'dataset-metadata.json').write_text(json.dumps({'title': RCLONE_DATASET.split('/')[1], 'id': RCLONE_DATASET,
                                                              'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    status = kaggle('datasets', 'status', RCLONE_DATASET, check=False).strip().lower()
    if 'ready' not in status and 'pending' not in status:
        say(f'creating the private dataset {RCLONE_DATASET} (your Drive token for the kernel)')
        kaggle('datasets', 'create', '-p', folder, '-q')
    elif refresh:
        say(f'updating {RCLONE_DATASET}')
        kaggle('datasets', 'version', '-p', folder, '-m', 'rclone config refreshed', '-q')
    for _ in range(60):  # polling a new dataset until Kaggle has processed it
        if 'ready' in kaggle('datasets', 'status', RCLONE_DATASET, check=False).lower():
            return
        time.sleep(10)
    raise SystemExit(f'{RCLONE_DATASET} is not ready yet; run --kaggle_push again in a few minutes')


def kernel_state():
    output = kaggle('kernels', 'status', KERNEL, check=False).lower()
    for state in ('running', 'queued', 'complete', 'error', 'cancel'):
        if state in output:
            return state, output.strip()
    return None, output.strip()


def kaggle_push(refresh_rclone=False):
    stage = lighting_gs() / '.cache' / 'reruns_push'
    state, _ = kernel_state()
    if state in ('running', 'queued'):
        raise SystemExit(f'A session is still {state} ({KERNEL}); wait for it to end (--kaggle_status), then push again.')
    manifest = subprocess.run(['rclone', 'cat', f'{DRIVE_INPUTS}/manifest.json'], text=True, capture_output=True)
    uploaded = json.loads(manifest.stdout).get('fingerprint') if manifest.returncode == 0 and manifest.stdout.strip() else None
    if os.environ.get('RERUNS_SKIP_INPUTS') == '1':
        # a computer other than the one that packed the inputs (its copies differ in mtime): keep Drive's inputs
        say(f'RERUNS_SKIP_INPUTS=1: using the inputs on Drive as they are (manifest of {json.loads(manifest.stdout).get("created") if uploaded else "?"})')
    elif uploaded != inputs_fingerprint():
        say('the code or the scenes changed since the last upload: uploading the inputs')
        upload_bundle()
    else:
        say('the inputs on Drive are up to date')
    ensure_rclone_dataset(stage, refresh_rclone)
    folder = stage / 'kernel'
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).resolve(), folder / 'reruns_kaggle_t4.py')
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': KERNEL, 'title': KERNEL.split('/')[1], 'code_file': 'reruns_kaggle_t4.py', 'language': 'python',
        'kernel_type': 'script', 'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false', 'enable_internet': 'true',
        'dataset_sources': [RCLONE_DATASET], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, indent=2))
    say(f'pushing {KERNEL} (GPU T4 x2, internet on)')
    print(kaggle('kernels', 'push', '-p', folder, '--accelerator', ACCELERATOR).strip())
    say(f'started: https://www.kaggle.com/code/{KERNEL}  (follow: --kaggle_logs, summary: --kaggle_status)')


def kaggle_status():
    state, text = kernel_state()
    say(f'kernel {KERNEL}: {text or "no run yet"}')
    quota = kaggle('quota', check=False).strip()
    if quota:
        say('Kaggle quota:\n' + quota)
    status = subprocess.run(['rclone', 'cat', f'{DRIVE}/status.json'], text=True, capture_output=True)
    if status.returncode == 0 and status.stdout.strip():
        data = json.loads(status.stdout)
        say(f'status of {data.get("updated")}:')
        for name, job in data.get('jobs', {}).items():
            print(f'    {name:24s} {job.get("state")}  {job.get("detail", "")}')
    else:
        say('no status on Drive yet')
    logs = kaggle('kernels', 'logs', KERNEL, check=False).strip().splitlines()
    if logs:
        say('last log lines:\n    ' + '\n    '.join(logs[-25:]))


def kaggle_logs():
    os.execvpe('kaggle', ['kaggle', 'kernels', 'logs', '-f', KERNEL], kaggle_env())


def kaggle_quota():
    """{'used', 'total', 'left' (hours), 'refresh' (aware datetime)} of the weekly GPU quota, or None."""
    for line in kaggle('quota', check=False).splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[0] == 'GPU':
            try:
                used, total = float(parts[1].rstrip('h')), float(parts[3].rstrip('h'))
                refresh = datetime.datetime.fromisoformat(parts[4])
            except ValueError:
                return None
            return {'used': used, 'total': total, 'left': total - used, 'refresh': refresh}
    return None


def drive_json(path):
    result = subprocess.run(['rclone', 'cat', path], text=True, capture_output=True)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return json.loads(result.stdout)
    except ValueError:
        return None


def all_jobs_finished():
    jobs = (drive_json(f'{DRIVE}/status.json') or {}).get('jobs', {})
    return bool(jobs) and set(jobs) >= set(JOBS) and all(jobs[n].get('state') == 'finished' for n in JOBS)


def idle_gpus():
    """END_WHEN_ONE_GPU_DONE: the GPUs (of T4 x2) without an unfinished job, by the status on Drive and JOB_GPU."""
    if not END_WHEN_ONE_GPU_DONE:
        return []
    jobs = (drive_json(f'{DRIVE}/status.json') or {}).get('jobs', {})
    busy = {JOB_GPU.get(n, 0) for n in JOBS if jobs.get(n, {}).get('state') != 'finished'}
    return [d for d in (0, 1) if d not in busy] if busy else []


def kaggle_auto():
    """Keeps sessions going until every job is finished, getting the most out of the weekly GPU quota.

    A session that starts while any quota is left may run its full 12 h, even past the quota. Every session is checked:
    when the quota left falls to AUTO_STOP_MINUTES, it is asked to end (it stops its jobs and copies the runs to Drive),
    and the next session starts at once with those few minutes left. A session that started with no more than that
    left is not stopped (stopping it would leave no quota to start another). When a session ends and quota is left, the
    next one is pushed; with none left, this waits for the weekly reset.
    """
    utc = datetime.timezone.utc
    say(f'--kaggle_auto: {KERNEL}; every session is stopped at {AUTO_STOP_MINUTES:.0f} min of quota left and the next one '
        f'started; checked every {AUTO_POLL_SECONDS // 60} min (Ctrl+C stops watching, not the session)')
    last_push, stop_sent, last_note, short_endings = None, None, None, 0

    def note(message):  # repeated states are printed once
        nonlocal last_note
        if message != last_note:
            say(message)
            last_note = message

    while True:
        try:
            state, _ = kernel_state()
            quota = kaggle_quota()
            now = datetime.datetime.now(utc)
            if quota is None:
                note('cannot read the Kaggle quota (kaggle quota); trying again')
            elif state in ('running', 'queued'):
                sessions = (drive_json(f'{DRIVE}/kaggle_sessions.json') or {}).get('sessions', [])
                started = sessions[-1]['started'] if sessions else None
                started_at = datetime.datetime.strptime(started, '%Y-%m-%d %H:%M:%S').replace(tzinfo=utc) if started else None
                if state == 'queued' or started_at is None or (last_push and started_at < last_push - datetime.timedelta(minutes=2)):
                    note(f'session {state}, setting up (quota left {quota["left"]:.2f} h)')
                else:
                    hours = (now - started_at).total_seconds() / 3600
                    left_at_start = quota['total'] - (quota['used'] - hours)
                    if left_at_start * 60 <= AUTO_STOP_MINUTES + 5:  # +5: the quota also counts the session's setup
                        note(f'session started {started} UTC with {AUTO_STOP_MINUTES:.0f} min of quota or less left: not '
                             f'stopped (no quota would be left to restart), it runs to its 12 h limit')
                    elif quota['left'] <= 0:  # the stop window was missed (this computer was off): too late to switch
                        note(f'session running since {started} UTC; the quota is used up, so no next session could start '
                             f'this week: it runs to its 12 h limit')
                    elif quota['left'] * 60 <= AUTO_STOP_MINUTES:
                        if stop_sent != started:
                            flag = lighting_gs() / '.cache' / 'reruns_stop.json'
                            flag.parent.mkdir(parents=True, exist_ok=True)
                            flag.write_text(json.dumps({'session_started': started, 'requested': now.isoformat()}))
                            if run(['rclone', 'copyto', str(flag), STOP_FLAG], check=False).returncode == 0:
                                stop_sent = started
                                say(f'quota left {quota["left"] * 60:.0f} min: asked the session (started {started} UTC) '
                                    f'to stop and copy its runs to Drive; the next session starts when it has ended')
                        else:
                            note('waiting for the session to stop and finish its Drive copy')
                    else:
                        note(f'session running since {started} UTC; quota left {quota["left"]:.2f} h, it is asked to stop '
                             f'at {AUTO_STOP_MINUTES:.0f} min left')
            else:  # no session: complete, error, cancelled, or none yet
                if all_jobs_finished():
                    say('all jobs are finished: nothing more to run. --kaggle_auto ends.')
                    return
                idle = idle_gpus()
                if idle:
                    last = ((drive_json(f'{DRIVE}/kaggle_sessions.json') or {}).get('sessions') or [{}])[-1]
                    say(f'GPU {", ".join(map(str, idle))} has no unfinished job (last session: {last.get("outcome", "?")}). '
                        'Not starting a session with an idle GPU: give both GPUs work (JOB_GPU / new jobs), then start '
                        '--kaggle_auto again. --kaggle_auto ends.')
                    return
                if last_push and now - last_push < datetime.timedelta(minutes=AUTO_MIN_PUSH_GAP_MINUTES):
                    note('waiting for the pushed session to appear')
                elif quota['left'] * 60 >= 2:
                    sessions = (drive_json(f'{DRIVE}/kaggle_sessions.json') or {}).get('sessions', [])
                    short = bool(sessions) and sessions[-1].get('hours', 99) < 0.3 and state == 'error'
                    short_endings = short_endings + 1 if short else 0
                    if short_endings >= 2:
                        say('two sessions in a row ended with an error within minutes: not pushing again. Look at '
                            '--kaggle_status / the log, fix it, then start --kaggle_auto again.')
                        return
                    run(['rclone', 'deletefile', STOP_FLAG], check=False, capture=True)
                    say(f'no session running ({state or "none"}); quota left {quota["left"]:.2f} h: starting the next session')
                    try:
                        kaggle_push()
                        last_push, last_note = datetime.datetime.now(utc), None
                    except SystemExit as error:
                        say(f'push failed: {error}; trying again at the next check')
                else:
                    note(f'no quota left this week (used {quota["used"]:.2f} of {quota["total"]:.0f} h): waiting for the reset '
                         f'at {quota["refresh"].astimezone():%Y-%m-%d %H:%M %Z}')
        except SystemExit as error:  # e.g. the Kaggle login expired: wait for `kaggle auth login`, do not end
            note(f'{error} (--kaggle_auto keeps checking every {AUTO_POLL_SECONDS // 60} min)')
        except Exception as error:  # a network hiccup must not end the watcher
            say(f'check failed ({type(error).__name__}: {error}); trying again')
        time.sleep(AUTO_POLL_SECONDS)


AUTO_LOG = Path(__file__).resolve().parents[2] / '.cache' / 'reruns_kaggle_auto.log'
AUTO_PID = AUTO_LOG.with_suffix('.pid')


def auto_running():
    try:
        os.kill(int(AUTO_PID.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def kaggle_auto_detach():
    if auto_running():
        say(f'--kaggle_auto is already running (pid {AUTO_PID.read_text().strip()})')
    else:
        AUTO_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(AUTO_LOG, 'a') as log:
            log.write(f'\n===== --kaggle_auto started {time.strftime("%Y-%m-%d %H:%M:%S")} =====\n')
            process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--kaggle_auto'], stdout=log,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        AUTO_PID.write_text(str(process.pid))
        say(f'--kaggle_auto runs in the background (pid {process.pid}); closing this terminal does not stop it')
    kaggle_auto_attach()


def kaggle_auto_attach():
    say(f'log {AUTO_LOG} (Ctrl+C stops showing it; the watcher keeps going)')
    try:
        subprocess.run(['tail', '-n', '40', '-F', str(AUTO_LOG)])
    except KeyboardInterrupt:
        pass


def kaggle_auto_stop():
    if auto_running():
        os.killpg(int(AUTO_PID.read_text()), signal.SIGTERM)
        say('--kaggle_auto stopped (a running Kaggle session is not affected)')
    else:
        say('--kaggle_auto is not running')


# ====================================================================== Kaggle: storage, Drive, inputs

def gpus():
    try:
        out = run(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version', '--format=csv,noheader,nounits'], capture=True).stdout
    except (OSError, RuntimeError):
        return []
    rows = []
    for line in out.strip().splitlines():
        index, name, memory, driver = [x.strip() for x in line.split(',')]
        rows.append((int(index), name, int(float(memory)), driver))
    return rows


def free_ram_gb():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 99.0


def make_home():
    """HOME: a link to the largest writable scratch disk, so that every session uses the same absolute paths."""
    if HOME.exists():
        return
    candidates = []
    for base in ('/kaggle/tmp', '/kaggle/temp', '/tmp', '/root'):
        try:
            Path(base).mkdir(parents=True, exist_ok=True)
            probe = Path(base) / '.bl_probe'
            probe.write_text('x')
            probe.unlink()
            candidates.append((shutil.disk_usage(base).free, base))
        except OSError:
            continue
    if not candidates:
        raise SystemExit('No writable scratch disk')
    free, base = max(candidates)
    store = Path(base) / 'bl_store'
    store.mkdir(parents=True, exist_ok=True)
    say(f'scratch disk {base}: {free / 2**30:.0f} GB free (the environments and runs need about 45 GB)')
    try:
        HOME.symlink_to(store, target_is_directory=True)
    except OSError as error:
        raise SystemExit(f'Cannot create {HOME} ({error}); the environments need this fixed path')


def rclone_setup():
    if shutil.which('rclone') is None:
        binary_dir = HOME / 'bin'
        binary_dir.mkdir(parents=True, exist_ok=True)
        binary = binary_dir / 'rclone'
        if not binary.exists():
            name = f'rclone-{RCLONE_VERSION}-linux-amd64.zip'
            errors = []
            for url in (f'https://downloads.rclone.org/{RCLONE_VERSION}/{name}',
                        f'https://github.com/rclone/rclone/releases/download/{RCLONE_VERSION}/{name}'):
                archive = HOME / 'rclone.zip'
                try:
                    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) reruns-kaggle'})
                    with urllib.request.urlopen(request, timeout=120) as response, open(archive, 'wb') as target:
                        shutil.copyfileobj(response, target)
                    with zipfile.ZipFile(archive) as z:
                        member = next(n for n in z.namelist() if n.endswith('/rclone'))
                        with z.open(member) as source, open(binary, 'wb') as target:
                            shutil.copyfileobj(source, target)
                    binary.chmod(0o755)
                    break
                except Exception as error:
                    errors.append(f'{url.split("/")[2]}: {error}')
                finally:
                    archive.unlink(missing_ok=True)
            else:
                raise SystemExit(f'Cannot download rclone ({"; ".join(errors)}); is Internet on for the kernel?')
        os.environ['PATH'] = f'{binary_dir}:{os.environ["PATH"]}'
    conf = None
    try:
        from kaggle_secrets import UserSecretsClient

        conf = UserSecretsClient().get_secret('RCLONE_CONF')
    except Exception:
        conf = None
    if not conf:
        found = sorted(Path('/kaggle/input').glob('**/rclone.conf')) if Path('/kaggle/input').is_dir() else []
        conf = found[0].read_text() if found else None
    if not conf or '[gdrive]' not in conf:
        raise SystemExit('No rclone config with a [gdrive] section: start the session with --kaggle_push from your computer.')
    path = Path('/root/.config/rclone/rclone.conf')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(conf if conf.endswith('\n') else conf + '\n')
    path.chmod(0o600)
    os.environ['RCLONE_CONFIG'] = str(path)
    if run(['rclone', 'lsd', 'gdrive:DACN_HK261/results'], check=False, capture=True).returncode != 0:
        raise SystemExit('rclone cannot reach Google Drive: on your computer run `rclone config reconnect gdrive:` and then '
                         '`python reruns_kaggle_t4.py --kaggle_push --refresh_rclone`.')
    say('Google Drive reachable')


def rclone(*args, check=False):
    result = subprocess.run(['rclone', *args, '--retries', '3', '--low-level-retries', '10'], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        lines = [l for l in result.stdout.splitlines() if 'token' not in l.lower()]
        say(f'rclone {args[0]} returned {result.returncode}: ' + ' | '.join(lines[-3:]))
        if check:
            raise RuntimeError(f'rclone {args[0]} failed')
    return result.returncode == 0


def ensure_optix_libs(driver):
    """
    GLINT's tracer loads libnvoptix.so.1 from the driver. Containers often leave it out; then it is taken from NVIDIA's
    installer of exactly this driver version (unpacked with -x: no root, nothing installed), as GLINT's
    setup_lab_gpu.sh does. Datacenter drivers are published under tesla/, desktop ones under XFree86/.
    """
    if 'libnvoptix.so' in run(['bash', '-c', 'ldconfig -p 2>/dev/null || true'], capture=True).stdout:
        say('OptiX: the driver libraries are in the image')
        return
    if (OPTIX_DIR / f'libnvoptix.so.{driver}').exists():
        return
    OPTIX_DIR.mkdir(parents=True, exist_ok=True)
    installer = OPTIX_DIR / f'NVIDIA-Linux-x86_64-{driver}.run'
    for url in (f'https://us.download.nvidia.com/tesla/{driver}/NVIDIA-Linux-x86_64-{driver}.run',
                f'https://us.download.nvidia.com/XFree86/Linux-x86_64/{driver}/NVIDIA-Linux-x86_64-{driver}.run'):
        if run(['curl', '-fsSL', '--retry', '3', '-o', str(installer), url], check=False, capture=True).returncode == 0:
            break
    else:
        say(f'WARNING: no NVIDIA installer found for driver {driver}; GLINT jobs will fail their environment check')
        return
    unpacked = OPTIX_DIR / 'ext'
    shutil.rmtree(unpacked, ignore_errors=True)
    run(['sh', str(installer), '-x', '--target', str(unpacked)], capture=True)
    for name in (f'libnvoptix.so.{driver}', f'libnvidia-rtcore.so.{driver}', 'nvoptix.bin'):
        if (unpacked / name).exists():
            shutil.copy(unpacked / name, OPTIX_DIR / name)
    for name in ('libnvoptix', 'libnvidia-rtcore'):
        link = OPTIX_DIR / f'{name}.so.1'
        link.unlink(missing_ok=True)
        link.symlink_to(f'{name}.so.{driver}')
    shutil.rmtree(unpacked, ignore_errors=True)
    installer.unlink(missing_ok=True)
    say(f'OptiX: libraries of driver {driver} unpacked into {OPTIX_DIR}')


def extract(archive, target):
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(target, filter='fully_trusted')  # our own archives: keep modes (scripts) and mtimes
        except TypeError:
            tar.extractall(target)


def fetch_inputs():
    """Code (extracted every session, over the restored environments) and the scenes (when they changed)."""
    inputs = HOME / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    if not rclone('copy', DRIVE_INPUTS, str(inputs), '--transfers', '4'):
        raise SystemExit(f'Cannot download {DRIVE_INPUTS}; run `python reruns_kaggle_t4.py --upload_bundle` on your computer.')
    manifest = json.loads((inputs / 'manifest.json').read_text())
    for name, info in manifest['files'].items():
        if (inputs / name).stat().st_size != info['bytes']:
            raise SystemExit(f'{name} is incomplete after the download; start the session again.')
    say(f'inputs of {manifest["created"]}')
    marker = HOME / 'extracted.json'
    done = json.loads(marker.read_text()) if marker.exists() else {}
    for name, info in manifest['files'].items():
        if name.startswith('data_') and done.get(name) != info['sha256']:
            say(f'extracting {name}')
            extract(inputs / name, DATASETS)
            done[name] = info['sha256']
            marker.write_text(json.dumps(done, indent=2))
    extract_code()


def extract_code(names=tuple(REPOS)):
    for name in names:
        extract(HOME / 'inputs' / f'code_{name}.tar.gz', WORKSPACE)


# ====================================================================== Kaggle: environments

def env_key(name):
    spec = ENVS[name]
    if name == 'base':
        return 'miniforge'
    h = hashlib.sha256(b'kaggle-t4-v1\n')
    for relative in spec['key_files']:
        path = WORKSPACE / relative
        h.update(relative.encode() + b'\n' + (path.read_bytes() if path.exists() else b''))
    return h.hexdigest()[:12]


def env_archive(name):
    return f'{name}-{env_key(name)}.tar'


def drive_has(path):
    folder, _, leaf = path.rpartition('/')
    result = subprocess.run(['rclone', 'lsf', folder, '--files-only'], text=True, capture_output=True)
    return result.returncode == 0 and leaf in result.stdout.split()


def stream_upload(name):
    """tar of the environment straight to Drive (no local copy)."""
    spec = ENVS[name]
    command = ['tar', '-C', str(HOME), '-cf', '-', *[f'--exclude={e}' for e in spec['exclude']], *spec['paths']]
    target = f'{DRIVE_ENVS}/{env_archive(name)}'
    say(f'uploading environment {name} to {target}')
    tar = subprocess.Popen(command, stdout=subprocess.PIPE)
    upload = subprocess.run(['rclone', 'rcat', target, '--retries', '3', '--drive-chunk-size', '128M'], stdin=tar.stdout,
                            text=True, capture_output=True)
    tar.stdout.close()
    if tar.wait() != 0 or upload.returncode != 0:
        say(f'upload of environment {name} failed (it is rebuilt next session): {upload.stdout[-300:]} {upload.stderr[-300:]}')
        subprocess.run(['rclone', 'deletefile', target], capture_output=True)
        return False
    return True


def stream_restore(name):
    target = f'{DRIVE_ENVS}/{env_archive(name)}'
    say(f'restoring environment {name} from {target}')
    cat = subprocess.Popen(['rclone', 'cat', target], stdout=subprocess.PIPE)
    tar = subprocess.run(['tar', '-C', str(HOME), '-xf', '-'], stdin=cat.stdout, capture_output=True, text=True)
    cat.stdout.close()
    return cat.wait() == 0 and tar.returncode == 0


def bash(script, log, gpu=None):
    env = dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
    for variable in ('PYTHONPATH', 'PYTHONHOME', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV'):
        env.pop(variable, None)  # Kaggle's own Python must not leak into the conda environments
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    handle = open(log, 'a')
    return subprocess.Popen(['bash', '-c', script], env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True), handle


class Builder(threading.Thread):
    """The environments, one at a time in job priority order: restored from Drive, else built and uploaded."""

    def __init__(self, names, gpu=None):
        super().__init__(daemon=True)
        self.names, self.ready, self.failed, self.current = names, set(), set(), None
        # The checks and builds run CUDA code (GLINT's OptiX test): on the GPU the first job does not take, else they
        # ran out of memory next to SpectroMotion training on GPU 0 (2026-12-05).
        self.gpu = gpu

    def check(self, name, log):
        process, handle = bash(CHECK[name], log, gpu=self.gpu)
        code = process.wait()
        handle.close()
        return code == 0

    def prepare(self, name):
        log = LOGS / f'env_{name}_{time.strftime("%Y%m%d_%H%M%S")}.log'
        if name != 'base' and self.check(name, log):
            say(f'environment {name}: already usable')
            return True
        if drive_has(f'{DRIVE_ENVS}/{env_archive(name)}'):
            if not (CONDA / 'bin' / 'conda').exists() and drive_has(f'{DRIVE_ENVS}/{env_archive("base")}'):
                stream_restore('base')
            if stream_restore(name):
                extract_code([name])  # the archive holds the code of its build; the current code goes back on top
                if self.check(name, log):
                    say(f'environment {name}: restored and checked')
                    return True
            say(f'environment {name}: the restored copy fails its check (see {log.name}); rebuilding')
        say(f'environment {name}: building (about 30-60 minutes; log {log.name})')
        process, handle = bash(INSTALL[name], log, gpu=self.gpu)
        code = process.wait()
        handle.close()
        if code != 0 or not self.check(name, log):
            tail = log.read_text(errors='replace').splitlines()[-15:]
            say(f'environment {name}: BUILD FAILED (exit {code}):\n    ' + '\n    '.join(tail))
            return False
        if not drive_has(f'{DRIVE_ENVS}/{env_archive("base")}'):
            stream_upload('base')
        stream_upload(name)
        say(f'environment {name}: built and cached on Drive')
        return True

    def run(self):
        for name in self.names:
            self.current = name
            try:
                (self.ready if self.prepare(name) else self.failed).add(name)
            except Exception as error:
                say(f'environment {name}: {error}')
                self.failed.add(name)
        self.current = None


# ====================================================================== Kaggle: jobs, sync, status

def done_marker(name):
    return RUNS / JOBS[name]['run'] / '.kaggle_done'


def finished(name):
    return done_marker(name).exists()


def results_ok(name):
    try:
        results = json.loads((JOBS[name]['model'] / 'results.json').read_text())
        return bool(results)
    except (OSError, ValueError):
        return False


def prune_local():
    for folder, pattern, keep in PRUNE:
        files = sorted(folder.glob(pattern))
        for old in files[:-keep]:
            old.unlink(missing_ok=True)


def prune_drive():
    for folder, pattern, keep in PRUNE:
        remote = f'{DRIVE_RUNS}/{folder.relative_to(RUNS).as_posix()}'
        listing = subprocess.run(['rclone', 'lsf', remote, '--files-only', '--include', pattern], text=True, capture_output=True)
        if listing.returncode != 0:
            continue
        for old in sorted(listing.stdout.split())[:-keep]:
            subprocess.run(['rclone', 'deletefile', f'{remote}/{old}'], capture_output=True)


def drive_list(path, pattern):
    """Names on Drive matching pattern; [] when the folder does not exist yet, None when Drive cannot be listed."""
    result = subprocess.run(['rclone', 'lsf', path, '--include', pattern, '--files-only'], text=True, capture_output=True)
    if result.returncode == 3:  # rclone: directory not found
        return []
    return sorted(result.stdout.split()) if result.returncode == 0 else None


def push_steps():
    """Upload the newest numbered checkpoint of every checkpoints folder under its own name; keep KEEP_STEPS of them
    on Drive and locally (the runs resume from latest.pt(h), so the older numbered files are not needed)."""
    ok = True
    for folder in sorted(f for run in OWN_RUNS for f in (RUNS / run).glob('**/checkpoints')):
        for pattern in STEP_PATTERNS:
            steps = sorted(folder.glob(pattern))
            if not steps:
                continue
            remote = f'{DRIVE_RUNS}/{folder.relative_to(RUNS).as_posix()}'
            on_drive = drive_list(remote, pattern)
            if on_drive is None:
                say(f'[sync] could not list {remote}; retried at the next sync')
                ok = False
                continue
            newest = steps[-1].name
            if newest not in on_drive:
                if not rclone('copyto', str(steps[-1]), f'{remote}/{newest}', '--drive-chunk-size', '64M'):
                    ok = False
                    continue
                say(f'[sync] checkpoint {folder.relative_to(RUNS).as_posix()}/{newest} -> Drive')
                on_drive = sorted(on_drive + [newest])
                # latest.pt(h) is no longer uploaded: remove an older copy so Drive holds no stale checkpoint (the
                # pull rebuilds it from the newest step file).
                latest_name = STEP_PATTERNS[pattern]
                if subprocess.run(['rclone', 'deletefile', f'{remote}/{latest_name}'], capture_output=True).returncode == 0:
                    say(f'[sync] removed the old {latest_name} from Drive (step files replace it)')
            for old in on_drive[:-KEEP_STEPS]:
                rclone('deletefile', f'{remote}/{old}')
            for old in steps[:-KEEP_STEPS]:
                old.unlink(missing_ok=True)
    return ok


def pull_steps():
    """Resume from the newest numbered checkpoint on Drive when it is newer than the pulled latest.pt(h) (or there is
    none). A run that finished keeps what it has."""
    for (pattern, latest_name), run in ((item, run) for item in STEP_PATTERNS.items() for run in OWN_RUNS):
        listing = subprocess.run(['rclone', 'lsjson', '-R', f'{DRIVE_RUNS}/{run}', '--include', pattern,
                                  '--files-only'], text=True, capture_output=True)
        if listing.returncode == 3:  # nothing of this run on Drive yet
            continue
        if listing.returncode != 0:
            say(f'could not list the {pattern} checkpoints of {run} on Drive; resuming from latest files')
            continue
        newest = {}
        for entry in json.loads(listing.stdout or '[]'):
            if PurePosixPath(entry['Path']).parent.name != 'checkpoints':
                continue
            entry['Path'] = f'{run}/{entry["Path"]}'
            folder = str(PurePosixPath(entry['Path']).parent)
            if entry['Name'] > newest.get(folder, {}).get('Name', ''):
                newest[folder] = entry
        for folder, entry in newest.items():
            latest = RUNS / folder / latest_name
            drive_time = datetime.datetime.fromisoformat(entry['ModTime'].replace('Z', '+00:00')).timestamp()
            if latest.exists() and latest.stat().st_mtime >= drive_time - 1:
                continue
            if rclone('copyto', f'{DRIVE_RUNS}/{entry["Path"]}', str(latest) + '.partial'):
                os.replace(str(latest) + '.partial', latest)
                say(f'resume checkpoint: {entry["Path"]} -> {folder}/{latest_name}')


def verify_steps():
    """The newest numbered checkpoint of every checkpoints folder is on Drive with the same size."""
    ok = True
    for folder in sorted(f for run in OWN_RUNS for f in (RUNS / run).glob('**/checkpoints')):
        for pattern in STEP_PATTERNS:
            steps = sorted(folder.glob(pattern))
            if not steps:
                continue
            remote = f'{DRIVE_RUNS}/{folder.relative_to(RUNS).as_posix()}/{steps[-1].name}'
            listing = subprocess.run(['rclone', 'lsjson', remote], text=True, capture_output=True)
            entries = json.loads(listing.stdout or '[]') if listing.returncode == 0 else []
            if not entries or entries[0]['Size'] != steps[-1].stat().st_size:
                say(f'WARNING: {remote} is missing or incomplete on Drive')
                ok = False
    return ok


class Pusher(threading.Thread):
    """Every PUSH_MINUTES: runs, logs and status to Drive (rclone copy never deletes; old checkpoints are pruned)."""

    def __init__(self, write_status):
        super().__init__(daemon=True)
        self.write_status, self.stop_event, self.lock = write_status, threading.Event(), threading.Lock()

    def push(self):
        with self.lock:
            prune_local()
            self.write_status()
            ok = True
            for run in OWN_RUNS:
                if (RUNS / run).is_dir():
                    ok = rclone('copy', str(RUNS / run), f'{DRIVE_RUNS}/{run}', *PUSH_FILTERS, '--transfers', '4',
                                '--checkers', '8', '--drive-chunk-size', '64M') and ok
            ok = push_steps() and ok
            rclone('copy', str(LOGS), DRIVE_LOGS, '--transfers', '4')
            rclone('copyto', str(HOME / 'status.json'), f'{DRIVE}/status.json')
            rclone('copyto', str(HOME / 'kaggle_sessions.json'), f'{DRIVE}/kaggle_sessions.json')
            prune_drive()
            return ok

    def run(self):
        while not self.stop_event.wait(PUSH_MINUTES * 60):
            self.push()


def stop_requested(session_started):
    """True when --kaggle_auto asked this session (by its start stamp) to end for the next one."""
    result = subprocess.run(['rclone', 'cat', STOP_FLAG], text=True, capture_output=True)
    if result.returncode != 0 or not result.stdout.strip():
        return False
    try:
        return json.loads(result.stdout).get('session_started') == session_started
    except ValueError:
        return False


class Scheduler:
    def __init__(self, devices, builder, session_started=None):
        self.devices, self.builder, self.session_started = devices, builder, session_started
        self.running, self.attempts, self.failed, self.notes = {}, {}, set(), {}

    def launch(self, device, name):
        job = JOBS[name]
        stamp = time.strftime('%Y%m%d_%H%M%S')
        log = LOGS / f'{name}_{stamp}.log'
        (RUNS / job['run']).mkdir(parents=True, exist_ok=True)
        if job['env'] == 'spectromotion':  # SpectroMotion's fixed output folder -> this run
            link = WORKSPACE / 'SpectroMotion' / 'output'
            if link.is_symlink() or link.is_file():
                link.unlink()
            elif link.exists():
                shutil.rmtree(link)
            link.symlink_to(RUNS / job['run'], target_is_directory=True)
        process, handle = bash(job['script'], log, gpu=device)
        self.running[device] = (name, process, handle, log, time.time())
        self.attempts[name] = self.attempts.get(name, 0) + 1
        say(f'GPU {device}: started {name} (attempt {self.attempts[name]}), log {log.name}')

    def reap(self):
        for device, (name, process, handle, log, started) in list(self.running.items()):
            if process.poll() is None:
                continue
            handle.close()
            del self.running[device]
            minutes = (time.time() - started) / 60
            if process.returncode == 0 and results_ok(name):
                done_marker(name).write_text(json.dumps({'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'log': log.name}))
                say(f'GPU {device}: FINISHED {name} after {minutes:.0f} min in this session')
            else:
                tail = log.read_text(errors='replace').replace('\r', '\n').splitlines()[-12:]
                self.notes[name] = f'stopped (exit {process.returncode}) after {minutes:.0f} min; see logs/{log.name}'
                say(f'GPU {device}: {name} stopped unfinished (exit {process.returncode}) after {minutes:.0f} min:\n    '
                    + '\n    '.join(tail))
                if self.attempts.get(name, 0) >= MAX_ATTEMPTS:
                    self.failed.add(name)
                    say(f'{name}: not launched again in this session')

    def candidate(self, device):
        active = {name for name, *_ in self.running.values()}
        pinned = len(self.devices) > 1
        for name, job in JOBS.items():
            if name in active or name in self.failed or finished(name):
                continue
            if pinned and JOB_GPU.get(name, device) != device:
                continue
            if job['env'] in self.builder.ready:
                return name
        return None

    def blocked(self):
        """True when nothing runs and nothing can start any more in this session."""
        if self.running:
            return False
        waiting = [n for n in JOBS if not finished(n) and n not in self.failed]
        return all(JOBS[n]['env'] in self.builder.failed for n in waiting) or not waiting

    def last_line(self, log):
        try:
            text = log.read_text(errors='replace').replace('\r', '\n').splitlines()
            return next((l for l in reversed(text) if l.strip()), '')[-170:]
        except OSError:
            return ''

    def status(self):
        jobs = {}
        active = {name: (device, log, started) for device, (name, _, _, log, started) in self.running.items()}
        for name, job in JOBS.items():
            if finished(name):
                state, detail = 'finished', json.loads(done_marker(name).read_text()).get('finished', '')
            elif name in active:
                device, log, started = active[name]
                state, detail = f'running on GPU {device}', self.last_line(log)
            elif name in self.failed:
                state, detail = 'failed twice this session', self.notes.get(name, '')
            elif job['env'] in self.builder.failed:
                state, detail = f'environment {job["env"]} failed to build', ''
            elif job['env'] not in self.builder.ready:
                state, detail = f'waiting for environment {job["env"]}', ''
            else:
                state, detail = 'waiting for a GPU', self.notes.get(name, '')
            jobs[name] = {'state': state, 'detail': detail, 'run': f'runs/{job["run"]}'}
        return jobs

    def heartbeat(self):
        lines = [f'{name:24s} {job["state"]}: {job["detail"]}' for name, job in self.status().items()]
        building = f'; building {self.builder.current}' if self.builder.current else ''
        say(f'progress ({free_ram_gb():.0f} GB RAM free{building}):\n    ' + '\n    '.join(lines))

    def pinned_jobs(self, device):
        return [n for n in JOBS if JOB_GPU.get(n, device) == device]

    def gpu_done(self, gpus_with_work):
        """The first GPU (of those that had unfinished jobs when the session started) with nothing left to run."""
        for device in gpus_with_work:
            if device not in self.running and all(finished(n) or n in self.failed or JOBS[n]['env'] in self.builder.failed
                                                  for n in self.pinned_jobs(device)):
                return device
        return None

    def loop(self):
        last_beat, last_stop_check = 0.0, 0.0
        # END_WHEN_ONE_GPU_DONE applies to the GPUs that start the session with work: a GPU that has none from the start
        # does not end the session at once
        gpus_with_work = [d for d in self.devices if any(not finished(n) for n in self.pinned_jobs(d))] \
            if END_WHEN_ONE_GPU_DONE and len(self.devices) > 1 else []
        while True:
            if self.session_started and time.time() - last_stop_check > STOP_CHECK_SECONDS:
                last_stop_check = time.time()
                if stop_requested(self.session_started):
                    say('stop requested by --kaggle_auto (weekly quota almost used): the jobs stop, the runs go to Drive, '
                        'and the next session (up to 12 h) starts')
                    return 'stopped for the next session (quota)'
            self.reap()
            for device in self.devices:
                if device in self.running:
                    continue
                if self.running and free_ram_gb() < MIN_FREE_RAM_GB:
                    break
                name = self.candidate(device)
                if name is None:
                    continue  # nothing for this GPU (jobs are pinned to their GPU): the other GPU may have one
                self.launch(device, name)
            if all(finished(n) for n in JOBS):
                return 'all jobs finished'
            done_gpu = self.gpu_done(gpus_with_work)
            if done_gpu is not None:
                return (f'{GPU_DONE_PREFIX} (GPU {done_gpu}): the session ends (the other GPU\'s job goes to Drive and '
                        f'resumes later)')
            if SESSION_ENDS_WITH and all(finished(n) for n in SESSION_ENDS_WITH):
                return f'{", ".join(SESSION_ENDS_WITH)} finished: the session ends (the other jobs go to Drive and resume later)'
            if self.blocked() and self.builder.current is None and not self.builder.is_alive():
                return 'nothing left that can run in this session'
            if time.time() - last_beat > HEARTBEAT_MINUTES * 60:
                self.heartbeat()
                last_beat = time.time()
            time.sleep(POLL_SECONDS)

    def stop_all(self):
        for device, (name, process, handle, log, started) in list(self.running.items()):
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        for device, (name, process, handle, log, started) in list(self.running.items()):
            try:
                process.wait(timeout=120)  # a grace period for the job's own shutdown; then forced
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            handle.close()
        self.running.clear()


def kaggle_main():
    say('Baseline reruns on Kaggle: ' + ', '.join(JOBS))
    devices = gpus()
    if not devices:
        raise SystemExit('No GPU: the kernel needs the GPU T4 x2 accelerator (--kaggle_push sets it)')
    for index, name, memory, driver in devices:
        say(f'GPU {index}: {name}, {memory} MiB, driver {driver}')
    if not all('T4' in name for _, name, _, _ in devices):
        raise SystemExit('The environments are built for T4 (sm_75): choose GPU T4 x2')
    make_home()
    for folder in (WORKSPACE, DATASETS, RUNS, LOGS, PREPARED):
        folder.mkdir(parents=True, exist_ok=True)
    rclone_setup()
    fetch_inputs()
    if any(JOBS[n]['env'] == 'glint' and not finished(n) for n in JOBS):
        ensure_optix_libs(devices[0][3])
    say('pulling the runs from Drive (resume)')
    for run in OWN_RUNS:
        if drive_list(f'{DRIVE_RUNS}/{run}', '*') is not None:
            rclone('copy', f'{DRIVE_RUNS}/{run}', str(RUNS / run), *RCLONE_FILTERS, '--transfers', '8', '--checkers', '16')
    pull_steps()
    sessions_path = HOME / 'kaggle_sessions.json'
    rclone('copyto', f'{DRIVE}/kaggle_sessions.json', str(sessions_path))
    sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else {'sessions': []}
    sessions['sessions'].append({'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'gpus': [d[1] for d in devices]})
    start = time.time()
    done_before = [n for n in JOBS if finished(n)]
    say(f'{len(done_before)}/{len(JOBS)} jobs already finished: {", ".join(done_before) or "none"}')

    needed = []
    for name in JOBS:
        if not finished(name) and JOBS[name]['env'] not in needed:
            needed.append(JOBS[name]['env'])
    builder = Builder(needed, gpu=devices[-1][0] if len(devices) > 1 else None)
    scheduler = Scheduler([d[0] for d in devices][:2], builder, sessions['sessions'][-1]['started'])

    def write_status():
        sessions['sessions'][-1]['hours'] = round((time.time() - start) / 3600, 2)
        sessions['sessions'][-1]['finished_jobs'] = [n for n in JOBS if finished(n)]
        (HOME / 'kaggle_sessions.json').write_text(json.dumps(sessions, indent=2))
        (HOME / 'status.json').write_text(json.dumps({'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'jobs': scheduler.status()},
                                                     indent=2))

    pusher = Pusher(write_status)
    pusher.push()
    pusher.start()
    builder.start()
    outcome = 'error'
    try:
        outcome = scheduler.loop() if needed else 'all jobs finished'
        sessions['sessions'][-1]['outcome'] = outcome  # read by --kaggle_auto (END_WHEN_ONE_GPU_DONE)
    finally:
        scheduler.stop_all()
        pusher.stop_event.set()
        say('final push to Drive')
        pusher.push()
        verified = all([rclone('check', str(RUNS / run), f'{DRIVE_RUNS}/{run}', '--one-way', '--size-only', *PUSH_FILTERS)
                        for run in OWN_RUNS if (RUNS / run).is_dir()])
        verified = verify_steps() and verified
        say('Drive copy verified' if verified else 'WARNING: the Drive copy differs (see above); the next session pushes again')
        working = Path('/kaggle/working')
        if working.is_dir():
            for name in ('status.json', 'kaggle_sessions.json'):
                if (HOME / name).exists():
                    shutil.copy(HOME / name, working / name)
    scheduler.heartbeat()
    say(f'session ended: {outcome}.' + ('' if all(finished(n) for n in JOBS) else
                                        ' Start the next session with `python reruns_kaggle_t4.py --kaggle_push`.'))


def main():
    if '--upload_some' in sys.argv:  # --upload_some ARCHIVE [ARCHIVE ...]
        upload_some(sys.argv[sys.argv.index('--upload_some') + 1:])
    elif '--upload_bundle' in sys.argv:
        upload_bundle()
    elif '--kaggle_push' in sys.argv:
        kaggle_push(refresh_rclone='--refresh_rclone' in sys.argv)
    elif '--kaggle_status' in sys.argv:
        kaggle_status()
    elif '--kaggle_logs' in sys.argv:
        kaggle_logs()
    elif '--kaggle_auto_detach' in sys.argv:
        kaggle_auto_detach()
    elif '--kaggle_auto_attach' in sys.argv:
        kaggle_auto_attach()
    elif '--kaggle_auto_stop' in sys.argv:
        kaggle_auto_stop()
    elif '--kaggle_auto' in sys.argv:
        kaggle_auto()
    elif Path('/kaggle').is_dir():
        kaggle_main()
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
