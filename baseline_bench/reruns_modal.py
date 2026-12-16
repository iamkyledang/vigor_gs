r"""
Modal.com app for the two VSGD baseline reruns that need more than a T4's 16 GB, one after the other on one L40S:

    1. RT-Splatting  VSGD/0758  -r 1 (1927x1080; was -r 2). viet's RT-Splatting code (the code of the RT-Splatting
       rows of WayveScene101 and 3D-FRONT-T) with its train.py command unchanged (61000 iterations,
       --init_until_iter 700 --norm_loss_from_iter 700, --ignore_clean_images), through train_resumable.py (identical
       training plus a complete checkpoint), then render.py --skip_train --skip_mesh and metrics.py.
    2. GLINT         VSGD/0758  ratio 1.0, spatial_scale 6.810 (was GLINT's default 1.0; 6.810 is the 3DGS camera
       extent of the scene), run_VSGD.py. GLINT builds its own environment (setup_lab_gpu.sh, about 1 h) on the first
       run and keeps it in the Volume baseline-reruns for later runs.
GLINT starts only after RT-Splatting has finished.

Checkpoints every 1000 iterations (RT: checkpoints/latest.pth, GLINT: checkpoints/latest.pt). Every 10 minutes and at
the end the run folder is copied to Google Drive; a new run pulls it back and continues from the last checkpoint, and
finished jobs are skipped. A single call may run at most 24 h (Modal's limit): if both jobs together take longer, run
the same command again and it continues where it stopped.

One-time setup per Modal workspace (currently anhquandangmau; the runs themselves live on Drive, so a new workspace
continues them). The Volume baseline-reruns is created automatically; GLINT's environment is rebuilt once (~6 min).
    modal token new --profile anhquandangmau             # log in to the workspace (browser)
    modal profile activate anhquandangmau
    modal secret create --force vigor-gs-rclone RCLONE_CONF="$(awk '/^\[/{f=($0=="[gdrive]")} f' ~/.config/rclone/rclone.conf)"

Usage (from this folder):
    modal run --detach reruns_modal.py                    # RT-Splatting, then GLINT
    modal run --detach reruns_modal.py --jobs glint       # one job only (rt or glint)
    modal run --detach reruns_modal.py --jobs glint3dft   # GLINT 3D-FRONT-T scene_1 -r 1, moved from Kaggle at step 44000
    modal run --detach reruns_modal.py --jobs spectromotion   # SpectroMotion WayveScene101 scene_001 -r 2, moved from
                                                          # Kaggle at step 27000 (own image: torch 2.1.2+cu121, sm_89)
    modal app logs baseline-reruns                        # follow the logs
Results on Drive, DACN_HK261/results/baselines_summary/reruns/:
    runs/RT-Splatting/VSGD_0758_r1/                 model, checkpoints, test/ours_61000, results.json
    runs/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758/    checkpoints, eval/, results.json
    runs/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1/   (shared with the Kaggle job; it is no longer run there)
    runs/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001/   (likewise; checkpoints/checkpoint_*.pth,
                                                    the newest 2 kept, test/ours_40000, results.json)
    logs/modal_<job>_<time>.log, status_modal_<job>.json
"""

import datetime
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import threading
import time

import modal

LIGHTING = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path('/')
DRIVE = 'gdrive:DACN_HK261/results/baselines_summary/reruns'
WORK = pathlib.Path('/work')
WORKSPACE = WORK / 'Lighting_GS'
VIET = WORKSPACE / 'vigor_gs_viet_huynh'
GLINT = WORKSPACE / 'GLINT'
SCENE = WORKSPACE / 'vigor_gs_data' / 'VSGD' / '0758'
SM_REPO = WORKSPACE / 'SpectroMotion'
RUNS, LOGS = WORK / 'runs', WORK / 'logs'
PUSH_MINUTES = 10  # Drive sync interval
JOBS = {
    'rt': {'run': 'RT-Splatting/VSGD_0758_r1', 'result': 'results.json'},
    'glint': {'run': 'GLINT/VSGD_0758_r1_scale6.81', 'result': 'vsgd/0758/results.json'},
    # Moved from Kaggle (reruns_kaggle_t4.py job glint_3dfront_r1) at step 44000: same run folder, data and arguments.
    'glint3dft': {'run': 'GLINT/3D-FRONT-T_scene_1_r1', 'result': '3d-front-t/scene_1/results.json'},
    # Moved from Kaggle (job spectromotion_wayve_r2) at step 27000: same run folder, data (Kaggle's data tar) and command.
    'spectromotion': {'run': 'SpectroMotion/WayveScene101_scene_001_r2', 'result': 'wayvescene101/scene_001/results.json'},
}
KEEP_SM_CHECKPOINTS = 2  # SpectroMotion's checkpoints/checkpoint_NNNNNNNN.pth (1.5 GB each; new names, never overwritten)
# The 3D-FRONT-T scene exactly as in Kaggle's data_3dfront_scene_1.tar (colmap/ and glint/ without clean_image, frames.csv,
# preprocess_3D_FRONT_T.json; checked file by file on 2026-12-03), so GLINT accepts the Kaggle checkpoint.
FRONT = WORKSPACE / 'datasets' / '3D-FRONT-T' / 'scene_1'
RCLONE_FILTERS = ['--exclude', '*.tmp', '--exclude', '*.partial', '--exclude', '_prepared/**',
                  '--exclude', 'checkpoints/step_*.pt', '--exclude', '*.lock']
# GLINT's checkpoints go to Drive as new step_NNNNNN.pt files (the newest KEEP_STEPS kept), not by overwriting latest.pt:
# Drive served an old revision of the overwritten latest.pt for hours (web page and API alike) although every upload
# had landed. The pull turns the newest step file back into latest.pt for GLINT's resume.
PUSH_FILTERS = RCLONE_FILTERS + ['--exclude', 'checkpoints/latest.pt']
KEEP_STEPS = 2
IGNORE = ['**/.git/**', '**/__pycache__/**', '**/build/**', '**/*.egg-info/**', '**/*.so', '**/output/**', '**/.conda/**',
          '**/.cache/**', '**/results*/**', '**/exp_run/**',
          # build scratch and caches (GLINT/package_colab_t4.sh leaves them out too; .build_tmp holds unreadable files)
          '**/.build_tmp/**', '**/.pip_cache/**', '**/.pip_tmp/**', '**/.pytest_cache/**', 'GLINT/**']

app = modal.App('baseline-reruns')
volume = modal.Volume.from_name('baseline-reruns', create_if_missing=True)  # GLINT's built environment

# viet's RT-Splatting stack (rtsplat environment: torch 2.0.1+cu118, same package versions), compiled for the L40S.
# Python 3.11 because Modal's image builder no longer offers 3.10; torch 2.0.1+cu118 has 3.11 wheels.
image = (
    modal.Image.from_registry('nvidia/cuda:11.8.0-devel-ubuntu22.04', add_python='3.11')
    .env({'DEBIAN_FRONTEND': 'noninteractive', 'TZ': 'Etc/UTC'})
    .apt_install('git', 'curl', 'wget', 'unzip', 'ca-certificates', 'build-essential', 'ninja-build', 'libgl1', 'libglib2.0-0',
                 'libgomp1', 'bzip2', 'xz-utils', 'procps', 'file')
    .run_commands('curl -fsSL https://downloads.rclone.org/v1.68.2/rclone-v1.68.2-linux-amd64.zip -o /tmp/r.zip'
                  " && unzip -q -j /tmp/r.zip '*/rclone' -d /usr/local/bin && rm /tmp/r.zip")
    .pip_install('torch==2.0.1+cu118', 'torchvision==0.15.2+cu118', 'numpy==1.26.4', 'setuptools==81.0.0', 'wheel==0.48.0',
                 'ninja==1.13.2', 'plyfile==1.1.3', 'tqdm==4.70.1', 'opencv-python-headless==4.11.0.86', 'imageio==2.38.0',
                 'imageio-ffmpeg==0.8.1', 'kornia==0.8.2', 'matplotlib==3.10.9', 'scikit-image==0.25.2', 'scikit-learn==1.7.2',
                 'scipy==1.15.3', 'torchmetrics==1.9.0', 'mediapy==1.2.7', 'open3d==0.20.0', 'pillow==12.3.0',
                 extra_index_url='https://download.pytorch.org/whl/cu118')
    # gcc 11 of the image: Modal's Python was built with clang, which the extension build would otherwise look for.
    .env({'CUDA_HOME': '/usr/local/cuda', 'TORCH_CUDA_ARCH_LIST': '8.9', 'CC': 'gcc', 'CXX': 'g++', 'LDSHARED': 'gcc -pthread -shared'})
    .add_local_dir(str(LIGHTING / 'vigor_gs_viet_huynh'), remote_path=str(VIET), copy=True, ignore=IGNORE)
    .run_commands(
        # The include fixes of viet's Colab notebook (newer compilers), on this copy.
        f"sed -i '1i #include <cfloat>' {VIET}/submodules/simple-knn/simple_knn.cu",
        f"sed -i '1i #include <cstdint>' {VIET}/submodules/diff-surfel-anych/cuda_rasterizer/rasterizer_impl.h",
        f'pip install --no-build-isolation --no-deps {VIET}/submodules/simple-knn',
        f'pip install --no-build-isolation --no-deps {VIET}/submodules/diff-surfel-anych',
        f'pip install --no-build-isolation --no-deps {VIET}/submodules/diff-gaussian-rasterization',
        'pip install --no-build-isolation --no-deps git+https://github.com/NVlabs/nvdiffrast.git',
    )
    # render.py imports open3d, which needs the EGL/GL libraries (added after the compile step to keep its cache).
    .apt_install('libegl1', 'libgl1', 'libglu1-mesa', 'libx11-6', 'libusb-1.0-0', 'libxrender1', 'libxext6', 'libsm6', 'libice6', 'libxi6', 'libxrandr2', 'libxinerama1', 'libxcursor1', 'libxxf86vm1', 'libtbb12')
    .run_commands('python -c "import open3d, torch, simple_knn._C, diff_surfel_anych, diff_gaussian_rasterization, nvdiffrast.torch; '
                  'print(open3d.__version__, torch.__version__)"')
    # GLINT's code and the scene, copied into /work at the start of a run (GLINT builds its environment in its folder).
    .add_local_dir(str(LIGHTING / 'GLINT'), remote_path='/src/GLINT', ignore=IGNORE)
    .add_local_dir(str(LIGHTING / 'vigor_gs_data' / 'VSGD' / '0758'), remote_path='/src/VSGD_0758',
                   ignore=['**/clean_image/**', 'test/**', 'train/**', 'poses.mp4'])
    .add_local_dir(str(LIGHTING / 'vigor_gs_data' / '3D-FRONT-T' / 'scene_1'), remote_path='/src/3DFT_scene_1',
                   ignore=['clean_image', 'clean_image/**', '**/clean_image', '**/clean_image/**', 'test', 'test/**',
                           'train', 'train/**', 'transparent_mask', 'transparent_mask/**', 'poses.mp4'])
)

# SpectroMotion's stack as in its setup_colab_t4.sh (torch 2.1.2+cu121, CUDA 12.1 nvcc, gcc 11, the same package
# versions), compiled for sm_89 (L4 and L40S) instead of the T4's sm_75. Python 3.11 (Modal's builder has no 3.10).
# The nvdiffrast and renderutils plugins compile on first use (TORCH_EXTENSIONS_DIR), as on Kaggle.
sm_image = (
    modal.Image.from_registry('nvidia/cuda:12.1.1-devel-ubuntu22.04', add_python='3.11')
    .env({'DEBIAN_FRONTEND': 'noninteractive', 'TZ': 'Etc/UTC'})
    .apt_install('git', 'curl', 'wget', 'unzip', 'ca-certificates', 'build-essential', 'ninja-build', 'libgl1', 'libglib2.0-0',
                 'libgomp1', 'procps', 'file')
    .run_commands('curl -fsSL https://downloads.rclone.org/v1.68.2/rclone-v1.68.2-linux-amd64.zip -o /tmp/r.zip'
                  " && unzip -q -j /tmp/r.zip '*/rclone' -d /usr/local/bin && rm /tmp/r.zip")
    .pip_install('torch==2.1.2', 'torchvision==0.16.2', index_url='https://download.pytorch.org/whl/cu121')
    .pip_install('setuptools<81', 'wheel', 'ninja==1.13.2', 'numpy==1.26.4', 'scipy==1.11.4',
                 'opencv-python-headless==4.10.0.84', 'plyfile==0.8.1', 'imageio==2.27.0', 'imageio-ffmpeg==0.4.9', 'tqdm',
                 'lpips==0.1.4', 'matplotlib==3.7.5', 'gdown==5.2.0', 'dearpygui==1.11.1', 'tensorboard==2.17.1')
    .env({'CUDA_HOME': '/usr/local/cuda', 'TORCH_CUDA_ARCH_LIST': '8.9', 'CC': 'gcc', 'CXX': 'g++',
          'LDSHARED': 'gcc -pthread -shared', 'MAX_JOBS': '4', 'TORCH_EXTENSIONS_DIR': f'{SM_REPO}/.cache/torch_extensions_sm89'})
    .add_local_dir(str(LIGHTING / 'SpectroMotion'), remote_path=str(SM_REPO), copy=True,
                   ignore=IGNORE + ['**/.tmp/**', 'output', 'output/**'])
    .run_commands(f'cd {SM_REPO} && pip install --no-build-isolation --no-deps submodules/simple-knn',
                  f'cd {SM_REPO} && pip install --no-build-isolation --no-deps submodules/depth-diff-gaussian-rasterization',
                  # compat mode, as setup_colab_t4.sh: the repo's own nvdiffrast 0.3.3 wins over any other on sys.path
                  f'cd {SM_REPO} && pip install --no-build-isolation --no-deps --config-settings editable_mode=compat -e nvdiffrast',
                  f'cd {SM_REPO} && python -c "import torch, simple_knn._C, diff_gaussian_rasterization._C, nvdiffrast; '
                  'print(torch.__version__, nvdiffrast.__version__)"')
)


def say(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


SYNC_LOCK = threading.Lock()  # the periodic sync and the final one never overlap


def note(log, message):
    """A line in the Modal log and in the job log (the job log goes to Drive, the Modal log keeps only 100 lines)."""
    say(message)
    if log is not None:
        with open(log, 'a') as handle:
            handle.write(f'[{time.strftime("%H:%M:%S")}] {message}\n')


def rclone(*args, log=None, report=False):
    """report: also record which files were copied (rclone -v), so a sync that skips a checkpoint is visible."""
    if report:
        args = (*args, '-v')
    try:
        # rclone gives up on a stalled transfer (--timeout) and the call itself on a hung process (1 h): per-call
        # network time-outs, so that one stuck upload cannot block every later sync (not a limit on the job).
        result = subprocess.run(['rclone', *args, '--retries', '3', '--low-level-retries', '10', '--timeout', '10m',
                                 '--contimeout', '1m'], text=True, errors='replace', stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=3600)
        ok = result.returncode == 0
        detail = ' | '.join(l for l in result.stdout.splitlines()[-3:] if 'token' not in l.lower())
    except subprocess.TimeoutExpired:
        ok, detail = False, 'no answer within 1 h; retried at the next sync'
    if not ok:
        note(log, f'rclone {args[0]} {args[1] if len(args) > 1 else ""} FAILED: {detail}')
    elif report:
        copied = [l.split('INFO  : ', 1)[-1].split(':')[0] for l in result.stdout.splitlines() if ': Copied' in l]
        note(log, f'[sync] copied {len(copied)} file(s): ' + ', '.join(c for c in copied if 'train_visualizations' not in c)[:400])
    return ok


def bash(script, log):
    """Run a bash script; its output goes to the log file and (without progress bars) to the Modal log."""
    with open(log, 'a') as handle:
        handle.write(f'\n$ {script}\n')
        handle.flush()
        process = subprocess.Popen(['bash', '-c', script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   env=dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg'))
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            if 'Training progress' not in line and 'it/s' not in line:
                print(line, end='', flush=True)
        return process.wait()


def drive_list(path, pattern):
    result = subprocess.run(['rclone', 'lsf', path, '--include', pattern, '--files-only'], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=600)
    if result.returncode == 3:  # rclone: directory not found (nothing uploaded there yet)
        return []
    return sorted(result.stdout.split()) if result.returncode == 0 else None


def push_steps(run, log):
    """Upload the newest step_NNNNNN.pt of each checkpoints folder under its own name; keep the newest KEEP_STEPS."""
    ok = True
    for folder in sorted((RUNS / run).glob('**/checkpoints')):
        steps = sorted(folder.glob('step_*.pt'))
        if not steps:
            continue
        remote = f'{DRIVE}/runs/{run}/{folder.relative_to(RUNS / run)}'
        on_drive = drive_list(remote, 'step_*.pt')
        if on_drive is None:
            note(log, f'[sync] could not list {remote}; retried at the next sync')
            ok = False
            continue
        newest = steps[-1].name
        if newest not in on_drive:
            if not rclone('copyto', str(steps[-1]), f'{remote}/{newest}', '--drive-chunk-size', '64M', log=log):
                ok = False
                continue
            note(log, f'[sync] checkpoint {newest} -> Drive')
            on_drive = sorted(on_drive + [newest])
            # latest.pt is no longer uploaded: remove an older copy so Drive holds no stale checkpoint (the pull
            # rebuilds latest.pt from the newest step file).
            if subprocess.run(['rclone', 'deletefile', f'{remote}/latest.pt'], capture_output=True).returncode == 0:
                note(log, '[sync] removed the old latest.pt from Drive (step files replace it)')
        for old in on_drive[:-KEEP_STEPS]:
            rclone('deletefile', f'{remote}/{old}', log=log)
    return ok


def pull_steps(run):
    """Resume from the newest step file on Drive when it is newer than the pulled latest.pt (or there is none)."""
    listing = subprocess.run(['rclone', 'lsjson', '-R', f'{DRIVE}/runs/{run}', '--include', 'step_*.pt',
                              '--files-only'], text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=600)
    if listing.returncode != 0:
        say(f'could not list the step checkpoints of {run}; resuming from latest.pt')
        return
    newest = {}
    for entry in json.loads(listing.stdout or '[]'):
        if pathlib.PurePosixPath(entry['Path']).parent.name != 'checkpoints':
            continue
        folder = str(pathlib.PurePosixPath(entry['Path']).parent)
        if entry['Name'] > newest.get(folder, {}).get('Name', ''):
            newest[folder] = entry
    for folder, entry in newest.items():
        latest = RUNS / run / folder / 'latest.pt'
        drive_time = datetime.datetime.fromisoformat(entry['ModTime'].replace('Z', '+00:00')).timestamp()
        if latest.exists() and latest.stat().st_mtime >= drive_time - 1:
            continue
        if rclone('copyto', f'{DRIVE}/runs/{run}/{entry["Path"]}', str(latest) + '.partial'):
            os.replace(str(latest) + '.partial', latest)
            say(f'resume checkpoint: {entry["Path"]} -> {folder}/latest.pt')


def prune_checkpoints(run, log):
    """SpectroMotion: keep the newest KEEP_SM_CHECKPOINTS checkpoint_*.pth, here and on Drive (as Kaggle's PRUNE)."""
    for folder in sorted((RUNS / run).glob('**/checkpoints')):
        local = sorted(folder.glob('checkpoint_*.pth'))
        if not local:
            continue
        for old in local[:-KEEP_SM_CHECKPOINTS]:
            old.unlink()
        remote = f'{DRIVE}/runs/{run}/{folder.relative_to(RUNS / run)}'
        on_drive = drive_list(remote, 'checkpoint_*.pth') or []
        if local[-1].name in on_drive:  # only once the newest one is on Drive
            for old in on_drive[:-KEEP_SM_CHECKPOINTS]:
                if rclone('deletefile', f'{remote}/{old}', log=log):
                    note(log, f'[sync] removed the older {old} from Drive')


def push(job, log, state):
    run = JOBS[job]['run']
    with SYNC_LOCK:
        ok = rclone('copy', str(RUNS / run), f'{DRIVE}/runs/{run}', *PUSH_FILTERS, '--transfers', '4',
                    '--drive-chunk-size', '64M', log=log, report=True)
        ok = push_steps(run, log) and ok
        prune_checkpoints(run, log)
        note(log, f'[sync] run folder -> Drive {"ok" if ok else "FAILED (see above)"} ({state})')
        rclone('copyto', str(log), f'{DRIVE}/logs/{log.name}', log=log)
        lines = log.read_text(errors='replace').replace('\r', '\n').splitlines()
        status = WORK / f'status_{job}.json'
        status.write_text(json.dumps({'job': job, 'state': state, 'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                                      'last_sync_ok': ok, 'last_line': next((l for l in reversed(lines) if l.strip()), '')[-200:]},
                                     indent=2))
        rclone('copyto', str(status), f'{DRIVE}/status_modal_{job}.json', log=log)


def run_job(job, steps):
    """Pull the run from Drive (resume), run `steps` while syncing to Drive every PUSH_MINUTES, mark it done."""
    run = RUNS / JOBS[job]['run']
    run.mkdir(parents=True, exist_ok=True)
    rclone('copy', f'{DRIVE}/runs/{JOBS[job]["run"]}', str(run), *RCLONE_FILTERS, '--transfers', '8')
    pull_steps(JOBS[job]['run'])
    if (run / '.modal_done').exists():
        say(f'{job}: already finished')
        return True
    log = LOGS / f'modal_{job}_{time.strftime("%Y%m%d_%H%M%S")}.log'
    log.touch()
    stop = threading.Event()

    def sync():
        while not stop.wait(PUSH_MINUTES * 60):
            try:
                push(job, log, 'running')
            except Exception as error:  # the sync must outlive any single failure
                note(log, f'[sync] error: {error!r}; retried at the next sync')

    threading.Thread(target=sync, daemon=True).start()
    state = 'failed'
    try:
        code = steps(log)
        if code == 0 and (run / JOBS[job]['result']).exists():
            (run / '.modal_done').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
            state = 'finished'
        else:
            state = f'failed (exit {code}); see logs/{log.name}'
    finally:
        stop.set()
        push(job, log, state)
    say(f'{job}: {state}')
    return state == 'finished'


def rt_steps(log):
    """viet's train.py command of the RT-Splatting rows at -r 1 (with the complete checkpoint), then render and metrics."""
    model = RUNS / JOBS['rt']['run']
    go = f'cd {VIET} && python -u '
    if not (model / 'point_cloud' / 'iteration_61000' / 'point_cloud.ply').exists():
        code = bash(go + f'train_resumable.py -s {SCENE} -m {model} -r 1 --eval --ignore_clean_images --data_device cuda '
                    '--iterations 61000 --init_until_iter 700 --norm_loss_from_iter 700 --test_iterations 15250 30500 61000 '
                    '--checkpoint_interval 1000', log)
        if code != 0:
            return code
    if len(list((model / 'test' / 'ours_61000' / 'renders').glob('*.png'))) != 29:
        code = bash(go + f'render.py -m {model} --skip_train --skip_mesh', log)
        if code != 0:
            return code
    return bash(go + f'metrics.py -m {model}', log) if not (model / 'results.json').exists() else 0


GLINT_SETUP = (f'export GLINT_WORK={WORK} GLINT_WORKSPACE={WORKSPACE} GLINT_REPO={GLINT} GLINT_CONDA_ROOT={WORK}/miniforge3 '
               'GLINT_MIN_FREE_GB=1 MAX_JOBS=4\n')
GLINT_ACTIVATE = (GLINT_SETUP + 'source "$GLINT_REPO/setup_lab_gpu.sh" --activate-only || exit 3\n'
                  '_glint_ensure_optix_libs || exit 4\n'  # OptiX libraries of this host's driver, when the image lacks them
                  'export LD_LIBRARY_PATH="$GLINT_OPTIX_LIBS:$LD_LIBRARY_PATH"\ncd "$GLINT_REPO"\n')
GLINT_CHECK = ('import torch, gsplat.csrc, diff_surfel_tracing\nfrom diff_surfel_tracing import SurfelTracer\n'
               'assert torch.cuda.is_available(); SurfelTracer()\nprint("GLINT environment ok:", torch.cuda.get_device_name())')


def glint_env(log):
    """GLINT's environment: restored from the Volume, else built once and saved there. 0 when ready."""
    key = hashlib.sha256(b''.join((GLINT / f).read_bytes() for f in ('setup_lab_gpu.sh', 'requirements.txt', 'pyproject.toml'))).hexdigest()[:12]
    archive = pathlib.Path('/vol') / f'glint-env-{key}.tar'
    check = GLINT_ACTIVATE + f'.conda/bin/python -c {shlex.quote(GLINT_CHECK)}'
    ready = False
    if archive.exists():
        say(f'restoring the GLINT environment {archive.name}')
        subprocess.run(['tar', '-C', str(WORKSPACE), '-xf', str(archive)], check=True)
        shutil.copytree('/src/GLINT', GLINT, symlinks=True, dirs_exist_ok=True)  # the current code over the archived one
        ready = bash(check, log) == 0
    if not ready:
        say('building the GLINT environment (setup_lab_gpu.sh install, about 1 h, once)')
        if bash(GLINT_SETUP + 'bash "$GLINT_REPO/setup_lab_gpu.sh" install', log) != 0 or bash(check, log) != 0:
            return 5
        subprocess.run(['tar', '-C', str(WORKSPACE), '-cf', str(archive) + '.partial', '--exclude=GLINT/.cache/pip',
                        '--exclude=GLINT/.cache/tmp', 'GLINT'], check=True)  # environment, editable install, built extensions
        os.replace(str(archive) + '.partial', archive)
        volume.commit()
    return 0


def glint_steps(log):
    """GLINT VSGD/0758 -r 1, spatial_scale 6.810 (run_VSGD.py)."""
    code = glint_env(log)
    if code != 0:
        return code
    root = RUNS / JOBS['glint']['run']
    # Exported BEFORE the activation: setup_lab_gpu.sh --activate-only copies GLINT_RESULTS_LOCAL into
    # GLINT_COLAB_RESULTS_ROOT, which decides where run_VSGD.py writes (root/vsgd/0758, the folder synced to Drive).
    return bash(f'export GLINT_RESULTS_LOCAL={root} GLINT_LOGS_LOCAL={LOGS}/glint\n' + GLINT_ACTIVATE +
                f'.conda/bin/python -u run_VSGD.py --scenes 0758 -r 1 --spatial-scale 6.810 --ray-chunk-size 0 --num-workers 2 '
                f'--data-root {SCENE.parent} --output-root {WORK}/glint_prepared', log)


def glint3dft_steps(log):
    """GLINT 3D-FRONT-T/scene_1 -r 1 with the authors' scene settings (run_3DFRONTT.py), the Kaggle job's command.
    A checkpoint whose data or configuration does not match stops GLINT (it never restarts from scratch silently)."""
    code = glint_env(log)
    if code != 0:
        return code
    root = RUNS / JOBS['glint3dft']['run']
    return bash(f'export GLINT_RESULTS_LOCAL={root} GLINT_LOGS_LOCAL={LOGS}/glint\n' + GLINT_ACTIVATE +
                f'.conda/bin/python -u run_3DFRONTT.py --scenes scene_1 -r 1 --ray-chunk-size 0 --num-workers 2 '
                # The Kaggle layout <prepared root>/<run>/scene_1/_prepared: GLINT identifies the scene by the two folder
                # names above _prepared ('3D-FRONT-T_scene_1_r1', 'scene_1') and refuses to resume when they differ.
                f'--data-root {FRONT.parent} --output-root {WORK}/glint_prepared/{JOBS["glint3dft"]["run"]}', log)


def sm_data():
    """WayveScene101/scene_001 exactly as on Kaggle: its data tar from Drive, checked against the inputs manifest."""
    datasets = WORKSPACE / 'datasets'
    if (datasets / 'WayveScene101' / 'scene_001' / 'colmap' / 'frames.json').exists():
        return
    datasets.mkdir(parents=True, exist_ok=True)
    archive = WORK / 'data_wayve_scene_001.tar'
    manifest = json.loads(subprocess.run(['rclone', 'cat', f'{DRIVE}/inputs/manifest.json'], capture_output=True,
                                         text=True, check=True).stdout)
    if not rclone('copyto', f'{DRIVE}/inputs/{archive.name}', str(archive)):
        raise SystemExit(f'could not download {archive.name} from Drive')
    digest = hashlib.sha256()
    with open(archive, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    if digest.hexdigest() != manifest['files'][archive.name]['sha256']:
        raise SystemExit(f'{archive.name}: checksum differs from inputs/manifest.json')
    subprocess.run(['tar', '-C', str(datasets), '-xf', str(archive)], check=True)
    archive.unlink()
    say(f'WayveScene101/scene_001 ready in {datasets}')


def sm_steps(log):
    """The Kaggle job's command: run_wayvescene.py -r 2 (train with --resume auto, render, metrics), output -> run."""
    output = SM_REPO / 'output'  # SpectroMotion writes to <repo>/output/wayvescene101/<scene>
    if output.is_symlink() or output.is_file():
        output.unlink()
    elif output.exists():
        shutil.rmtree(output)
    output.symlink_to(RUNS / JOBS['spectromotion']['run'], target_is_directory=True)
    return bash(f'cd {SM_REPO} && python -u run_wayvescene.py --scenes scene_001 -r 2 --checkpoint_interval 1000', log)


# GPU: L4 for GLINT 3D-FRONT-T (2026-12-03). Cost per training step = price / speed. With the CPU and memory reservation
# (about $0.22/h) T4 $0.76/h, L4 $0.96/h, L40S $2.21/h: L4 beats T4 when it is more than 1.26x faster (Kaggle T4:
# 2.85 s/step, so below 2.26 s/step), and L40S beats L4 only when more than 2.3x faster than L4. The GLINT environment
# in the Volume is built for sm_89 (L4 and L40S); a T4 (sm_75) would need a rebuild. RT-Splatting and GLINT VSGD (done)
# ran on the L40S.
GPU = 'L4'


def drive_setup():
    conf = pathlib.Path('/root/.config/rclone/rclone.conf')
    conf.parent.mkdir(parents=True, exist_ok=True)
    conf.write_text(os.environ['RCLONE_CONF'].rstrip('\n') + '\n')
    if not rclone('lsd', 'gdrive:DACN_HK261/results'):
        raise SystemExit('rclone cannot reach Drive (the token in the secret vigor-gs-rclone may have expired)')
    subprocess.run(['nvidia-smi'], check=False)


@app.function(image=image, gpu=GPU,
              # Reservations are billed when unused (Modal bills max(reservation, use)); measured on the GLINT VSGD run:
              # about 1.9 cores and at most 6.9 GB of RAM. CPU can burst above the reservation; 16 GB of memory leaves
              # room for 3D-FRONT-T (not measured on Modal; Kaggle sessions have 30 GB).
              cpu=2.0, memory=16384, volumes={'/vol': volume},
              secrets=[modal.Secret.from_name('vigor-gs-rclone')], timeout=60 * 60 * 24)
def run_reruns(jobs: str = 'rt,glint'):
    for folder in (RUNS, LOGS, SCENE.parent):
        folder.mkdir(parents=True, exist_ok=True)
    if not GLINT.exists():
        shutil.copytree('/src/GLINT', GLINT, symlinks=True)
    if not SCENE.exists():
        shutil.copytree('/src/VSGD_0758', SCENE)
    if 'glint3dft' in jobs and not FRONT.exists():
        FRONT.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree('/src/3DFT_scene_1', FRONT)
    drive_setup()
    for job in jobs.split(','):
        if not run_job(job.strip(), {'rt': rt_steps, 'glint': glint_steps, 'glint3dft': glint3dft_steps}[job.strip()]):
            say(f'{job} did not finish; later jobs are not started. Run the same command again to continue.')
            return


# SpectroMotion on the L4 as well: on Kaggle's T4 it ran at 7.0 s/step (13000 steps left = about 25 h, $19 on a Modal
# T4); the L4 is the cheaper per step once it is more than 1.26x faster.
# Measured on the first L4 run (2026-12-04): 3.8 s/step with the GPU at 100 %, one CPU core busy and 3.7 GB of RAM in
# use, so the reservation (billed even when unused) is 1 core and 4 GB; both are requests, not limits.
@app.function(image=sm_image, gpu=GPU, cpu=1.0, memory=4096,
              secrets=[modal.Secret.from_name('vigor-gs-rclone')], timeout=60 * 60 * 24)
def run_spectromotion():
    for folder in (RUNS, LOGS):
        folder.mkdir(parents=True, exist_ok=True)
    drive_setup()
    sm_data()
    if not run_job('spectromotion', sm_steps):
        say('spectromotion did not finish. Run the same command again to continue.')


@app.local_entrypoint()
def main(jobs: str = 'rt,glint'):
    # Must be launched with `modal run --detach`, otherwise the app stops when this entrypoint returns.
    if jobs == 'spectromotion':
        call = run_spectromotion.spawn()
        print(f'Spawned run_spectromotion() as call id: {call.object_id}')
        return
    call = run_reruns.spawn(jobs=jobs)
    print(f'Spawned run_reruns({jobs}) as call id: {call.object_id}')
    print('Tail logs with: modal app logs baseline-reruns')
