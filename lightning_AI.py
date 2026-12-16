#!/usr/bin/env python3
r"""
Continue the unfinished Modal run (modal_app.py) on a Lightning AI Studio GPU, with the Lightning credits.

Same scenes, model folders, train.py command and Drive layout as modal_app.py, so the run resumes the checkpoints
Modal left on Drive and pushes its progress back to the same place:

    gdrive:DACN_HK261/results/vigor_gs/output/<model>   (results; a scene with results.json is skipped)
    gdrive:DACN_HK261/results/vigor_gs/logs/            (train_lightning_<scene>_<time>.log, lightning_runner_<time>.log)

Why two places: Lightning's API refuses requests from Vietnam ("not available in your region"), so this computer
cannot start or drive a Studio; the browser works, and code running inside a Studio (a US machine) is not affected.

1. On this computer (once, and again after you change the code):
       python lightning_AI.py
   packs the code and uploads it to Drive, checks the scene data on Drive, checks that Modal is not running the same
   models, and puts two files in .cache/lightning_upload/ (opened in the file manager): lightning_AI.py and
   rclone.conf (only the [gdrive] section; it holds your Drive token, so drop it only into your own private Studio).

2. In the browser (platform.lightning.ai): open or create a Studio, switch its machine to GPU **L4** (24 GB; a T4 runs
   out of memory in Wayve's Phase II, which peaks at 15.9 GB), drag the two files into the Studio's file panel
   (/teamspace/studios/this_studio), open a terminal and run:
       python lightning_AI.py
   It runs in the background (closing the tab or the terminal does not stop it) and follows the log; Ctrl+C only
   stops following. Inside the Studio:
       python lightning_AI.py            # start, or follow the run that is already going
       python lightning_AI.py --status   # GPU, credits, progress of every scene, last log lines
       python lightning_AI.py --stop     # stop training now, push to Drive (the Studio keeps running)

What the Studio does: auto-sleep off -> rclone -> code + scene data from Drive -> Python env (torch 2.9.1 cu128, as on
Modal) -> builds gsplat 1.5.3, simple-knn, diff-surfel-anych for this GPU (once; kept in the Studio) -> GPU check ->
for WayveScene101 then 3D-FRONT-T (VSGD is finished): pull the model folder from Drive, train.py (resumes Phase I/II/
joint from the last checkpoint, then test renders and metrics), push to Drive every 10 minutes and at the end ->
stops the Studio when everything is done, so it stops using credits.

Credits: every 10 minutes the run reads your balance; below MIN_CREDITS it pushes to Drive and stops the Studio (the
same command resumes after you add credits). Estimates on an L4 at 2.2 s/it (Phase II) and about 2.6 s/it (joint):
Wayve needs about 23 h more (Phase II from about iteration 4000 of 30000, then 9000 joint iterations), 3D-FRONT-T
about 12-16 h. The log prints the measured credits per hour, so you can see early whether both fit.
"""

import argparse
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
from pathlib import Path

# ---------------------------------------------------------------- shared settings (match modal_app.py)
DRIVE_ROOT = 'gdrive:DACN_HK261/results/vigor_gs'
DRIVE_RESULTS = f'{DRIVE_ROOT}/output'
DRIVE_LOGS = f'{DRIVE_ROOT}/logs'
DRIVE_DATA = f'{DRIVE_ROOT}/kaggle_inputs'          # data_*.tar: <dataset>/<scene>/colmap without clean_image
DRIVE_CODE = f'{DRIVE_ROOT}/lightning_inputs/code.tar.gz'
RCLONE_VERSION = 'v1.68.2'
RCLONE_FILTERS = ['--exclude', '*.tmp', '--exclude', '*.resume.tmp', '--exclude', 'other/**']
# name -> (scene source under vigor_gs_data, model folder under output/, resolution, extra train.py args, data archive)
SCENES = {
    'vsgd_0758_v2': ('VSGD/0758', 'vsgd_0758_r1_v2', 1, '--max_tile_entries 2000000000', 'data_vsgd_0758.tar'),
    'wayvescene101_scene_001_v2': ('WayveScene101/scene_001', 'wayvescene101_scene_001_r2_v2', 2,
                                   '--max_tile_entries 2000000000', 'data_wayve_scene_001.tar'),
    '3dfrontt_scene_1_v2': ('3D-FRONT-T/scene_1', '3dfrontt_scene_1_r1_v2', 1, '--max_tile_entries 2000000000',
                            'data_3dfront_scene_1.tar'),
}
ORDER = ('wayvescene101_scene_001_v2', '3dfrontt_scene_1_v2', 'vsgd_0758_v2')  # finished scenes are skipped
SYNC_MINUTES = 10
MIN_CREDITS = 0.5
MIN_GPU_MIB = 20000

# The Modal/lab layout: every saved config.json holds these absolute paths, so the Studio reproduces them.
USER_DATA = Path('/user-data')
WORKSPACE = USER_DATA / 'Lighting_GS'
REPO = WORKSPACE / 'vigor_gs_quan_dang'
DATA_ROOT = WORKSPACE / 'vigor_gs_data'
RESULTS_ROOT = USER_DATA / 'vigor_gs_results_v2'
RESULTS_LOCAL = RESULTS_ROOT / 'output'
LOGS_LOCAL = RESULTS_ROOT / 'logs'

STUDIO_HOME = Path('/teamspace/studios/this_studio')
TORCH = ('torch==2.9.1', 'torchvision==0.24.1')
TORCH_INDEX = 'https://download.pytorch.org/whl/cu128'
PACKAGES = ('numpy==1.26.4', 'opencv-python-headless<4.12', 'plyfile', 'scipy', 'matplotlib', 'pillow', 'tqdm',
            'jaxtyping', 'rich', 'ninja', 'setuptools<82', 'wheel')
GSPLAT = 'gsplat==1.5.3'
CODE_SKIP_DIRS = {'output', '.conda', '.git', '__pycache__', '.cache', 'build', '.pytest_cache', '.ipynb_checkpoints',
                  'dist', 'report', 'assets'}
CODE_SKIP_SUFFIXES = ('.so', '.o', '.pth', '.pt', '.ply', '.mp4', '.pdf', '.zip', '.tar', '.gz', '.pyc', '.png',
                      '.jpg', '.jpeg')


def say(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def in_studio():
    return bool(os.environ.get('LIGHTNING_CLOUD_SPACE_ID')) or STUDIO_HOME.is_dir()


def run(command, check=True, capture=False, **kwargs):
    if capture:
        result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kwargs)
        if check and result.returncode != 0:
            print(result.stdout[-6000:], flush=True)
            raise SystemExit(f'failed ({result.returncode}): {shlex.join(map(str, command))}')
        return result
    result = subprocess.run(command, **kwargs)
    if check and result.returncode != 0:
        raise SystemExit(f'failed ({result.returncode}): {shlex.join(map(str, command))}')
    return result


# ================================================================ on this computer
def local_prepare(args):
    repo = Path(__file__).resolve().parent
    stage = repo.parent / '.cache' / 'lightning_upload'
    stage.mkdir(parents=True, exist_ok=True)
    if shutil.which('rclone') is None:
        raise SystemExit('rclone is not installed on this computer (it is what reaches Google Drive).')
    if run(['rclone', 'lsd', DRIVE_ROOT, '--max-depth', '1'], check=False, capture=True).returncode != 0:
        raise SystemExit(f'rclone cannot reach {DRIVE_ROOT}.')

    if not args.ignore_modal and shutil.which('modal'):
        listing = run(['modal', 'app', 'list', '--json'], check=False, capture=True)
        try:
            apps = json.loads(listing.stdout) if listing.returncode == 0 else []
        except ValueError:
            apps = []
        live = [a for a in apps if 'vigor-gs' in json.dumps(a) and 'stopped' not in json.dumps(a).lower()]
        if live:
            raise SystemExit('Modal is still running vigor-gs; both would write the same model folders on Drive. '
                             'Stop it (modal app stop vigor-gs) or pass --ignore_modal.')
        say('Modal: no vigor-gs app running')

    say(f'packing the code of {repo}')
    code = stage / 'code.tar.gz'

    def code_filter(info):
        parts = Path(info.name).parts
        if any(p in CODE_SKIP_DIRS or p.endswith('.egg-info') for p in parts):
            return None
        if info.isfile() and info.name.endswith(CODE_SKIP_SUFFIXES):
            return None
        return info

    with tarfile.open(code, 'w:gz') as archive:
        archive.add(repo, arcname='repo', filter=code_filter)
    names = set(tarfile.open(code).getnames())
    for needed in ('repo/train.py', 'repo/render.py', 'repo/metrics.py', 'repo/submodules/simple-knn/setup.py',
                   'repo/submodules/diff-surfel-anych/setup.py', 'repo/lpipsPyTorch/__init__.py'):
        if needed not in names:
            raise SystemExit(f'{needed} is missing from the code archive')
    say(f'uploading the code ({code.stat().st_size / 2**20:.1f} MB) to {DRIVE_CODE}')
    run(['rclone', 'copyto', str(code), DRIVE_CODE, '--retries', '5'])
    run(['rclone', 'check', str(stage), DRIVE_CODE.rsplit('/', 1)[0], '--one-way', '--include', 'code.tar.gz'],
        capture=True)

    listing = run(['rclone', 'lsf', DRIVE_DATA], check=False, capture=True).stdout.split()
    missing = [archive for name in ORDER for archive in [SCENES[name][4]] if archive not in listing]
    if missing:
        raise SystemExit(f'scene data missing on Drive ({", ".join(missing)}): run '
                         '`python ablations_kaggle_t4.py --upload_bundle` once, then this command again.')
    say('scene data on Drive: ' + ', '.join(SCENES[n][4] for n in ORDER))

    for name in ORDER:
        model = SCENES[name][1]
        listing = subprocess.run(['rclone', 'lsf', f'{DRIVE_RESULTS}/{model}', '--max-depth', '1'], text=True,
                                 capture_output=True)
        files = listing.stdout.split() if listing.returncode == 0 else []
        state = 'finished (results.json on Drive), will be skipped' if 'results.json' in files else \
            ('to resume from its Drive checkpoints' if files else 'to start from scratch')
        say(f'{model}: {state}')

    conf_path = Path(os.environ.get('RCLONE_CONFIG') or Path.home() / '.config' / 'rclone' / 'rclone.conf')
    lines, keep = [], False
    for line in conf_path.read_text().splitlines():
        if line.strip().startswith('['):
            keep = line.strip() == '[gdrive]'
        if keep:
            lines.append(line)
    if not lines:
        raise SystemExit(f'{conf_path} has no [gdrive] section')
    conf = stage / 'rclone.conf'
    conf.write_text('\n'.join(lines) + '\n')
    conf.chmod(0o600)
    shutil.copy2(Path(__file__).resolve(), stage / 'lightning_AI.py')
    code.unlink()
    try:
        subprocess.Popen(['xdg-open', str(stage)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass
    print(f'''
Ready. Now in the browser (platform.lightning.ai):
  1. Open a Studio (e.g. scratch-studio-devbox, or "Start a Studio"), and switch its machine to GPU L4.
  2. Drag these two files into the Studio's file panel (this_studio):
       {stage / 'lightning_AI.py'}
       {stage / 'rclone.conf'}      (your Drive token: only into your own private Studio)
  3. Open a terminal in the Studio and run:   python lightning_AI.py
''', flush=True)


# ================================================================ inside the Studio
WORK = STUDIO_HOME / 'vigor'          # persistent across Studio restarts
VENV = WORK / 'venv'
VPY = VENV / 'bin' / 'python'
RUNNER_LOG = WORK / 'runner.log'
PID_FILE = WORK / 'worker.pid'
STOP_FILE = WORK / 'stop.request'
RCLONE_CONF = WORK / 'rclone.conf'


def rclone(*args, check=False, quiet=False):
    command = ['rclone', '--config', str(RCLONE_CONF), *args]
    if not quiet:
        print('+ rclone ' + ' '.join(args), flush=True)
    result = subprocess.run(command)
    if check and result.returncode != 0:
        raise SystemExit(f'rclone {args[0]} failed ({result.returncode})')
    return result.returncode == 0


def rclone_out(*args):
    result = subprocess.run(['rclone', '--config', str(RCLONE_CONF), *args], text=True, capture_output=True)
    return result.stdout if result.returncode == 0 else None


def as_root(command):
    if os.geteuid() == 0:
        return run(command, check=False, capture=True)
    if shutil.which('sudo') is None:
        return subprocess.CompletedProcess(command, 1, 'sudo is not available')
    return run(['sudo', '-n', *command], check=False, capture=True)


def setup_paths():
    """/user-data -> <studio>/vigor/user-data (persistent), the absolute paths in the saved model configs."""
    target = WORK / 'user-data'
    target.mkdir(parents=True, exist_ok=True)
    if USER_DATA.is_symlink() and USER_DATA.resolve() == target.resolve():
        pass
    elif USER_DATA.exists() and not USER_DATA.is_symlink():
        if not os.access(USER_DATA, os.W_OK):
            raise SystemExit(f'{USER_DATA} exists and is not writable')
        target = USER_DATA
    else:
        result = as_root(['ln', '-sfn', str(target), str(USER_DATA)])
        if result.returncode != 0:
            raise SystemExit(f'cannot create {USER_DATA} (needs root or passwordless sudo): {result.stdout.strip()}')
    for path in (WORKSPACE, DATA_ROOT, RESULTS_LOCAL, LOGS_LOCAL, RESULTS_ROOT / '.cache' / 'torch'):
        path.mkdir(parents=True, exist_ok=True)


def install_rclone():
    found = shutil.which('rclone')
    if found:
        return
    bin_dir = WORK / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    binary = bin_dir / 'rclone'
    if not binary.exists():
        # downloads.rclone.org answers 403 to Python's default User-Agent; GitHub is the fallback
        name = f'rclone-{RCLONE_VERSION}-linux-amd64.zip'
        errors = []
        for url in (f'https://downloads.rclone.org/{RCLONE_VERSION}/{name}',
                    f'https://github.com/rclone/rclone/releases/download/{RCLONE_VERSION}/{name}'):
            archive = WORK / 'rclone.zip'
            try:
                say(f'downloading rclone {RCLONE_VERSION} from {url.split("/")[2]}')
                request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) vigor-gs'})
                with urllib.request.urlopen(request, timeout=120) as response, open(archive, 'wb') as out:
                    shutil.copyfileobj(response, out)
                with zipfile.ZipFile(archive) as z:
                    member = next(n for n in z.namelist() if n.endswith('/rclone'))
                    partial = binary.with_suffix('.partial')
                    with z.open(member) as source, open(partial, 'wb') as out:
                        shutil.copyfileobj(source, out)
                partial.chmod(0o755)
                partial.replace(binary)
                break
            except Exception as error:
                errors.append(f'{url.split("/")[2]}: {error}')
            finally:
                archive.unlink(missing_ok=True)
        else:
            raise SystemExit('cannot download rclone: ' + '; '.join(errors))
    os.environ['PATH'] = f'{bin_dir}:{os.environ["PATH"]}'


def find_rclone_conf():
    """rclone.conf dropped next to this file or into this_studio: moved to WORK (0600)."""
    for candidate in (Path(__file__).resolve().parent / 'rclone.conf', STUDIO_HOME / 'rclone.conf', Path.cwd() / 'rclone.conf'):
        if candidate.is_file() and candidate.resolve() != RCLONE_CONF.resolve():
            WORK.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, RCLONE_CONF)
            RCLONE_CONF.chmod(0o600)
            candidate.unlink()
            say(f'rclone.conf moved to {RCLONE_CONF}')
            break
    if not RCLONE_CONF.is_file():
        raise SystemExit('rclone.conf not found: run `python lightning_AI.py` on your computer and drag the '
                         'rclone.conf it makes into this Studio (next to lightning_AI.py).')


def check_drive():
    if rclone_out('lsd', DRIVE_ROOT, '--max-depth', '1') is None:
        raise SystemExit(f'rclone cannot reach {DRIVE_ROOT}: the rclone.conf token may have expired; make a new one '
                         'on your computer (python lightning_AI.py) and drag it in again.')


def gpu_info():
    out = run(['nvidia-smi', '--query-gpu=name,memory.total,compute_cap', '--format=csv,noheader,nounits'],
              check=False, capture=True) if shutil.which('nvidia-smi') else None
    if out is None or out.returncode != 0 or not out.stdout.strip():
        return None
    name, memory, cap = [x.strip() for x in out.stdout.strip().splitlines()[0].split(',')]
    return name, int(float(memory)), cap


def memory_gb():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemTotal:'):
            return int(line.split()[1]) / 2**20
    return 0.0


def fetch_inputs(names):
    inputs = WORK / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    rclone('copyto', DRIVE_CODE, str(inputs / 'code.tar.gz'), check=True)
    for name in names:
        rclone('copyto', f'{DRIVE_DATA}/{SCENES[name][4]}', str(inputs / SCENES[name][4]), check=True)
    marker = WORK / 'extracted.json'
    done = json.loads(marker.read_text()) if marker.exists() else {}
    for path in [inputs / 'code.tar.gz'] + [inputs / SCENES[n][4] for n in names]:
        stamp = f'{path.stat().st_size}:{int(path.stat().st_mtime)}'
        if done.get(path.name) == stamp and (path.name != 'code.tar.gz' or (REPO / 'train.py').exists()):
            continue
        say(f'extracting {path.name}')
        if path.name == 'code.tar.gz':
            staging = WORK / 'code_staging'
            shutil.rmtree(staging, ignore_errors=True)
            extract(path, staging)
            REPO.mkdir(parents=True, exist_ok=True)
            # copy over the old tree: the in-place extension builds (*.so, build/) stay
            shutil.copytree(staging / 'repo', REPO, dirs_exist_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
            output = REPO / 'output'
            if not output.is_symlink():
                if output.exists():
                    shutil.rmtree(output)
                output.symlink_to(RESULTS_LOCAL, target_is_directory=True)
        else:
            extract(path, DATA_ROOT)
        done[path.name] = stamp
        marker.write_text(json.dumps(done, indent=1))


def extract(archive_path, target):
    with tarfile.open(archive_path) as archive:
        try:
            archive.extractall(target, filter='data')
        except TypeError:
            archive.extractall(target)


def python_env():
    marker = WORK / 'env.json'
    wanted = {'torch': TORCH, 'packages': PACKAGES}
    if VPY.exists() and marker.exists() and json.loads(marker.read_text()) == wanted:
        return
    say('creating the Python environment (torch 2.9.1 cu128; a few minutes, once)')
    if not VPY.exists():
        base = sys.executable
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):  # numpy 1.26.4 (as on Modal) has wheels for 3.9-3.12
            conda = os.environ.get('CONDA_EXE') or shutil.which('conda')
            if conda is None:
                raise SystemExit(f'Python {sys.version.split()[0]} here and no conda to install Python 3.11')
            say('installing Python 3.11 with conda (once)')
            run([conda, 'create', '-y', '-q', '-p', str(WORK / 'py311'), 'python=3.11'])
            base = str(WORK / 'py311' / 'bin' / 'python')
        run([base, '-m', 'venv', str(VENV)])
    run([str(VPY), '-m', 'pip', 'install', '-q', '--upgrade', 'pip'])
    run([str(VPY), '-m', 'pip', 'install', '-q', *TORCH, '--index-url', TORCH_INDEX])
    run([str(VPY), '-m', 'pip', 'install', '-q', *PACKAGES])
    marker.write_text(json.dumps(wanted))


def nvcc_major(cuda_home):
    nvcc = Path(cuda_home) / 'bin' / 'nvcc'
    if not nvcc.exists():
        return None
    out = run([str(nvcc), '--version'], check=False, capture=True).stdout
    for token in out.replace(',', ' ').split():
        if token.startswith('V') and token[1:2].isdigit():
            return int(token[1:].split('.')[0])
    return None


def cuda_toolkit():
    """A CUDA 12 toolkit (nvcc) for torch cu128 builds: the Studio's own, else one installed with conda (once)."""
    import glob

    candidates = [os.environ.get('CUDA_HOME'), '/usr/local/cuda', *sorted(glob.glob('/usr/local/cuda-12*'), reverse=True),
                  str(WORK / 'cuda')]
    for home in candidates:
        if home and nvcc_major(home) == 12:
            return home
    conda = os.environ.get('CONDA_EXE') or shutil.which('conda') or shutil.which('mamba')
    if conda is None:
        for path in ('/opt/conda/bin/conda', str(Path.home() / 'miniconda3' / 'bin' / 'conda')):
            if Path(path).exists():
                conda = path
                break
    if conda is None:
        raise SystemExit('no CUDA 12 nvcc and no conda to install one')
    say('installing the CUDA 12.8 toolkit with conda (about 5-10 minutes, once)')
    run([conda, 'create', '-y', '-q', '-p', str(WORK / 'cuda'), '-c', 'nvidia/label/cuda-12.8.1', 'cuda-toolkit'])
    if nvcc_major(WORK / 'cuda') != 12:
        raise SystemExit('the conda CUDA toolkit has no working nvcc')
    return str(WORK / 'cuda')


def build_env(cuda_home, arch):
    env = dict(os.environ)
    include = [f'{cuda_home}/include', f'{cuda_home}/targets/x86_64-linux/include']
    libs = [f'{cuda_home}/lib64', f'{cuda_home}/lib', f'{cuda_home}/targets/x86_64-linux/lib']
    env.update({
        'CUDA_HOME': cuda_home, 'TORCH_CUDA_ARCH_LIST': arch, 'MAX_JOBS': str(max(2, min(8, os.cpu_count() or 4))),
        'PATH': f'{cuda_home}/bin:{VENV}/bin:{env["PATH"]}',
        'CPATH': ':'.join(include + [env.get('CPATH', '')]).rstrip(':'),
        'LIBRARY_PATH': ':'.join(libs + [env.get('LIBRARY_PATH', '')]).rstrip(':'),
        'CC': 'gcc', 'CXX': 'g++',
    })
    return env


def build_extensions(arch):
    marker = WORK / 'built.json'
    wanted = {'arch': arch, 'gsplat': GSPLAT, 'torch': TORCH[0]}
    surfel = REPO / 'submodules' / 'diff-surfel-anych'
    probe = (f'import sys; sys.path.insert(0, {str(surfel)!r}); import torch, diff_surfel_anych._C, simple_knn._C; '
             'from gsplat import csrc')
    if marker.exists() and json.loads(marker.read_text()) == wanted and \
            run([str(VPY), '-c', probe], check=False, capture=True).returncode == 0:
        return
    if shutil.which('g++') is None:
        say('installing the C++ compiler')
        as_root(['apt-get', 'update', '-q'])
        if as_root(['apt-get', 'install', '-y', '-q', 'build-essential']).returncode != 0 or shutil.which('g++') is None:
            raise SystemExit('no g++ and cannot install build-essential')
    cuda_home = cuda_toolkit()
    env = build_env(cuda_home, arch)
    say(f'building gsplat 1.5.3 for sm_{arch.replace(".", "")} with CUDA at {cuda_home} (about 10-20 minutes, once)')
    run([str(VPY), '-m', 'pip', 'install', '-q', '--no-build-isolation', '--no-deps', '--force-reinstall',
         '--no-binary', 'gsplat', GSPLAT], env=env, capture=True)
    say('building simple-knn')
    run([str(VPY), '-m', 'pip', 'install', '-q', '--no-build-isolation', '--no-deps', '--force-reinstall',
         str(REPO / 'submodules' / 'simple-knn')], env=env, capture=True)
    say('building diff-surfel-anych')
    shutil.rmtree(surfel / 'build', ignore_errors=True)
    run([str(VPY), 'setup.py', 'build_ext', '--inplace'], env=env, cwd=surfel, capture=True)
    run([str(VPY), '-c', probe], capture=True)
    marker.write_text(json.dumps(wanted))


VERIFY = r'''
import sys, torch
from pathlib import Path
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name(), 'sm_%d%d' % torch.cuda.get_device_capability(), 'torch', torch.__version__, flush=True)
import gaussian_renderer
import diff_surfel_anych
from diff_surfel_anych import GaussianRasterizer, render_reflected_rays
from simple_knn._C import distCUDA2
assert torch.isfinite(distCUDA2(torch.rand(32, 3, device='cuda'))).all()
import gsplat
from gsplat import csrc, rasterization
n = 256
means = torch.randn(n, 3, device='cuda') * 0.3 + torch.tensor([0.0, 0.0, 3.0], device='cuda')
colors = torch.rand(n, 3, device='cuda', requires_grad=True)
image, _, _ = rasterization(means, torch.nn.functional.normalize(torch.randn(n, 4, device='cuda'), dim=-1),
                            torch.full((n, 3), 0.05, device='cuda'), torch.full((n,), 0.5, device='cuda'), colors,
                            torch.eye(4, device='cuda')[None],
                            torch.tensor([[[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]]], device='cuda'), 64, 64, packed=False)
image.sum().backward()
assert torch.isfinite(image).all() and colors.grad.abs().sum() > 0
print('gsplat', gsplat.__version__, 'ready', flush=True)
import train, render, metrics
from lpipsPyTorch import lpips
x = torch.rand(1, 3, 64, 64, device='cuda')
print('lpips', float(lpips(x, x, net_type='vgg')), flush=True)
from scene.dataset_readers import readVigorSceneInfo
for scene in sys.argv[1:]:
    info = readVigorSceneInfo(scene, ignore_clean_images=True, init_points=32)
    assert info.train_cameras and info.test_cameras
    print('inputs ready:', scene, len(info.train_cameras), 'train /', len(info.test_cameras), 'test', flush=True)
'''

CHECKPOINTS = r'''
import json, os, shutil, sys
from pathlib import Path
from utils.checkpoint_utils import load_checkpoint
model, scene, resolution = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
identity = lambda p: Path(p).parts[-2:]
checkpoints = {phase: [p for p in (model / phase).glob('iteration_*.pth') if p.stem.removeprefix('iteration_').isdigit()]
               for phase in ('interface', 'reflection')}
for phase in checkpoints:
    if (model / phase / 'latest.pth').is_file():
        checkpoints[phase].append(model / phase / 'latest.pth')
if checkpoints['reflection'] and not checkpoints['interface']:
    raise SystemExit('Phase II checkpoint exists without its Phase I checkpoint.')
config = model / 'config.json'
if any(checkpoints.values()) and not config.is_file():
    raise SystemExit(f'checkpoints without the model config {config}')
if config.is_file():
    saved = json.loads(config.read_text())
    if saved.get('resolution') != resolution or identity(saved.get('source_path', '')) != identity(scene):
        raise SystemExit(f'the saved model uses other inputs or resolution: {config}')
for phase, label in (('interface', 'Phase I'), ('reflection', 'Phase II')):
    latest = model / phase / 'latest.pth'
    if not checkpoints[phase]:
        print(f'{label}: no checkpoint yet', flush=True)
        continue
    source = latest if latest.is_file() else max(checkpoints[phase], key=lambda p: int(p.stem.removeprefix('iteration_')))
    state = load_checkpoint(str(source))
    if source != latest:
        tmp = latest.with_name('latest.pth.resume.tmp')
        shutil.copyfile(source, tmp)
        os.replace(tmp, latest)
        print(f'{label}: restored latest.pth from {source.name}', flush=True)
    print(f'{label}: saved iteration {state["iteration"]}; train.py resumes or skips it', flush=True)
joint = model / 'joint' / 'training.jsonl'
if joint.is_file():
    lines = joint.read_text().strip().splitlines()
    print('joint stage: last logged iteration', json.loads(lines[-1]).get('iteration') if lines else None, flush=True)
'''


def train_env():
    env = dict(os.environ)
    env.update({'PYTHONUNBUFFERED': '1', 'PYTHONNOUSERSITE': '1', 'MPLBACKEND': 'Agg',
                'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'TORCH_HOME': str(RESULTS_ROOT / '.cache' / 'torch'),
                'PATH': f'{VENV}/bin:{env["PATH"]}'})
    env.pop('PYTHONPATH', None)
    return env


# ---------------------------------------------------------------- credits and the Studio itself
class Credits:
    """Balance read through the Lightning SDK of the Studio (no region block inside a Studio). Best effort."""

    def __init__(self):
        self.source, self.history = None, []
        values = self._all()
        positive = {k: v for k, v in values.items() if v is not None and v > 0}
        if positive:
            self.source = max(positive, key=positive.get)
            self.history.append((time.time(), positive[self.source]))
            say(f'credits: {positive[self.source]:.2f} ({self.source} balance); the run stops below {MIN_CREDITS}')
        else:
            say(f'credits: cannot read the balance ({values}); Lightning stops the Studio itself when it runs out '
                f'(at most {SYNC_MINUTES} minutes of work lost)')

    def _all(self):
        values = {}
        try:
            from lightning_sdk.lightning_cloud.rest_client import LightningClient

            client = LightningClient(retry=False)
        except Exception as error:
            return {'sdk': f'{type(error).__name__}'}
        project = os.environ.get('LIGHTNING_CLOUD_PROJECT_ID')
        calls = {'user': lambda: client.billing_service_get_user_balance().balance}
        if project:
            calls['teamspace'] = lambda: client.billing_service_get_project_balance(project_id=project).balance
        org = os.environ.get('LIGHTNING_ORG_ID')
        if org:
            calls['organization'] = lambda: client.billing_service_get_org_balance(org_id=org).balance
        for key, call in calls.items():
            try:
                value = call()
                values[key] = float(value) if value is not None else None
            except Exception:
                values[key] = None
        return values

    def read(self):
        if self.source is None:
            return None
        value = self._all().get(self.source)
        if isinstance(value, float):
            self.history.append((time.time(), value))
        return value if isinstance(value, float) else None

    def rate(self):
        """Credits per hour measured over this run."""
        if len(self.history) < 2 or self.history[-1][0] - self.history[0][0] < 1200:
            return None
        (t0, v0), (t1, v1) = self.history[0], self.history[-1]
        return max(0.0, (v0 - v1) / ((t1 - t0) / 3600))


def studio_call(action):
    try:
        from lightning_sdk import Studio

        studio = Studio()
        if action == 'no_sleep':
            studio.auto_sleep = False
            say('auto-sleep is off for this Studio (it runs until the job ends and stops it)')
        elif action == 'sleep':
            studio.auto_sleep = True
            say('auto-sleep is on again: an idle Studio goes to sleep by itself')
        elif action == 'stop':
            say('stopping the Studio (no more credits are used)')
            studio.stop()
        return True
    except Exception as error:
        say(f'could not {action.replace("_", " ")} through the Lightning SDK ({type(error).__name__}: {error})')
        if action == 'stop' and shutil.which('lightning'):
            return subprocess.run(['lightning', 'studio', 'stop'], check=False).returncode == 0
        return False


# ---------------------------------------------------------------- one scene
def scene_done_on_drive(model):
    out = rclone_out('lsf', f'{DRIVE_RESULTS}/{model}', '--max-depth', '1')
    return out is not None and 'results.json' in out.split()


def pull(model):
    if not (rclone_out('lsf', f'{DRIVE_RESULTS}/{model}', '--max-depth', '1') or '').strip():
        say(f'{model}: nothing on Drive yet, starting from scratch')
        return
    rclone('copy', f'{DRIVE_RESULTS}/{model}', str(RESULTS_LOCAL / model), '--update', '--transfers', '4',
           '--drive-chunk-size', '64M', *RCLONE_FILTERS, '--stats', '60s', '--stats-one-line', check=True)


def push(model, verify=False):
    ok = rclone('copy', str(RESULTS_LOCAL / model), f'{DRIVE_RESULTS}/{model}', '--update', '--transfers', '4',
                '--drive-chunk-size', '64M', '--retries', '5', *RCLONE_FILTERS, '--stats', '120s', '--stats-one-line')
    rclone('copy', str(LOGS_LOCAL), DRIVE_LOGS, '--update', '--transfers', '2', '--retries', '5', quiet=True)
    if verify:
        checked = rclone('check', str(RESULTS_LOCAL / model), f'{DRIVE_RESULTS}/{model}', '--one-way', '--size-only',
                         *RCLONE_FILTERS)
        say('DRIVE COPY VERIFIED' if checked else 'WARNING: the Drive copy differs from the Studio copy')
        return ok and checked
    return ok


def last_iterations(model):
    phases = {}
    for phase in ('interface', 'reflection', 'joint'):
        path = RESULTS_LOCAL / model / phase / 'training.jsonl'
        if path.is_file():
            lines = path.read_text().strip().splitlines()
            try:
                phases[phase] = json.loads(lines[-1]).get('iteration') if lines else None
            except ValueError:
                phases[phase] = None
    return phases


class Run:
    def __init__(self, credits):
        self.credits = credits
        self.process = None
        self.reason = None  # why training was stopped early: 'credits', 'stop', 'signal'

    def train_scene(self, name):
        source, model, resolution, scene_args, _ = SCENES[name]
        scene = DATA_ROOT / source
        pull(model)
        run([str(VPY), '-c', CHECKPOINTS, str(RESULTS_LOCAL / model), str(scene), str(resolution)], cwd=REPO, env=train_env())
        log = LOGS_LOCAL / f'train_lightning_{name}_{time.strftime("%Y%m%d_%H%M%S", time.gmtime())}.log'
        command = [str(VPY), '-u', 'train.py', '-s', str(scene), '-m', f'output/{model}', '-r', str(resolution),
                   '--checkpoint_interval', '1000', *shlex.split(scene_args)]
        say(f'=== {name}: {shlex.join(command)}\n    log: {log}')
        stop = threading.Event()
        watcher = threading.Thread(target=self.watch, args=(model, stop), daemon=True)
        watcher.start()
        returncode = None
        try:
            with open(log, 'w') as handle:
                self.process = subprocess.Popen(command, cwd=REPO, env=train_env(), stdout=handle, stderr=subprocess.STDOUT,
                                                start_new_session=True)
                returncode = self.process.wait()
        finally:
            stop.set()
            watcher.join(timeout=1800)
            self.process = None
            synced = push(model, verify=True)
        done = (RESULTS_LOCAL / model / 'results.json').is_file()
        say(f'=== {name}: train.py exit {returncode}, Drive synced {synced}, metrics {"yes" if done else "no"}, '
            f'last iterations {last_iterations(model)}')
        return done

    def watch(self, model, stop):
        """Every SYNC_MINUTES: push to Drive, progress line, credits; stops training on low credits or --stop."""
        last_push = time.time()
        while not stop.wait(30):
            if STOP_FILE.exists():
                STOP_FILE.unlink(missing_ok=True)
                self.halt('stop')
                continue
            if time.time() - last_push < SYNC_MINUTES * 60:
                continue
            last_push = time.time()
            try:
                push(model)
            except Exception as error:
                say(f'sync failed ({error}); retried in {SYNC_MINUTES} minutes')
            balance = self.credits.read()
            rate = self.credits.rate()
            line = f'progress {model}: {last_iterations(model)}'
            if balance is not None:
                line += f' | credits {balance:.2f}'
                if rate:
                    line += f' (using {rate:.2f}/h, about {balance / rate:.1f} h left)' if rate > 0 else ''
            say(line)
            if balance is not None and balance < MIN_CREDITS:
                say(f'credits below {MIN_CREDITS}: stopping training and pushing to Drive')
                self.halt('credits')

    def halt(self, reason):
        self.reason = self.reason or reason
        process = self.process
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGINT)
            for _ in range(120):
                if process.poll() is not None:
                    return
                time.sleep(1)
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def worker(args):
    """The whole run, detached from the terminal (started by `python lightning_AI.py`)."""
    PID_FILE.write_text(str(os.getpid()))
    stamp = time.strftime('%Y%m%d_%H%M%S', time.gmtime())
    try:
        say('VIGOR-GS on Lightning AI: continuing the Modal run')
        gpu = gpu_info()
        say(f'GPU {gpu}, RAM {memory_gb():.0f} GB, CPUs {os.cpu_count()}, free disk '
            f'{shutil.disk_usage(STUDIO_HOME).free / 2**30:.0f} GB')
        studio_call('no_sleep')
        setup_paths()
        install_rclone()
        check_drive()
        names = [n for n in (args.scenes.split(',') if args.scenes else ORDER)]
        pending = []
        for name in names:
            if scene_done_on_drive(SCENES[name][1]):
                say(f'{name}: finished on Drive (results.json), skipped')
            else:
                pending.append(name)
        if not pending:
            say('every scene is finished')
            return 0
        say('to run, in order: ' + ' -> '.join(pending))
        fetch_inputs(pending)
        python_env()
        arch = gpu[2] if gpu else '8.9'
        build_extensions(arch)
        say('checking the GPU, the extensions and the inputs')
        run([str(VPY), '-c', VERIFY, *[str(DATA_ROOT / SCENES[n][0]) for n in pending]], cwd=REPO, env=train_env())
        credits = Credits()
        runner = Run(credits)

        def on_signal(signum, _frame):
            runner.halt('signal')

        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
        results = {}
        for name in pending:
            results[name] = runner.train_scene(name)
            if runner.reason:
                break
        say('summary: ' + ', '.join(f'{n}: {"done" if ok else "not finished"}' for n, ok in results.items()))
        for name in results:
            path = RESULTS_LOCAL / SCENES[name][1] / 'results.json'
            if path.is_file():
                say(f'{name} results: {path.read_text().strip()}')
        if runner.reason == 'stop':
            studio_call('sleep')
            say('stopped by --stop; the Studio keeps running. `python lightning_AI.py` resumes.')
            return 0
        if args.keep_running:
            studio_call('sleep')
        else:
            shutil.copyfile(RUNNER_LOG, LOGS_LOCAL / f'lightning_runner_{stamp}.log')
            rclone('copy', str(LOGS_LOCAL), DRIVE_LOGS, '--update', quiet=True)
            if runner.reason == 'credits':
                say('out of credits: add credits, start the Studio and run `python lightning_AI.py` to resume')
            studio_call('stop')
        return 0
    except SystemExit as error:
        say(f'FAILED: {error}')
        try:
            shutil.copyfile(RUNNER_LOG, LOGS_LOCAL / f'lightning_runner_{stamp}.log')
            rclone('copy', str(LOGS_LOCAL), DRIVE_LOGS, '--update', quiet=True)
        except Exception:
            pass
        studio_call('sleep')  # an idle GPU Studio must not keep using credits
        say('the Studio is left running so you can read this; it goes to sleep by itself when idle, or stop it in '
            'the browser. Fix the problem and run `python lightning_AI.py` again.')
        return 1
    finally:
        PID_FILE.unlink(missing_ok=True)


def worker_alive():
    try:
        pid = int(PID_FILE.read_text())
        cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='ignore')
        return pid if '--worker' in cmdline else None
    except (OSError, ValueError):
        return None


def follow(pid):
    say(f'following {RUNNER_LOG} (Ctrl+C stops following; the run continues)')
    try:
        with open(RUNNER_LOG) as handle:
            size = RUNNER_LOG.stat().st_size
            if size > 20000:  # show only the end of a long log
                handle.seek(size - 20000)
                handle.readline()
            while True:
                line = handle.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    continue
                if pid is not None and not Path(f'/proc/{pid}').exists():
                    print('(the run has ended)')
                    return
                time.sleep(2)
    except KeyboardInterrupt:
        print('\n(stopped following; the run continues: python lightning_AI.py --status)')


def studio_start(args):
    pid = worker_alive()
    if pid:
        say(f'the run is already going (pid {pid})')
        return follow(pid)
    WORK.mkdir(parents=True, exist_ok=True)
    find_rclone_conf()
    gpu = gpu_info()
    if gpu is None:
        raise SystemExit('No GPU in this Studio: switch the machine to GPU L4 (top right of the Studio), then run '
                         '`python lightning_AI.py` again.')
    if gpu[1] < MIN_GPU_MIB and not args.allow_small_gpu:
        raise SystemExit(f'{gpu[0]} has {gpu[1]} MiB; Wayve Phase II peaks at about 16 GB, so use an L4 (24 GB) or '
                         'larger (or pass --allow_small_gpu).')
    say(f'starting on {gpu[0]} ({gpu[1]} MiB)')
    STOP_FILE.unlink(missing_ok=True)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker']
    if args.scenes:
        command += ['--scenes', args.scenes]
    if args.keep_running:
        command.append('--keep_running')
    with open(RUNNER_LOG, 'a') as log:
        log.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} start =====\n')
        log.flush()
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   cwd=str(WORK), start_new_session=True)
    time.sleep(2)
    follow(process.pid)


def studio_status():
    pid = worker_alive()
    print(f'run: {"going (pid %d)" % pid if pid else "not running"}')
    print(f'GPU: {gpu_info()}')
    credits = Credits()
    for name in ORDER:
        model = SCENES[name][1]
        local = RESULTS_LOCAL / model
        state = 'finished' if (local / 'results.json').is_file() else ('in progress' if local.is_dir() else 'not started here')
        print(f'{name:28s} {state:16s} {last_iterations(model) if local.is_dir() else ""}')
    if RUNNER_LOG.is_file():
        print('\nlast lines of the runner log:')
        print(''.join(RUNNER_LOG.read_text(errors='ignore').splitlines(True)[-15:]))
    logs = sorted(LOGS_LOCAL.glob('train_lightning_*.log'), key=lambda p: p.stat().st_mtime) if LOGS_LOCAL.is_dir() else []
    if logs:
        tail = logs[-1].read_bytes()[-3000:].decode(errors='ignore').replace('\r', '\n').strip().splitlines()
        print(f'last lines of {logs[-1].name}:')
        print('\n'.join(tail[-5:]))
    del credits


def studio_stop():
    pid = worker_alive()
    if not pid:
        print('no run is going')
        return
    STOP_FILE.write_text('stop')
    say('asked the run to stop: training ends, then the model folder is pushed to Drive')
    follow(pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument('--status', action='store_true', help='(Studio) progress, credits, last log lines')
    parser.add_argument('--stop', action='store_true', help='(Studio) stop training now and push to Drive')
    parser.add_argument('--scenes', default='', help=f'comma-separated, from {", ".join(ORDER)} (default: all unfinished)')
    parser.add_argument('--keep_running', action='store_true', help='(Studio) do not stop the Studio at the end')
    parser.add_argument('--allow_small_gpu', action='store_true', help=f'(Studio) allow a GPU under {MIN_GPU_MIB} MiB')
    parser.add_argument('--ignore_modal', action='store_true', help='(computer) do not check for a running Modal app')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    unknown = [s for s in args.scenes.split(',') if s and s not in SCENES]
    if unknown:
        raise SystemExit(f'unknown scene(s) {unknown}; choose from {", ".join(ORDER)}')
    if not in_studio():
        if args.status or args.stop or args.worker:
            raise SystemExit('--status and --stop work inside the Lightning Studio (Lightning blocks its API from here); '
                             'progress on Drive: rclone lsl gdrive:DACN_HK261/results/vigor_gs/logs')
        return local_prepare(args)
    if args.worker:
        os.environ['PATH'] = f'{WORK / "bin"}:{os.environ["PATH"]}'
        sys.exit(worker(args))
    os.environ['PATH'] = f'{WORK / "bin"}:{os.environ["PATH"]}'
    if args.status:
        return studio_status()
    if args.stop:
        return studio_stop()
    return studio_start(args)


if __name__ == '__main__':
    main()
