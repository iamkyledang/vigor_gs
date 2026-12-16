"""
VIGOR-GS main experiment on Kaggle (GPU T4 x2): continue the runs that the lab GPU, Modal and Colab left on Drive.

ON THIS COMPUTER (one command does everything):
    python run_kaggle.py              # upload the code if it changed, start the Kaggle session, follow it to the end
    python run_kaggle.py --status     # session state, last log lines, the progress of each scene on Drive
    python run_kaggle.py --logs       # follow the live log
    python run_kaggle.py --account NAME   # another stored Kaggle account (default: dangmauanhquan)
Run it again after a session ended unfinished: train.py skips finished steps and resumes interrupted ones from
their checkpoints (latest.pth, every 1000 iterations), exactly as on Modal and Colab.

What runs (the main experiment of modal_app.py / colab_l4.py, same model folders, same train.py command):
    GPU 0  WayveScene101 scene_001  -r 2  output/wayvescene101_scene_001_r2_v2
    GPU 1  3D-FRONT-T scene_1       -r 1  output/3dfrontt_scene_1_r1_v2
    VSGD 0758 (-r 1, output/vsgd_0758_r1_v2) is finished (results.json on Drive) and is skipped.
A scene whose results.json exists is skipped; the two GPUs work at the same time, one scene each. The training settings
are those of the earlier runs (nothing is capped for the T4): a stage that needs more than the T4's 15 GB stops with
an out-of-memory error, its progress stays on Drive, and this script says so at the end.

GOOGLE DRIVE (gdrive:DACN_HK261/results/vigor_gs/) - what this script reads and writes:
    writes  output/wayvescene101_scene_001_r2_v2/, output/3dfrontt_scene_1_r1_v2/   (pulled first; newer copy wins)
            logs/train_kaggle_<scene>_<time>.log
            kaggle_main/  (its code archive, manifest, session record, CUDA builds it had to make itself)
    reads   kaggle_inputs/data_wayve_scene_001.tar, kaggle_inputs/data_3dfront_scene_1.tar  (the scene inputs)
            kaggle_inputs/wheels/<python-torch-cuda-sm75>/  (CUDA builds made by the ablation run, if they match)
    never   ablations/ (the Kaggle ablation run), kaggle_inputs/code.tar.gz and manifest.json (its code),
            colab_inputs/, output/other/, output/vsgd_0758_r1_v2/
On Kaggle the code and the scenes are unpacked at the lab paths the saved model configs hold
(/user-data/Lighting_GS/vigor_gs_quan_dang, /user-data/Lighting_GS/vigor_gs_data), as Modal and Colab did.

KAGGLE ACCOUNTS: stored separately under ~/.kaggle/accounts/<username>/ (home/.kaggle/credentials.json, access_token
or kaggle.json), shared with exode_gs_dacn/run_kaggle.py. The kaggle CLI runs with HOME=<that folder>/home, so the
accounts never mix. Add or renew one: python run_kaggle.py --add_account <username> --oauth   (or --token)
The Kaggle notebook is <username>/vigor-gs-main; its rclone config is the PRIVATE dataset <username>/vigor-gs-main-rclone
(the [gdrive] section of this computer's rclone config: your Drive token; keep it private).
No time limit is set anywhere: the runs go until they end or Kaggle ends the session.
"""

import getpass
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
from pathlib import Path

RUN_CONFIG = None  # written into the kernel's copy of this file by the push

DRIVE_ROOT = 'gdrive:DACN_HK261/results/vigor_gs'
DRIVE_OUTPUT = f'{DRIVE_ROOT}/output'
DRIVE_LOGS = f'{DRIVE_ROOT}/logs'
DRIVE_MAIN = f'{DRIVE_ROOT}/kaggle_main'          # this script's own folder
DRIVE_SHARED_INPUTS = f'{DRIVE_ROOT}/kaggle_inputs'  # the ablation run's inputs: read only
CODE_ARCHIVE = 'vigor_gs_quan_dang.tar.gz'
# name -> (scene under vigor_gs_data, model folder under output/, resolution, data archive in kaggle_inputs/, GPU);
# folders, resolutions and train.py arguments identical to modal_app.SCENES and colab_l4.SCENES.
SCENES = {
    'wayvescene101_scene_001_v2': ('WayveScene101/scene_001', 'wayvescene101_scene_001_r2_v2', 2, 'data_wayve_scene_001.tar', 0),
    '3dfrontt_scene_1_v2': ('3D-FRONT-T/scene_1', '3dfrontt_scene_1_r1_v2', 1, 'data_3dfront_scene_1.tar', 1),
    'vsgd_0758_v2': ('VSGD/0758', 'vsgd_0758_r1_v2', 1, 'data_vsgd_0758.tar', 0),
}
TRAIN_ARGS = ['--checkpoint_interval', '1000', '--max_tile_entries', '2000000000']
WORKSPACE = Path('/user-data/Lighting_GS')  # the lab layout of the saved model configs
REPO = WORKSPACE / 'vigor_gs_quan_dang'
DATA = WORKSPACE / 'vigor_gs_data'
RESULTS = Path('/user-data/vigor_gs_results_kaggle')  # REPO/output links to RESULTS/output (as on Modal)
DEFAULT_ACCOUNT = 'dangmauanhquan'
ACCOUNTS = Path.home() / '.kaggle' / 'accounts'
KERNEL_SLUG, RCLONE_DATASET_SLUG = 'vigor-gs-main', 'vigor-gs-main-rclone'
ACCELERATOR = 'NvidiaTeslaT4'  # GPU T4 x2
# Only how often results are copied to Drive and a progress line is printed; nothing here limits how long anything runs.
PUSH_MINUTES, HEARTBEAT_MINUTES = 10, 10
RCLONE_VERSION, GSPLAT_VERSION = 'v1.68.2', '1.5.3'
# output/other/ holds earlier runs and is never pulled or pushed (as modal_app.RCLONE_FILTERS).
RCLONE_FILTERS = ['--exclude', '*.tmp', '--exclude', '*.resume.tmp', '--exclude', '*.partial', '--exclude', 'other/**']
CODE_SKIP_DIRS = {'output', '.conda', '.git', '__pycache__', '.cache', 'build', '.pytest_cache', '.tmp', 'report', 'assets', 'paper', 'dist'}
CODE_SKIP_SUFFIXES = ('.so', '.o', '.pyc', '.pth', '.pt', '.ply', '.mp4', '.zip', '.tar', '.gz', '.pdf')


def say(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def run(command, check=True, env=None, cwd=None, capture=False):
    result = subprocess.run(command, env=env, cwd=cwd, text=True, stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.STDOUT if capture else None)
    if check and result.returncode != 0:
        raise RuntimeError(f'command failed ({result.returncode}): {" ".join(map(str, command))}\n' + ((result.stdout or '')[-4000:] if capture else ''))
    return result


# ====================================================================== local: Kaggle accounts

def private_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def account_env(name):
    """Environment for the kaggle CLI as account `name` only: its own HOME, no KAGGLE_* variables from the shell."""
    folder = ACCOUNTS / name
    home = folder / 'home'
    if not ((home / '.kaggle' / 'credentials.json').exists() or (folder / 'access_token').exists() or (folder / 'kaggle.json').exists()):
        raise SystemExit(f'No stored Kaggle login for {name!r} in {folder}. Add it: python run_kaggle.py --add_account {name} --oauth')
    env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_')}
    private_dir(home)
    env['HOME'] = str(home)
    if (folder / 'access_token').exists():
        env['KAGGLE_API_TOKEN'] = str(folder / 'access_token')
    elif (folder / 'kaggle.json').exists():
        env['KAGGLE_CONFIG_DIR'] = str(folder)
    env['TMPDIR'] = str(private_dir(Path('/tmp') / f'kaggle-cli-{os.getuid()}-{name}'))  # the CLI refuses world-readable dirs
    return env


def add_account(name, mode, path=None):
    folder = private_dir(ACCOUNTS / name)
    private_dir(ACCOUNTS)
    if mode == 'oauth':
        home = private_dir(folder / 'home')
        private_dir(home / '.kaggle')
        env = {k: v for k, v in os.environ.items() if not k.startswith('KAGGLE_')}
        env['HOME'] = str(home)
        say(f'log in to Kaggle in the browser AS {name}')
        if subprocess.run(['kaggle', 'auth', 'login', '--force'], env=env).returncode != 0:
            raise SystemExit('The Kaggle login did not complete; run this command again.')
    elif mode == 'token':
        token = getpass.getpass(f'API token of {name} (hidden): ').strip()
        if not token:
            raise SystemExit('empty token')
        (folder / 'access_token').write_text(token + '\n')
    elif mode == 'kaggle_json':
        data = json.loads(Path(path).read_text())
        if data.get('username') != name:
            raise SystemExit(f'{path} belongs to {data.get("username")!r}, not {name!r}')
        (folder / 'kaggle.json').write_text(json.dumps(data))
    for item in folder.rglob('*'):
        item.chmod(0o700 if item.is_dir() else 0o600)
    check = kaggle(name, 'kernels', 'list', '--mine', '--page-size', '1', check=False).strip().splitlines()
    say(f'stored {name}; check: ' + (check[-1] if check else 'no output'))


def kaggle(account, *args, check=True):
    if shutil.which('kaggle') is None:
        raise SystemExit('The kaggle CLI is not installed: pip install --user kaggle')
    result = subprocess.run(['kaggle', *map(str, args)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=account_env(account))
    output = result.stdout or ''
    if result.returncode != 0 and ('Authentication required' in output or 'auth login' in output):
        raise SystemExit(f'The stored Kaggle login of {account} has expired or was revoked. Log in again:\n'
                         f'    python run_kaggle.py --add_account {account} --oauth\nthen run this command again.')
    if check and result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(map(str, args))} failed:\n{output[-2000:]}')
    return output


# ====================================================================== local: inputs on Drive

def code_included(relative, is_file):
    parts = Path(relative).parts
    if any(p in CODE_SKIP_DIRS or p.endswith('.egg-info') or p.startswith('output_local_') or p.startswith('build.before-') for p in parts):
        return False
    return not (is_file and relative.endswith(CODE_SKIP_SUFFIXES))


def code_fingerprint(repo):
    h = hashlib.sha256()
    for top, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if code_included(str((Path(top) / d).relative_to(repo)), False))
        for name in sorted(files):
            relative = str((Path(top) / name).relative_to(repo))
            if code_included(relative, True):
                st = (Path(top) / name).stat()
                h.update(f'{relative}|{st.st_size}|{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()


def upload_code():
    """This repo -> kaggle_main/vigor_gs_quan_dang.tar.gz (only when it changed); the scene inputs must already be on Drive."""
    repo = Path(__file__).resolve().parent
    fingerprint = code_fingerprint(repo)
    manifest = subprocess.run(['rclone', 'cat', f'{DRIVE_MAIN}/manifest.json'], text=True, capture_output=True)
    uploaded = json.loads(manifest.stdout).get('fingerprint') if manifest.returncode == 0 and manifest.stdout.strip() else None
    if uploaded == fingerprint:
        say('the code on Drive (kaggle_main/) is up to date')
    else:
        stage = repo.parent / 'colab_upload' / 'kaggle_main'
        stage.mkdir(parents=True, exist_ok=True)
        archive = stage / CODE_ARCHIVE

        def keep(info):
            parts = Path(info.name).parts
            relative = str(Path(*parts[1:])) if len(parts) > 1 else '.'
            return info if code_included(relative, info.isfile()) else None

        say(f'packing the code of {repo}')
        with tarfile.open(archive, 'w:gz') as tar:
            tar.add(repo, arcname=repo.name, filter=keep)
        names = set(tarfile.open(archive).getnames())
        for needed in ('train.py', 'train_joint.py', 'render.py', 'metrics.py', 'utils/checkpoint_utils.py', 'submodules/diff-surfel-anych/setup.py',
                       'submodules/simple-knn/setup.py', 'lpipsPyTorch/__init__.py'):
            if f'{repo.name}/{needed}' not in names:
                raise SystemExit(f'{needed} is missing from the code archive')
        say(f'uploading the code ({archive.stat().st_size / 2**20:.1f} MB) to {DRIVE_MAIN}/')
        run(['rclone', 'copyto', str(archive), f'{DRIVE_MAIN}/{CODE_ARCHIVE}'])
        commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
        (stage / 'manifest.json').write_text(json.dumps({'fingerprint': fingerprint, 'git_commit': commit, 'created': time.strftime('%Y-%m-%d %H:%M:%S %z')}, indent=2))
        run(['rclone', 'copyto', str(stage / 'manifest.json'), f'{DRIVE_MAIN}/manifest.json'])
    for name in sorted({entry[3] for entry in SCENES.values()}):
        if subprocess.run(['rclone', 'lsf', f'{DRIVE_SHARED_INPUTS}/{name}'], capture_output=True, text=True).stdout.strip() == '':
            raise SystemExit(f'{DRIVE_SHARED_INPUTS}/{name} is missing (the scene inputs are read from there)')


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


def ensure_rclone_dataset(account, stage):
    dataset = f'{account}/{RCLONE_DATASET_SLUG}'
    folder = private_dir(stage / 'rclone_dataset')
    conf = folder / 'rclone.conf'
    conf.write_text(gdrive_section())
    conf.chmod(0o600)
    (folder / 'dataset-metadata.json').write_text(json.dumps({'title': RCLONE_DATASET_SLUG, 'id': dataset, 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    status = kaggle(account, 'datasets', 'status', dataset, check=False).strip().lower()
    if 'ready' not in status and 'pending' not in status:
        say(f'creating the PRIVATE dataset {dataset} (your Drive token for the session)')
        kaggle(account, 'datasets', 'create', '-p', folder, '-q')
    else:
        kaggle(account, 'datasets', 'version', '-p', folder, '-m', 'rclone config', '-q')
    while 'ready' not in kaggle(account, 'datasets', 'status', dataset, check=False).lower():
        say(f'waiting for Kaggle to process {dataset}')
        time.sleep(15)
    return dataset


def kernel_id(account):
    return f'{account}/{KERNEL_SLUG}'


def kernel_state(account):
    output = kaggle(account, 'kernels', 'status', kernel_id(account), check=False).lower()
    for state in ('running', 'queued', 'complete', 'error', 'cancel'):
        if state in output:
            return state, output.strip()
    return None, output.strip()


def push(account):
    repo = Path(__file__).resolve().parent
    stage = private_dir(repo.parent / '.cache' / f'kaggle_main_push_{account}')
    state, _ = kernel_state(account)
    if state in ('running', 'queued'):
        say(f'a session is already {state}; following it instead of starting another')
        return
    upload_code()
    dataset = ensure_rclone_dataset(account, stage)
    folder = private_dir(stage / 'kernel')
    source = Path(__file__).read_text().replace('RUN_CONFIG = None  # written', f'RUN_CONFIG = {json.dumps({"account": account})}  # written', 1)
    (folder / 'run_kaggle.py').write_text(source)
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': kernel_id(account), 'title': KERNEL_SLUG, 'code_file': 'run_kaggle.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false', 'enable_internet': 'true',
        'dataset_sources': [dataset], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, indent=2))
    say(f'pushing {kernel_id(account)} (GPU T4 x2, internet on)')
    print(kaggle(account, 'kernels', 'push', '-p', folder, '--accelerator', ACCELERATOR).strip())
    say(f'started: https://www.kaggle.com/code/{kernel_id(account)}')


def drive_progress():
    """The last logged iteration of each phase of every main model, read from Drive."""
    for name, (_, model, *_rest) in SCENES.items():
        base = f'{DRIVE_OUTPUT}/{model}'
        if subprocess.run(['rclone', 'lsf', f'{base}/results.json'], capture_output=True, text=True).stdout.strip():
            say(f'{name}: finished (results.json)')
            continue
        phases = {}
        for phase in ('interface', 'reflection', 'joint'):
            log = subprocess.run(['rclone', 'cat', f'{base}/{phase}/training.jsonl'], capture_output=True, text=True).stdout.strip().splitlines()
            if log:
                phases[phase] = json.loads(log[-1]).get('iteration')
        say(f'{name}: last logged iterations {phases or "none yet"}')


def status(account):
    state, text = kernel_state(account)
    say(f'kernel {kernel_id(account)}: {text or "no run yet"}')
    logs = kaggle(account, 'kernels', 'logs', kernel_id(account), check=False).strip().splitlines()
    if logs:
        say('last log lines:\n    ' + '\n    '.join(logs[-25:]))
    drive_progress()
    return state


def follow(account):
    seen = 0
    while True:
        state, _ = kernel_state(account)
        lines = kaggle(account, 'kernels', 'logs', kernel_id(account), check=False).splitlines()
        for line in lines[seen:]:
            print('  | ' + line, flush=True)
        seen = max(seen, len(lines))
        if state in ('complete', 'error', 'cancel'):
            say(f'session ended: {state}')
            drive_progress()
            say('if a scene is unfinished, run `python run_kaggle.py` again to continue it')
            return
        time.sleep(120)


# ====================================================================== Kaggle: environment

def gpus():
    try:
        out = run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'], capture=True).stdout
    except (OSError, RuntimeError):
        return []
    return [(int(i), n.strip(), int(float(m))) for i, n, m in (line.split(',') for line in out.strip().splitlines())]


def lab_layout():
    """/user-data -> the largest scratch disk, so the lab paths of the saved configs exist with room to spare."""
    root = Path('/user-data')
    if not root.exists():
        candidates = []
        for base in ('/kaggle/tmp', '/kaggle/temp', '/tmp'):
            try:
                Path(base).mkdir(parents=True, exist_ok=True)
                candidates.append((shutil.disk_usage(base).free, base))
            except OSError:
                continue
        free, base = max(candidates)
        store = Path(base) / 'user-data'
        store.mkdir(parents=True, exist_ok=True)
        root.symlink_to(store, target_is_directory=True)
        say(f'/user-data -> {store} ({free / 2**30:.0f} GB free)')
    for folder in (WORKSPACE, DATA, RESULTS / 'output', RESULTS / 'logs'):
        folder.mkdir(parents=True, exist_ok=True)


def rclone_setup():
    if shutil.which('rclone') is None:
        bin_dir = Path('/user-data/bin')
        bin_dir.mkdir(parents=True, exist_ok=True)
        binary = bin_dir / 'rclone'
        if not binary.exists():
            name = f'rclone-{RCLONE_VERSION}-linux-amd64.zip'
            archive = bin_dir / 'rclone.zip'
            for url in (f'https://downloads.rclone.org/{RCLONE_VERSION}/{name}', f'https://github.com/rclone/rclone/releases/download/{RCLONE_VERSION}/{name}'):
                try:
                    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) vigor-gs-kaggle'})
                    with urllib.request.urlopen(request, timeout=120) as response, open(archive, 'wb') as target:
                        shutil.copyfileobj(response, target)
                    with zipfile.ZipFile(archive) as z, z.open(next(n for n in z.namelist() if n.endswith('/rclone'))) as src, open(binary, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
                    binary.chmod(0o755)
                    break
                except Exception as error:
                    say(f'rclone download from {url.split("/")[2]} failed: {error}')
            else:
                raise SystemExit('Cannot download rclone: the session needs internet (a phone-verified account).')
        os.environ['PATH'] = f'{bin_dir}:{os.environ["PATH"]}'
    found = sorted(Path('/kaggle/input').glob('**/rclone.conf')) if Path('/kaggle/input').is_dir() else []
    if not found:
        raise SystemExit('No rclone.conf: start the session from your computer with `python run_kaggle.py` (it attaches the private dataset).')
    path = Path('/root/.config/rclone/rclone.conf')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(found[0].read_text())
    path.chmod(0o600)
    os.environ['RCLONE_CONFIG'] = str(path)
    if run(['rclone', 'lsd', DRIVE_ROOT, '--max-depth', '1'], check=False, capture=True).returncode != 0:
        raise SystemExit(f'rclone cannot reach {DRIVE_ROOT}; if the token expired, run `rclone config reconnect gdrive:` on your computer and push again.')
    say('Google Drive reachable')


def rclone(*args):
    result = subprocess.run(['rclone', *args, '--retries', '5', '--low-level-retries', '10'], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        say(f'rclone {args[0]} returned {result.returncode}: ' + ' | '.join(l for l in result.stdout.splitlines()[-3:] if 'token' not in l.lower()))
    return result.returncode == 0


def extract(archive, target):
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(target, filter='data')
        except TypeError:
            tar.extractall(target)


def fetch_inputs(pending):
    """The code (kaggle_main/) and the scene inputs of the pending scenes (kaggle_inputs/, read only, size-checked)."""
    inputs = Path('/user-data/inputs')
    inputs.mkdir(parents=True, exist_ok=True)
    if not rclone('copyto', f'{DRIVE_MAIN}/{CODE_ARCHIVE}', str(inputs / CODE_ARCHIVE)):
        raise SystemExit(f'Cannot download {DRIVE_MAIN}/{CODE_ARCHIVE}; run `python run_kaggle.py` on your computer (it uploads it).')
    shutil.rmtree(REPO, ignore_errors=True)  # the code is replaced every session; results live in RESULTS
    extract(inputs / CODE_ARCHIVE, WORKSPACE)
    shared = json.loads(subprocess.run(['rclone', 'cat', f'{DRIVE_SHARED_INPUTS}/manifest.json'], capture_output=True, text=True).stdout or '{}').get('files', {})
    for name in pending:
        source, _, _, archive, _ = SCENES[name]
        if (DATA / source / 'colmap' / 'frames.json').exists():
            continue
        local = inputs / archive
        if not rclone('copyto', f'{DRIVE_SHARED_INPUTS}/{archive}', str(local)):
            raise SystemExit(f'Cannot download {DRIVE_SHARED_INPUTS}/{archive}')
        expected = shared.get(archive, {})
        if expected.get('bytes') and local.stat().st_size != expected['bytes']:
            raise SystemExit(f'{archive}: {local.stat().st_size} bytes, the manifest says {expected["bytes"]}; run again')
        if expected.get('sha256'):
            h = hashlib.sha256()
            with open(local, 'rb') as f:
                for block in iter(lambda: f.read(1 << 22), b''):
                    h.update(block)
            if h.hexdigest() != expected['sha256']:
                raise SystemExit(f'{archive}: checksum differs from {DRIVE_SHARED_INPUTS}/manifest.json; run again')
        say(f'extracting {archive}')
        extract(local, DATA)
        for part in ('images', 'sparse/0', 'frames.json', 'masks'):
            if not (DATA / source / 'colmap' / part).exists():
                raise SystemExit(f'{DATA / source}/colmap/{part} is missing after extraction')
    output = REPO / 'output'
    if output.is_symlink() or output.exists():
        if output.resolve() != (RESULTS / 'output').resolve():
            raise SystemExit(f'{output} exists and is not the results link')
    else:
        output.symlink_to(RESULTS / 'output', target_is_directory=True)


def build_env():
    env = dict(os.environ)
    cuda = env.get('CUDA_HOME') or ('/usr/local/cuda' if Path('/usr/local/cuda/bin/nvcc').exists() else None)
    if cuda is None and shutil.which('nvcc'):
        cuda = str(Path(shutil.which('nvcc')).resolve().parent.parent)
    if cuda is None:
        raise SystemExit('No CUDA compiler (nvcc): the session must use the GPU T4 x2 accelerator.')
    env.update(CUDA_HOME=cuda, PATH=f'{cuda}/bin:{env["PATH"]}', TORCH_CUDA_ARCH_LIST='7.5', MAX_JOBS=str(max(2, os.cpu_count() or 4)), FORCE_CUDA='1')
    return env


def pip_install(*packages, extra=()):
    run([sys.executable, '-m', 'pip', 'install', '-q', *extra, *packages])


def setup_environment():
    """Python packages, gsplat, simple-knn and the in-place diff-surfel-anych build for sm_75. Builds are reused from
    kaggle_inputs/wheels/<key>/ (made by the ablation run, read only) or kaggle_main/wheels/<key>/ (made here)."""
    import torch

    missing = []
    for module, package in (('plyfile', 'plyfile'), ('jaxtyping', 'jaxtyping<0.3'), ('rich', 'rich'), ('ninja', 'ninja'), ('cv2', 'opencv-python-headless'),
                            ('scipy', 'scipy'), ('matplotlib', 'matplotlib'), ('tqdm', 'tqdm'), ('PIL', 'pillow')):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        say(f'installing {", ".join(missing)}')
        pip_install(*missing)
    env = build_env()
    key = f'py{sys.version_info.major}{sys.version_info.minor}-torch{torch.__version__}-cu{torch.version.cuda}-sm75'.replace('+', '_')
    cache = Path('/user-data/wheels') / key
    cache.mkdir(parents=True, exist_ok=True)
    rclone('copy', f'{DRIVE_SHARED_INPUTS}/wheels/{key}', str(cache))  # read only
    rclone('copy', f'{DRIVE_MAIN}/wheels/{key}', str(cache))
    say(f'CUDA builds for {key}: {sorted(p.name for p in cache.iterdir()) or "none cached"}')
    built = []

    def ok(code):
        return run([sys.executable, '-c', code], check=False, capture=True, cwd=REPO).returncode == 0

    if not ok(f'from gsplat import csrc; import gsplat; assert gsplat.__version__ == "{GSPLAT_VERSION}"'):
        wheels = sorted(cache.glob(f'gsplat-{GSPLAT_VERSION}-*.whl'))
        if not wheels:
            say(f'building gsplat {GSPLAT_VERSION} for sm_75 (once; cached on Drive afterwards)')
            pip_install('setuptools<82', 'wheel', 'ninja')
            run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation', '--no-binary', 'gsplat', f'gsplat=={GSPLAT_VERSION}', '-w', str(cache)],
                env=env, capture=True)
            wheels = sorted(cache.glob(f'gsplat-{GSPLAT_VERSION}-*.whl'))
            built.append('gsplat')
        pip_install('jaxtyping<0.3', 'rich')
        pip_install(str(wheels[-1]), extra=('--no-deps', '--force-reinstall'))
    if not ok('import torch, simple_knn._C'):
        wheels = sorted(cache.glob('simple_knn-*.whl'))
        if not wheels:
            say('building simple-knn for sm_75')
            pip_install('setuptools<82', 'wheel')
            run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation', str(REPO / 'submodules' / 'simple-knn'), '-w', str(cache)], env=env, capture=True)
            wheels = sorted(cache.glob('simple_knn-*.whl'))
            built.append('simple_knn')
        pip_install(str(wheels[-1]), extra=('--no-deps', '--force-reinstall'))
    surfel = REPO / 'submodules' / 'diff-surfel-anych'
    probe = f'import sys; sys.path.insert(0, {str(surfel)!r}); import torch, diff_surfel_anych._C'
    if not ok(probe):
        cached = cache / 'diff_surfel_anych_so.tar'
        if cached.exists():
            extract(cached, surfel / 'diff_surfel_anych')
        if not ok(probe):
            say('building diff-surfel-anych in place for sm_75')
            shutil.rmtree(surfel / 'build', ignore_errors=True)
            run([sys.executable, 'setup.py', 'build_ext', '--inplace'], env=env, cwd=surfel, capture=True)
            with tarfile.open(cached, 'w') as tar:
                for so in (surfel / 'diff_surfel_anych').glob('*.so'):
                    tar.add(so, arcname=so.name)
            built.append('diff_surfel_anych')
        run([sys.executable, '-c', probe], capture=True, cwd=REPO)
    if built:  # only this script's own cache folder is written
        rclone('copy', str(cache), f'{DRIVE_MAIN}/wheels/{key}', '--include', '*.whl', '--include', '*.tar')
    verify = r'''
import sys, torch
assert torch.cuda.is_available(), 'CUDA unavailable'
import gaussian_renderer, diff_surfel_anych, simple_knn._C
from diff_surfel_anych import GaussianRasterizer, render_reflected_rays
from gsplat import csrc, rasterization
import train, render, metrics
from utils.checkpoint_utils import load_checkpoint
from lpipsPyTorch import LPIPS
LPIPS(net_type="vgg")  # downloads the VGG and LPIPS weights once
print("environment ok:", torch.__version__, torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
'''
    result = run([sys.executable, '-c', verify], check=False, capture=True, cwd=REPO, env=dict(os.environ, TORCH_HOME='/user-data/torch'))
    if result.returncode != 0:
        raise SystemExit('The environment check failed:\n' + result.stdout[-3000:])
    say(result.stdout.strip().splitlines()[-1])


# The checkpoint check of modal_app._checkpoint_status / colab_l4.CHECKPOINTS: the saved model must use the same scene
# and resolution; latest.pth is restored from the newest iteration_*.pth when it is missing.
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
'''


def pull(model):
    """Drive -> this session for one model folder; the newer copy of a file wins (as modal_app._pull)."""
    exists = subprocess.run(['rclone', 'lsf', f'{DRIVE_OUTPUT}/{model}', '--max-depth', '1'], capture_output=True, text=True)
    if exists.returncode != 0 or not exists.stdout.strip():
        say(f'{model}: no results on Drive yet, starting from scratch')
        return
    say(f'{model}: pulling from Drive')
    if not rclone('copy', f'{DRIVE_OUTPUT}/{model}', str(RESULTS / 'output' / model), '--update', '--transfers', '4', '--drive-chunk-size', '64M', *RCLONE_FILTERS):
        raise SystemExit(f'Cannot pull {DRIVE_OUTPUT}/{model}; nothing was changed on Drive')


def push_model(model, verify=False):
    """This session -> Drive for one model folder and the logs (as modal_app._push); never deletes on Drive."""
    ok = rclone('copy', str(RESULTS / 'output' / model), f'{DRIVE_OUTPUT}/{model}', '--update', '--transfers', '4', '--drive-chunk-size', '64M', *RCLONE_FILTERS)
    rclone('copy', str(RESULTS / 'logs'), DRIVE_LOGS, '--update', '--include', 'train_kaggle_*.log')
    if verify:
        same = rclone('check', str(RESULTS / 'output' / model), f'{DRIVE_OUTPUT}/{model}', '--one-way', '--size-only', *RCLONE_FILTERS)
        say(f'{model}: ' + ('Drive copy verified' if same else 'WARNING: the Drive copy differs (see above); the next session pushes again'))
        return ok and same
    return ok


def finished(model):
    return (RESULTS / 'output' / model / 'results.json').is_file()


def kaggle_main():
    started = time.time()
    say('VIGOR-GS main experiment on Kaggle (continues the runs of the lab GPU, Modal and Colab)')
    devices = gpus()
    if not devices:
        raise SystemExit('No GPU: the session needs the GPU T4 x2 accelerator.')
    for index, name, memory in devices:
        say(f'GPU {index}: {name}, {memory} MiB')
    lab_layout()
    rclone_setup()
    pending = []
    for name, (_, model, *_rest) in SCENES.items():
        if subprocess.run(['rclone', 'lsf', f'{DRIVE_OUTPUT}/{model}/results.json'], capture_output=True, text=True).stdout.strip():
            say(f'{name}: finished (results.json on Drive), skipped')
        else:
            pending.append(name)
    if not pending:
        say('every scene is finished')
        return
    sessions_path = RESULTS / 'kaggle_sessions.json'
    rclone('copyto', f'{DRIVE_MAIN}/kaggle_sessions.json', str(sessions_path))
    sessions = json.loads(sessions_path.read_text()) if sessions_path.exists() else {'sessions': []}
    sessions['sessions'].append({'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'gpus': [n for _, n, _ in devices], 'scenes': pending})
    fetch_inputs(pending)
    setup_environment()
    for name in pending:
        pull(SCENES[name][1])
        source, model, resolution, *_ = SCENES[name]
        result = run([sys.executable, '-c', CHECKPOINTS, str(RESULTS / 'output' / model), str(DATA / source), str(resolution)], check=False, capture=True, cwd=REPO)
        say(f'{name} checkpoints:\n    ' + '\n    '.join(result.stdout.strip().splitlines()))
        if result.returncode != 0:
            raise SystemExit(f'{name}: the checkpoint check failed; nothing was run')

    # One scene per GPU; with one GPU, the scenes run one after another.
    queues = {}
    for name in pending:
        device = SCENES[name][4] if len(devices) >= 2 else devices[0][0]
        queues.setdefault(device if device in [i for i, _, _ in devices] else devices[0][0], []).append(name)
    processes = []
    for device, names in queues.items():
        commands = []
        for name in names:
            source, model, resolution, *_ = SCENES[name]
            log = RESULTS / 'logs' / f'train_kaggle_{name}_{time.strftime("%Y%m%d_%H%M%S", time.gmtime())}.log'
            command = [sys.executable, '-u', 'train.py', '-s', str(DATA / source), '-m', f'output/{model}', '-r', str(resolution), *TRAIN_ARGS]
            commands.append(f'echo "=== {name}: {shlex.join(command)}" > {log}; {shlex.join(command)} >> {log} 2>&1; echo "exit $?" >> {log}')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONUNBUFFERED='1', MPLBACKEND='Agg', OMP_NUM_THREADS='4', TORCH_HOME='/user-data/torch',
                   PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
        processes.append((device, names, subprocess.Popen(['bash', '-c', '; '.join(commands)], cwd=REPO, env=env, start_new_session=True)))
        say(f'GPU {device}: {" -> ".join(names)}')

    stop = threading.Event()
    lock = threading.Lock()

    def periodic_push():
        while not stop.wait(PUSH_MINUTES * 60):
            with lock:
                for name in pending:
                    push_model(SCENES[name][1])

    pusher = threading.Thread(target=periodic_push, daemon=True)
    pusher.start()
    last_beat = 0.0
    try:
        while any(p.poll() is None for _, _, p in processes):
            if time.time() - last_beat > HEARTBEAT_MINUTES * 60:
                last_beat = time.time()
                for name in pending:
                    logs = sorted((RESULTS / 'logs').glob(f'train_kaggle_{name}_*.log'), key=lambda f: f.stat().st_mtime)
                    tail = logs[-1].read_text(errors='replace').replace('\r', '\n').strip().splitlines()[-1:] if logs else []
                    say(f'{name}: {"finished" if finished(SCENES[name][1]) else "running"} | {tail[0][-170:] if tail else ""}')
            time.sleep(30)
    finally:
        for _, _, p in processes:  # only when this script itself is interrupted
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        stop.set()
        with lock:
            for name in pending:
                push_model(SCENES[name][1], verify=True)
        sessions['sessions'][-1].update(ended=time.strftime('%Y-%m-%d %H:%M:%S'), hours_used=round((time.time() - started) / 3600, 2),
                                        finished=[n for n in pending if finished(SCENES[n][1])])
        sessions_path.write_text(json.dumps(sessions, indent=2))
        rclone('copyto', str(sessions_path), f'{DRIVE_MAIN}/kaggle_sessions.json')
    for name in pending:
        model = SCENES[name][1]
        if finished(model):
            say(f'{name}: FINISHED, results in {DRIVE_OUTPUT}/{model}/results.json')
            continue
        logs = sorted((RESULTS / 'logs').glob(f'train_kaggle_{name}_*.log'), key=lambda f: f.stat().st_mtime)
        text = logs[-1].read_text(errors='replace') if logs else ''
        if 'OutOfMemoryError' in text or 'CUDA out of memory' in text:
            say(f'{name}: stopped, OUT OF GPU MEMORY on the T4 (15 GB); its progress is on Drive. That stage needs a larger GPU '
                '(the L4 of setup.sh / colab_l4.py continues from the same checkpoints).')
        else:
            say(f'{name}: unfinished; last lines:\n    ' + '\n    '.join(text.strip().splitlines()[-8:]))
    say('run `python run_kaggle.py` on your computer again to continue anything unfinished')


# ====================================================================== entry point

def main():
    from argparse import ArgumentParser

    if os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or Path('/kaggle/input').is_dir():  # inside a Kaggle session
        return kaggle_main()
    parser = ArgumentParser(description='VIGOR-GS main experiment on Kaggle (GPU T4 x2)')
    parser.add_argument('--account', default=DEFAULT_ACCOUNT)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--logs', action='store_true')
    parser.add_argument('--no_follow', action='store_true')
    parser.add_argument('--add_account', metavar='USERNAME')
    parser.add_argument('--oauth', action='store_true')
    parser.add_argument('--token', action='store_true')
    parser.add_argument('--kaggle_json', metavar='PATH')
    args = parser.parse_args()
    if args.add_account:
        mode = 'oauth' if args.oauth else 'token' if args.token else 'kaggle_json' if args.kaggle_json else None
        if mode is None:
            parser.error('--add_account needs --oauth, --token or --kaggle_json PATH')
        return add_account(args.add_account, mode, args.kaggle_json)
    if args.status:
        return status(args.account)
    if args.logs:
        return os.execvpe('kaggle', ['kaggle', 'kernels', 'logs', '-f', kernel_id(args.account)], account_env(args.account))
    for tool in ('kaggle', 'rclone'):
        if shutil.which(tool) is None:
            raise SystemExit(f'Missing command: {tool}')
    account_env(args.account)
    push(args.account)
    if not args.no_follow:
        follow(args.account)


if __name__ == '__main__':
    main()
