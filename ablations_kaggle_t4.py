"""
VIGOR-GS ablations on Kaggle (GPU T4 x2), all in one: setup, both GPUs in parallel, resume across sessions, results
on Google Drive in DACN_HK261/results/vigor_gs/ablations/.

What it runs: ablations.py --profile kaggle_t4, i.e. `full` and the four ablations (no_virtual_camera, fixed_f0,
no_reflection_field, no_factorization) on VSGD 0758 (-r 1), WayveScene101 scene_001 (-r 2) and 3D-FRONT-T scene_1
(-r 1), Phase I 16k / Phase II 4k iterations, then the joint stage (0.3 x Phase II) for every variant, plus no_joint
(the Phase II model of full). 18 jobs, scheduled on the two T4s as they become free. (The first 15 jobs ran before the
joint stage was added; their Phase II results are kept and only the joint stage is left.)

Budget (estimates, see ablations.PROFILES['kaggle_t4']['time_model']): about 37 GPU-hours, i.e. about 19-20 hours of
session time on two T4s, in two Kaggle sessions (Kaggle stops a session after 12 hours). The script never uses more
than QUOTA_HOURS (30) in total: it keeps the session hours it used in kaggle_sessions.json on Drive and stops early
when the next session would cross the quota. Unfinished jobs resume from their last checkpoint (every 500 iterations)
in the next session.

EVERYTHING FROM THIS COMPUTER (kaggle CLI; the only browser step is the one-time login)
    cd /mnt/passport/Lighting_GS/vigor_gs_quan_dang && source setup_local.sh --env && set +euo pipefail
    kaggle auth login                              # once: approve in the browser
    python ablations_kaggle_t4.py --kaggle_push    # start a session (GPU T4 x2, internet on), uploads what changed
    python ablations_kaggle_t4.py --kaggle_status  # kernel state, quota, jobs finished, last log lines
    python ablations_kaggle_t4.py --kaggle_logs    # follow the live log (Ctrl+C stops following, not the run)
  Run --kaggle_push again whenever a session has ended, until --kaggle_status says all 15 jobs are finished
  (about 2 sessions; the script itself stops before QUOTA_HOURS). --kaggle_push:
    - uploads the code and the three scenes to gdrive:DACN_HK261/results/vigor_gs/kaggle_inputs/ when they changed
      (also by hand: --upload_bundle);
    - keeps the [gdrive] section of your rclone config in a PRIVATE Kaggle dataset <user>/vigor-gs-rclone, which the
      kernel reads (Kaggle secrets cannot be set from the command line); it holds your Drive token, keep it private;
      --refresh_rclone updates it after `rclone config reconnect gdrive:`;
    - refuses to start while a session is still running.

Results on Drive, pushed every 15 minutes:
    DACN_HK261/results/vigor_gs/ablations/ablations_report.md   (written at the end of each session)
    DACN_HK261/results/vigor_gs/ablations/runs/<scene>/<variant>/  (models, test renders, metrics)
    DACN_HK261/results/vigor_gs/ablations/logs/, kaggle_sessions.json (session hours used)

(By hand in the web UI instead: a notebook with GPU T4 x2 and internet on, a secret RCLONE_CONF with the rclone config
text, this file in the first cell, "Save & Run All (Commit)".)
"""

import json
import os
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

DRIVE = os.environ.get('VIGOR_DRIVE', 'gdrive:DACN_HK261/results/vigor_gs')  # an override is for local tests only
LOCAL_TEST = os.environ.get('VIGOR_LOCAL_TEST') == '1'  # tests on this computer: no secret, profile 'smoke', VIGOR_HOME
PROFILE = 'smoke' if LOCAL_TEST else 'kaggle_t4'
DRIVE_ABLATIONS = f'{DRIVE}/ablations'
DRIVE_INPUTS = f'{DRIVE}/kaggle_inputs'
SESSION_HOURS = float(os.environ.get('VIGOR_SESSION_HOURS', 11.3))  # Kaggle stops a session at 12 h; the rest is for the final push
QUOTA_HOURS = float(os.environ.get('VIGOR_QUOTA_HOURS', 30.0))  # the weekly GPU quota; never planned past QUOTA_HOURS - QUOTA_MARGIN
QUOTA_MARGIN = 0.5
SESSION_OVERHEAD_HOURS = 0.1  # Kaggle counts the kernel start and the end of a session too
PUSH_MINUTES = 15
HEARTBEAT_MINUTES = 10
MIN_FREE_RAM_GB = 9  # do not start a second job below this much available host RAM
RCLONE_VERSION = 'v1.68.2'
GSPLAT_VERSION = '1.5.3'
SCENES = tuple(os.environ.get('VIGOR_SCENES', 'vsgd,wayve,3dfront').split(','))
DATA_SOURCES = {  # scene: (folder under vigor_gs_data, archive name)
    'vsgd': ('VSGD/0758', 'data_vsgd_0758.tar'),
    'wayve': ('WayveScene101/scene_001', 'data_wayve_scene_001.tar'),
    '3dfront': ('3D-FRONT-T/scene_1', 'data_3dfront_scene_1.tar'),
}
CODE_ARCHIVE = 'code.tar.gz'
KAGGLE_USER = os.environ.get('KAGGLE_USER', 'dangmauanhquan')
KERNEL = f'{KAGGLE_USER}/vigor-gs-ablations'
RCLONE_DATASET = f'{KAGGLE_USER}/vigor-gs-rclone'
ACCELERATOR = 'NvidiaTeslaT4'  # GPU T4 x2
KERNEL_TIMEOUT = int(11.9 * 3600)  # Kaggle's own cap is 12 h; the script stops itself after SESSION_HOURS
CODE_SKIP_DIRS = {'output', '.conda', '.git', '__pycache__', '.cache', 'build', '.pytest_cache', '.ipynb_checkpoints', 'dist',
                  'report', 'assets'}  # report/ and assets/ hold the thesis and figures, not code
CODE_SKIP_SUFFIXES = ('.so', '.o', '.pth', '.pt', '.ply', '.mp4', '.pdf', '.zip', '.tar', '.gz', '.pyc', '.png', '.jpg', '.jpeg')
RCLONE_FILTERS = ['--exclude', '*.tmp', '--exclude', '*.copying/**', '--exclude', '*.copying', '--exclude', '*.lock',
                  '--exclude', '.lock-*']


def say(message):
    print(f'[{time.strftime("%H:%M:%S")}] {message}', flush=True)


def run(command, check=True, env=None, cwd=None, capture=False, timeout=None):
    result = subprocess.run(command, env=env, cwd=cwd, text=True, timeout=timeout,
                            stdout=subprocess.PIPE if capture else None, stderr=subprocess.STDOUT if capture else None)
    if check and result.returncode != 0:
        tail = (result.stdout or '')[-3000:] if capture else ''
        raise RuntimeError(f'command failed ({result.returncode}): {" ".join(map(str, command))}\n{tail}')
    return result


# ====================================================================== local: pack and upload the inputs

def code_included(name, is_file):
    parts = Path(name).parts
    if any(p in CODE_SKIP_DIRS or p.endswith('.egg-info') for p in parts):
        return False
    return not (is_file and name.endswith(CODE_SKIP_SUFFIXES))


def inputs_fingerprint(repo, data):
    """Paths, sizes and modification times of everything the bundle holds: a change means a new upload."""
    import hashlib

    h = hashlib.sha256()
    for top, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in CODE_SKIP_DIRS and not d.endswith('.egg-info'))
        for name in sorted(files):
            path = Path(top) / name
            relative = 'repo/' + str(path.relative_to(repo))
            if code_included(relative, True):
                st = path.stat()
                h.update(f'{relative}|{st.st_size}|{st.st_mtime_ns}\n'.encode())
    for folder, _ in DATA_SOURCES.values():
        for top, dirs, files in os.walk(data / folder / 'colmap'):
            dirs[:] = sorted(d for d in dirs if d != 'clean_image')
            for name in sorted(files):
                st = (Path(top) / name).stat()
                h.update(f'{top}/{name}|{st.st_size}|{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()


def upload_bundle():
    """On this computer: pack the code and the three scenes, upload them to DRIVE_INPUTS (rclone remote `gdrive`)."""
    import hashlib

    repo = Path(__file__).resolve().parent
    data = repo.parent / 'vigor_gs_data'
    stage = repo.parent / '.cache' / 'kaggle_bundle'  # / is nearly full on this computer; the repo disk is not
    stage.mkdir(parents=True, exist_ok=True)
    def code_filter(info):
        return info if code_included(info.name, info.isfile()) else None

    code = stage / CODE_ARCHIVE
    say(f'packing the code of {repo}')
    with tarfile.open(code, 'w:gz') as archive:
        archive.add(repo, arcname='repo', filter=code_filter)
    names = tarfile.open(code).getnames()
    for needed in ('repo/ablations.py', 'repo/hypothesis_common.py', 'repo/train_no_reflection_field.py', 'repo/train.py',
                   'repo/submodules/diff-surfel-anych/setup.py', 'repo/submodules/simple-knn/setup.py', 'repo/lpipsPyTorch/__init__.py'):
        if needed not in names:
            raise SystemExit(f'{needed} is missing from the code bundle')

    def data_filter(info):
        parts = Path(info.name).parts
        if 'clean_image' in parts:  # Step 4 models never read reflection-removed images
            return None
        return info

    archives = {CODE_ARCHIVE: code}
    for scene, (folder, name) in DATA_SOURCES.items():
        source = data / folder
        if not (source / 'colmap' / 'frames.json').exists():
            raise SystemExit(f'{source} has no colmap/frames.json')
        target = stage / name
        say(f'packing {source}')
        with tarfile.open(target, 'w') as archive:
            archive.add(source / 'colmap', arcname=f'{folder}/colmap', filter=data_filter)
            for extra in ('frames.csv', 'preprocess.json', 'preprocess_3D_FRONT_T.json'):
                if (source / extra).exists():
                    archive.add(source / extra, arcname=f'{folder}/{extra}')
        archives[name] = target

    def digest(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
        return h.hexdigest()

    commit = subprocess.run(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    manifest = {'created': time.strftime('%Y-%m-%d %H:%M:%S %z'), 'git_commit': commit, 'fingerprint': inputs_fingerprint(repo, data),
                'files': {name: {'bytes': path.stat().st_size, 'sha256': digest(path)} for name, path in archives.items()}}
    (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    for name, info in manifest['files'].items():
        say(f'  {name}: {info["bytes"] / 2**20:.0f} MB')
    say(f'uploading to {DRIVE_INPUTS}')
    run(['rclone', 'copy', str(stage), DRIVE_INPUTS, '--include', CODE_ARCHIVE, '--include', 'data_*.tar', '--include', 'manifest.json',
         '--transfers', '4', '--stats-one-line', '--stats', '30s'])
    run(['rclone', 'check', str(stage), DRIVE_INPUTS, '--one-way', '--include', CODE_ARCHIVE, '--include', 'data_*.tar',
         '--include', 'manifest.json'])
    say('bundle uploaded and verified')


# ====================================================================== local: control the Kaggle runs

def kaggle_env():
    """
    The kaggle CLI refuses an upload-state folder that other users can read. setup_local.sh points TMPDIR at the NTFS
    disk, where every file shows mode 777, so the CLI gets a private folder on /tmp (its uploads are a few KB).
    """
    private = Path('/tmp') / f'kaggle-cli-{os.getuid()}'
    private.mkdir(mode=0o700, exist_ok=True)
    private.chmod(0o700)
    return dict(os.environ, TMPDIR=str(private))


def kaggle(*args, check=True):
    if shutil.which('kaggle') is None:
        raise SystemExit('The kaggle CLI is not installed: pip install --user kaggle')
    result = subprocess.run(['kaggle', *map(str, args)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=kaggle_env())
    output = result.stdout or ''
    if 'Authentication required' in output or 'kaggle auth login' in output and result.returncode != 0:
        raise SystemExit('Not logged in to Kaggle: run `kaggle auth login` once (approve in the browser), then this command again.')
    if check and result.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(map(str, args))} failed:\n{output[-2000:]}')
    return output


def gdrive_section():
    """The [gdrive] section of this computer's rclone config (nothing else goes to Kaggle)."""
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
    """The private dataset RCLONE_DATASET with rclone.conf ([gdrive] only); created once, updated with refresh."""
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
    for _ in range(60):  # a new dataset takes a minute to process
        if 'ready' in kaggle('datasets', 'status', RCLONE_DATASET, check=False).lower():
            return
        time.sleep(10)
    raise SystemExit(f'{RCLONE_DATASET} is not ready after 10 minutes; run --kaggle_push again later')


def kernel_state():
    output = kaggle('kernels', 'status', KERNEL, check=False).lower()
    for state in ('running', 'queued', 'complete', 'error', 'cancel'):
        if state in output:
            return state, output.strip()
    return None, output.strip()


def kaggle_push(refresh_rclone=False):
    repo = Path(__file__).resolve().parent
    stage = repo.parent / '.cache' / 'kaggle_push'
    state, text = kernel_state()
    if state in ('running', 'queued'):
        raise SystemExit(f'A session is still {state} ({KERNEL}); wait for it to end (--kaggle_status), then push again.')
    manifest = subprocess.run(['rclone', 'cat', f'{DRIVE_INPUTS}/manifest.json'], text=True, capture_output=True)
    uploaded = json.loads(manifest.stdout).get('fingerprint') if manifest.returncode == 0 and manifest.stdout.strip() else None
    if uploaded != inputs_fingerprint(repo, repo.parent / 'vigor_gs_data'):
        say('the code or the scenes changed since the last upload: uploading the bundle')
        upload_bundle()
    else:
        say('the bundle on Drive is up to date')
    ensure_rclone_dataset(stage, refresh_rclone)
    folder = stage / 'kernel'
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__).resolve(), folder / 'ablations_kaggle_t4.py')
    (folder / 'kernel-metadata.json').write_text(json.dumps({
        'id': KERNEL, 'title': KERNEL.split('/')[1], 'code_file': 'ablations_kaggle_t4.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': 'true', 'enable_gpu': 'true', 'enable_tpu': 'false', 'enable_internet': 'true',
        'dataset_sources': [RCLONE_DATASET], 'competition_sources': [], 'kernel_sources': [], 'model_sources': []}, indent=2))
    say(f'pushing {KERNEL} (GPU T4 x2, internet on, at most {KERNEL_TIMEOUT / 3600:.1f} h)')
    print(kaggle('kernels', 'push', '-p', folder, '--accelerator', ACCELERATOR, '-t', KERNEL_TIMEOUT).strip())
    say(f'started. Follow it with --kaggle_logs or --kaggle_status; https://www.kaggle.com/code/{KERNEL}')


def kaggle_status():
    state, text = kernel_state()
    say(f'kernel {KERNEL}: {text or "no run yet"}')
    quota = kaggle('quota', check=False).strip()
    if quota:
        say('Kaggle quota:\n' + quota)
    sessions = subprocess.run(['rclone', 'cat', f'{DRIVE_ABLATIONS}/kaggle_sessions.json'], text=True, capture_output=True)
    if sessions.returncode == 0 and sessions.stdout.strip():
        data = json.loads(sessions.stdout)
        last = data['sessions'][-1]
        say(f'{len(data["sessions"])} session(s), {data.get("total_hours", 0):.1f} of {QUOTA_HOURS:.0f} h used; '
            f'{len(last.get("finished_jobs", []))}/15 jobs finished: {", ".join(last.get("finished_jobs", [])) or "none"}')
    else:
        say('no session record on Drive yet')
    logs = kaggle('kernels', 'logs', KERNEL, check=False).strip().splitlines()
    if logs:
        say('last log lines:\n    ' + '\n    '.join(logs[-25:]))


def kaggle_logs():
    os.execvpe('kaggle', ['kaggle', 'kernels', 'logs', '-f', KERNEL], kaggle_env())


# ====================================================================== Kaggle: environment

def gpus():
    try:
        out = run(['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'], capture=True).stdout
    except (OSError, RuntimeError):
        return []
    rows = []
    for line in out.strip().splitlines():
        index, name, memory = [x.strip() for x in line.split(',')]
        rows.append((int(index), name, int(float(memory))))
    return rows


def free_ram_gb():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return 99.0


def choose_home():
    """
    A stable folder for everything (configs saved by train.py hold absolute paths, so every session must see the same
    ones): /kaggle/vigor, a link to the largest writable scratch disk.
    """
    canonical = Path('/kaggle/vigor')
    if canonical.exists():
        return canonical
    candidates = []
    for base in ('/kaggle/tmp', '/kaggle/temp', '/tmp', '/root'):
        try:
            Path(base).mkdir(parents=True, exist_ok=True)
            probe = Path(base) / '.vigor_probe'
            probe.write_text('x')
            probe.unlink()
            candidates.append((shutil.disk_usage(base).free, base))
        except OSError:
            continue
    if not candidates:
        raise SystemExit('No writable scratch disk found')
    free, base = max(candidates)
    store = Path(base) / 'vigor_store'
    store.mkdir(parents=True, exist_ok=True)
    say(f'scratch disk {base}: {free / 2**30:.0f} GB free')
    if free < 40 * 2**30:
        say(f'WARNING: only {free / 2**30:.0f} GB free; the runs need about 25-30 GB')
    try:
        canonical.symlink_to(store, target_is_directory=True)
        return canonical
    except OSError:
        say(f'cannot create {canonical}; using {store} (keep the same Kaggle settings in every session)')
        return store


def rclone_setup(home):
    """rclone binary and config (from the RCLONE_CONF Kaggle secret; never printed)."""
    binary = shutil.which('rclone')
    if binary is None:
        binary_dir = home / 'bin'
        binary_dir.mkdir(parents=True, exist_ok=True)
        binary = binary_dir / 'rclone'
        if not binary.exists():
            # downloads.rclone.org answers 403 to Python's default User-Agent, so send a normal one; GitHub is the fallback
            name = f'rclone-{RCLONE_VERSION}-linux-amd64.zip'
            urls = (f'https://downloads.rclone.org/{RCLONE_VERSION}/{name}',
                    f'https://github.com/rclone/rclone/releases/download/{RCLONE_VERSION}/{name}')
            archive, errors = home / 'rclone.zip', []
            for url in urls:
                say(f'downloading rclone {RCLONE_VERSION} from {url.split("/")[2]}')
                try:
                    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) vigor-gs-kaggle'})
                    with urllib.request.urlopen(request, timeout=120) as response, open(archive, 'wb') as target:
                        shutil.copyfileobj(response, target)
                    with zipfile.ZipFile(archive) as z:
                        member = next(n for n in z.namelist() if n.endswith('/rclone'))
                        partial = binary.with_suffix('.partial')
                        with z.open(member) as source, open(partial, 'wb') as target:
                            shutil.copyfileobj(source, target)
                    partial.chmod(0o755)
                    partial.replace(binary)
                    break
                except Exception as error:
                    errors.append(f'{url.split("/")[2]}: {error}')
                finally:
                    archive.unlink(missing_ok=True)
            else:
                raise SystemExit(f'Cannot download rclone ({"; ".join(errors)}). Check that Internet is on for the kernel '
                                 '(--kaggle_push sets it; it needs a phone-verified Kaggle account).')
        os.environ['PATH'] = f'{binary_dir}:{os.environ["PATH"]}'
    if LOCAL_TEST:  # this computer's own rclone config
        return
    conf = None
    try:  # a notebook secret (web UI) ...
        from kaggle_secrets import UserSecretsClient

        conf = UserSecretsClient().get_secret('RCLONE_CONF')
    except Exception:
        conf = None
    if not conf:  # ... or the private dataset that --kaggle_push attaches
        found = sorted(Path('/kaggle/input').glob('**/rclone.conf')) if Path('/kaggle/input').is_dir() else []
        conf = found[0].read_text() if found else None
    if not conf:
        raise SystemExit('No rclone config: start the run with `python ablations_kaggle_t4.py --kaggle_push` on your computer (it attaches '
                         'the private dataset with it), or add a notebook secret RCLONE_CONF.')
    if '[gdrive]' not in conf:
        raise SystemExit('The RCLONE_CONF secret has no [gdrive] section: paste the whole rclone.conf of your computer.')
    path = Path('/root/.config/rclone/rclone.conf')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(conf if conf.endswith('\n') else conf + '\n')
    path.chmod(0o600)
    os.environ['RCLONE_CONFIG'] = str(path)
    check = run(['rclone', 'lsd', DRIVE], check=False, capture=True)
    if check.returncode != 0:
        lines = [l for l in (check.stdout or '').splitlines() if 'token' not in l.lower()][-5:]
        raise SystemExit('rclone cannot reach ' + DRIVE + ' with the RCLONE_CONF secret. If the token expired, run '
                         '`rclone config reconnect gdrive:` on your computer and update the secret.\n' + '\n'.join(lines))
    say('Google Drive reachable')


def rclone(*args, check=False, quiet=True):
    command = ['rclone', *args, '--retries', '3', '--low-level-retries', '10']
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        lines = [l for l in result.stdout.splitlines() if 'token' not in l.lower()]
        say(f'rclone {args[0]} returned {result.returncode}: ' + ' | '.join(lines[-3:]))
        if check:
            raise RuntimeError(f'rclone {args[0]} failed')
    elif not quiet:
        say(f'rclone {args[0]} done')
    return result.returncode == 0


def fetch_inputs(home):
    """The code and the three scenes, from DRIVE_INPUTS; extracted again only when the manifest changed."""
    inputs = home / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    if not rclone('copy', DRIVE_INPUTS, str(inputs), '--include', CODE_ARCHIVE, '--include', 'data_*.tar', '--include', 'manifest.json',
                  '--transfers', '4'):
        raise SystemExit(f'Cannot download the inputs from {DRIVE_INPUTS}. Run `python ablations_kaggle_t4.py --upload_bundle` on your computer first.')
    manifest_path = inputs / 'manifest.json'
    if not manifest_path.exists():
        raise SystemExit(f'{DRIVE_INPUTS}/manifest.json is missing: run `python ablations_kaggle_t4.py --upload_bundle` on your computer.')
    manifest = json.loads(manifest_path.read_text())
    for name, info in manifest['files'].items():
        path = inputs / name
        if not path.exists() or path.stat().st_size != info['bytes']:
            raise SystemExit(f'{name} is incomplete after the download; run the notebook again.')
    say(f'inputs of {manifest["created"]} (commit {manifest.get("git_commit") or "?"})')
    repo, data = home / 'repo', home / 'vigor_gs_data'
    marker = home / 'extracted.json'
    done = json.loads(marker.read_text()) if marker.exists() else {}
    for name, info in manifest['files'].items():
        if done.get(name) == info['sha256']:
            continue
        say(f'extracting {name}')
        if name == CODE_ARCHIVE:
            built = repo / 'submodules' / 'diff-surfel-anych' / 'diff_surfel_anych'
            keep = [p for p in built.glob('*.so')] if built.exists() else []
            saved = {p.name: p.read_bytes() for p in keep}
            if repo.exists():
                shutil.rmtree(repo)
            extract(inputs / name, home)
            for so_name, payload in saved.items():  # a rebuilt extension stays valid for new Python code
                (built / so_name).write_bytes(payload)
        else:
            extract(inputs / name, data)
        done[name] = info['sha256']
        marker.write_text(json.dumps(done, indent=2))
    for scene, (folder, _) in DATA_SOURCES.items():
        if not (data / folder / 'colmap' / 'frames.json').exists():
            raise SystemExit(f'{data / folder} is incomplete')
    return repo, data


def extract(archive_path, target):
    with tarfile.open(archive_path) as archive:
        try:
            archive.extractall(target, filter='data')
        except TypeError:  # Python without extraction filters
            archive.extractall(target)


def pip_install(*packages, extra=()):
    run([sys.executable, '-m', 'pip', 'install', '-q', *extra, *packages])


def python_dependencies():
    missing = []
    for module, package in (('plyfile', 'plyfile'), ('jaxtyping', 'jaxtyping'), ('rich', 'rich'), ('ninja', 'ninja'),
                            ('cv2', 'opencv-python-headless'), ('scipy', 'scipy'), ('matplotlib', 'matplotlib'), ('tqdm', 'tqdm'),
                            ('PIL', 'pillow')):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        say(f'installing {", ".join(missing)}')
        pip_install(*missing)


def build_env():
    env = dict(os.environ)
    cuda = env.get('CUDA_HOME') or ('/usr/local/cuda' if Path('/usr/local/cuda/bin/nvcc').exists() else None)
    if cuda is None and shutil.which('nvcc'):
        cuda = str(Path(shutil.which('nvcc')).resolve().parent.parent)
    if cuda is None:
        raise SystemExit('No CUDA compiler (nvcc) in this Kaggle image: choose the GPU T4 x2 accelerator (the GPU image has the CUDA toolkit).')
    env.update(CUDA_HOME=cuda, PATH=f'{cuda}/bin:{env["PATH"]}', TORCH_CUDA_ARCH_LIST='7.5', MAX_JOBS=str(max(2, os.cpu_count() or 4)),
               FORCE_CUDA='1')
    if shutil.which('gcc') and shutil.which('g++'):
        env.update(CC='gcc', CXX='g++')
    return env


def check_toolkit(env):
    import torch

    out = run([f'{env["CUDA_HOME"]}/bin/nvcc', '--version'], capture=True).stdout
    release = out.split('release')[-1].split(',')[0].strip() if 'release' in out else '?'
    say(f'torch {torch.__version__} (CUDA {torch.version.cuda}), nvcc {release}, Python {sys.version.split()[0]}')
    if torch.version.cuda is None:
        raise SystemExit('This torch has no CUDA support')
    if release != '?' and release.split('.')[0] != torch.version.cuda.split('.')[0]:
        raise SystemExit(f'nvcc {release} and torch CUDA {torch.version.cuda} differ in the major version; the extensions cannot be built')


def build_extensions(home, repo):
    """gsplat (ahead of time, sm_75), simple-knn and diff-surfel-anych; built wheels are cached on Drive per torch."""
    import torch

    env = build_env()
    check_toolkit(env)
    key = f'py{sys.version_info.major}{sys.version_info.minor}-torch{torch.__version__}-cu{torch.version.cuda}-sm75'.replace('+', '_')
    cache = home / 'wheels' / key
    cache.mkdir(parents=True, exist_ok=True)
    remote = f'{DRIVE_INPUTS}/wheels/{key}'
    rclone('copy', remote, str(cache))
    changed = False

    probe = run([sys.executable, '-c', 'from gsplat import csrc; import gsplat; print(gsplat.__version__)'], check=False, capture=True)
    if probe.returncode != 0 or GSPLAT_VERSION not in probe.stdout:
        wheels = sorted(cache.glob(f'gsplat-{GSPLAT_VERSION}-*.whl'))
        if not wheels:
            say(f'building gsplat {GSPLAT_VERSION} for sm_75 (about 15-25 minutes, once; cached on Drive afterwards)')
            pip_install('setuptools<82', 'wheel', 'ninja')
            run([sys.executable, '-m', 'pip', 'wheel', '-q', '--no-deps', '--no-build-isolation', '--no-binary', 'gsplat',
                 f'gsplat=={GSPLAT_VERSION}', '-w', str(cache)], env=env, timeout=7200, capture=True)
            wheels = sorted(cache.glob(f'gsplat-{GSPLAT_VERSION}-*.whl'))
            changed = True
        pip_install('jaxtyping', 'rich')
        pip_install(str(wheels[-1]), extra=('--no-deps', '--force-reinstall'))

    probe = run([sys.executable, '-c', 'import torch, simple_knn._C'], check=False, capture=True)
    if probe.returncode != 0:
        wheels = sorted(cache.glob('simple_knn-*.whl'))
        if not wheels:
            say('building simple-knn')
            pip_install('setuptools<82', 'wheel')
            run([sys.executable, '-m', 'pip', 'wheel', '-q', '--no-deps', '--no-build-isolation', str(repo / 'submodules' / 'simple-knn'),
                 '-w', str(cache)], env=env, timeout=3600, capture=True)
            wheels = sorted(cache.glob('simple_knn-*.whl'))
            changed = True
        pip_install(str(wheels[-1]), extra=('--no-deps', '--force-reinstall'))

    surfel = repo / 'submodules' / 'diff-surfel-anych'
    package = surfel / 'diff_surfel_anych'
    if LOCAL_TEST:  # this computer builds with gcc-11 (setup_local.sh); reuse its in-place build
        for so in (Path(__file__).resolve().parent / 'submodules' / 'diff-surfel-anych' / 'diff_surfel_anych').glob('*.so'):
            shutil.copy(so, package / so.name)
    probe_code = f'import sys; sys.path.insert(0, {str(surfel)!r}); import torch, diff_surfel_anych._C'
    if run([sys.executable, '-c', probe_code], check=False, capture=True).returncode != 0:
        cached = cache / 'diff_surfel_anych_so.tar'
        if cached.exists():
            extract(cached, package)
        if run([sys.executable, '-c', probe_code], check=False, capture=True).returncode != 0:
            say('building diff-surfel-anych (about 5-10 minutes, once; cached on Drive afterwards)')
            shutil.rmtree(surfel / 'build', ignore_errors=True)
            run([sys.executable, 'setup.py', 'build_ext', '--inplace'], env=env, cwd=surfel, timeout=3600, capture=True)
            with tarfile.open(cached, 'w') as archive:
                for so in package.glob('*.so'):
                    archive.add(so, arcname=so.name)
            changed = True
        run([sys.executable, '-c', probe_code], capture=True)
    if changed:
        rclone('copy', str(cache), remote)


VERIFY = r'''
import sys, torch
sys.path.insert(0, sys.argv[1])
import gaussian_renderer, diff_surfel_anych, simple_knn._C
from gsplat import csrc, rasterization
assert torch.cuda.is_available()
n = 64
means = torch.randn(n, 3, device="cuda") * 0.3 + torch.tensor([0.0, 0.0, 3.0], device="cuda")
quats = torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1)
scales = torch.full((n, 3), 0.05, device="cuda", requires_grad=True)
opac = torch.full((n,), 0.8, device="cuda")
colors = torch.rand(n, 3, device="cuda")
K = torch.tensor([[[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]]], device="cuda")
image, alpha, _ = rasterization(means, quats, scales, opac, colors, torch.eye(4, device="cuda")[None], K, 64, 64)
image.sum().backward()
assert torch.isfinite(image).all() and scales.grad is not None
from scene.dataset_readers import readVigorSceneInfo
from lpipsPyTorch import LPIPS
LPIPS(net_type="vgg")  # downloads the VGG and LPIPS weights into TORCH_HOME once
print("environment ok:", torch.cuda.get_device_name(0), "x", torch.cuda.device_count())
'''


def verify_environment(repo, torch_home):
    env = dict(os.environ, TORCH_HOME=str(torch_home))
    result = run([sys.executable, '-c', VERIFY, str(repo)], check=False, capture=True, cwd=repo, env=env)
    if result.returncode != 0:
        raise SystemExit('The environment check failed:\n' + result.stdout[-3000:])
    say(result.stdout.strip().splitlines()[-1])


# ====================================================================== Kaggle: sessions, sync, scheduling

class Sessions:
    """kaggle_sessions.json on Drive: the session hours used so far (the quota guard)."""

    def __init__(self, output):
        self.path = output / 'kaggle_sessions.json'
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {'sessions': []}
        self.start = time.time()
        self.data['sessions'].append({'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'hours': 0.0, 'finished_jobs': []})

    def used_before(self):
        return sum(s.get('hours', 0.0) + SESSION_OVERHEAD_HOURS for s in self.data['sessions'][:-1])

    def update(self, finished_jobs, ended=False):
        current = self.data['sessions'][-1]
        current['hours'] = round((time.time() - self.start) / 3600, 3)
        current['finished_jobs'] = sorted(finished_jobs)
        if ended:
            current['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
        self.data['total_hours'] = round(self.used_before() + current['hours'] + SESSION_OVERHEAD_HOURS, 2)
        temporary = self.path.with_name(self.path.name + '.write')
        temporary.write_text(json.dumps(self.data, indent=2))
        os.replace(temporary, self.path)


class Pusher(threading.Thread):
    """Every PUSH_MINUTES: copy <output> (runs, logs, reports, sessions) to Drive. rclone copy never deletes."""

    def __init__(self, output, before_push):
        super().__init__(daemon=True)
        self.output, self.before_push = output, before_push
        self.stop_event, self.lock = threading.Event(), threading.Lock()

    def push(self):
        with self.lock:
            self.before_push()
            return rclone('copy', str(self.output), DRIVE_ABLATIONS, *RCLONE_FILTERS, '--transfers', '4', '--checkers', '8')

    def run(self):
        while not self.stop_event.wait(PUSH_MINUTES * 60):
            self.push()


class Scheduler:
    """The 15 jobs on the free GPUs: one ablations.py process per (scene, variant), CUDA_VISIBLE_DEVICES per GPU."""

    def __init__(self, repo, data, output, devices, deadline):
        sys.path.insert(0, str(repo))
        import ablations
        import hypothesis_common as hc

        self.ablations, self.hc = ablations, hc
        self.runs = output / 'runs'
        ablations.apply_profile(PROFILE, self.runs, data)
        self.schedule = ablations.PROFILES[PROFILE]['schedule']
        self.repo, self.data, self.output, self.devices, self.deadline = repo, data, output, devices, deadline
        self.logs = output / 'logs'
        self.logs.mkdir(parents=True, exist_ok=True)
        # The main numbers first (every `full`), then the cheaper ablations, the costliest (own Phase I) last.
        order = ('full', 'no_joint', 'no_virtual_camera', 'fixed_f0', 'no_reflection_field', 'no_factorization', 'no_separation')
        self.jobs = [(scene, variant) for variant in order if variant in ablations.VARIANTS for scene in SCENES]
        self.running, self.attempts, self.failed = {}, {}, set()
        self.started = time.time()

    def method(self, scene, variant):
        return self.hc.method_name(self.ablations.VARIANTS[variant], self.hc.scene_schedule(self.schedule, scene))

    def finished(self, job):
        scene, variant = job
        return self.hc.finished(self.runs / scene / variant, self.method(scene, variant))

    def ready(self, job):
        scene, variant = job
        spec = self.ablations.VARIANTS[variant]
        if spec.results_of:  # no_joint: the scored Phase II model of full
            return self.hc.finished(self.runs / scene / spec.results_of, self.hc.phase_two_method(self.hc.scene_schedule(self.schedule, scene)))
        if spec.source == variant:
            return True
        return self.hc.glass_ready(self.runs / scene / spec.source, self.hc.scene_schedule(self.schedule, scene))

    def finished_jobs(self):
        return [f'{s}/{v}' for s, v in self.jobs if self.finished((s, v))]

    def remaining_hours(self):
        hc, total = self.hc, 0.0
        owners_done = set()
        for scene, variant in self.jobs:
            if self.finished((scene, variant)):
                continue
            spec = self.ablations.VARIANTS[variant]
            sched = hc.scene_schedule(self.schedule, scene)
            owner = self.runs / scene / spec.source
            needs = (scene, spec.source) not in owners_done and not hc.glass_ready(owner, sched)
            owners_done.add((scene, spec.source))
            phase_two_left = not (spec.joint and hc.finished(self.runs / scene / variant, hc.phase_two_method(sched)))
            total += hc.variant_seconds(scene, spec, sched, needs, phase_two_left)
        return total / 3600

    def launch(self, device, job):
        scene, variant = job
        stamp = time.strftime('%Y%m%d_%H%M%S')
        log = self.logs / f'{scene}_{variant}_{stamp}.log'
        command = [sys.executable, '-u', str(self.repo / 'ablations.py'), '--profile', PROFILE, '--root', str(self.runs),
                   '--data', str(self.data), '--scenes', scene, '--only', variant, '--no_report']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), PYTHONUNBUFFERED='1', MPLBACKEND='Agg', OMP_NUM_THREADS='2',
                   TORCH_HOME=str(self.output.parent / '.cache' / 'torch'))
        handle = open(log, 'w')
        process = subprocess.Popen(command, cwd=self.repo, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        self.running[device] = (job, (process, handle, log, time.time()))
        self.attempts[job] = self.attempts.get(job, 0) + 1
        say(f'GPU {device}: started {scene}/{variant} (attempt {self.attempts[job]}), log {log.name}')

    def reap(self):
        for device, (job, (process, handle, log, started)) in list(self.running.items()):
            if process.poll() is None:
                continue
            handle.close()
            del self.running[device]
            minutes = (time.time() - started) / 60
            if self.finished(job):
                say(f'GPU {device}: finished {job[0]}/{job[1]} in {minutes:.0f} min')
            else:
                tail = log.read_text(errors='replace').splitlines()[-6:]
                say(f'GPU {device}: {job[0]}/{job[1]} stopped unfinished after {minutes:.0f} min (exit {process.returncode}):\n    '
                    + '\n    '.join(tail))
                if self.attempts.get(job, 0) >= 2:
                    self.failed.add(job)
                    say(f'{job[0]}/{job[1]}: not retried again in this session')

    def stop_all(self):
        for device, (job, (process, handle, log, started)) in list(self.running.items()):
            say(f'GPU {device}: stopping {job[0]}/{job[1]} at the session deadline (it resumes from its last checkpoint next session)')
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        end = time.time() + 90
        while time.time() < end and any(p.poll() is None for _, (p, _, _, _) in self.running.values()):
            time.sleep(3)
        for device, (job, (process, handle, log, started)) in list(self.running.items()):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            handle.close()
        self.running.clear()

    def heartbeat(self):
        lines = []
        for device, (job, (process, handle, log, started)) in sorted(self.running.items()):
            last = ''
            try:
                text = log.read_text(errors='replace').replace('\r', '\n').splitlines()
                last = next((l for l in reversed(text) if l.strip()), '')[-160:]
            except OSError:
                pass
            lines.append(f'GPU {device} {job[0]}/{job[1]} ({(time.time() - started) / 60:.0f} min): {last}')
        done = len(self.finished_jobs())
        say(f'progress: {done}/{len(self.jobs)} jobs finished, about {self.remaining_hours():.1f} GPU-hours left, '
            f'{(self.deadline - time.time()) / 3600:.1f} h to the session deadline, {free_ram_gb():.0f} GB RAM free'
            + ''.join('\n    ' + l for l in lines))

    def loop(self):
        last_beat = 0.0
        while True:
            self.reap()
            now = time.time()
            if now >= self.deadline:
                self.stop_all()
                return 'deadline'
            for device in self.devices:
                if device in self.running or now > self.deadline - min(600, 0.1 * (self.deadline - self.started)):
                    continue
                if self.running and free_ram_gb() < MIN_FREE_RAM_GB:
                    break
                active = {job for job, _ in self.running.values()}
                candidate = next((job for job in self.jobs if job not in active and job not in self.failed and not self.finished(job)
                                  and self.ready(job)), None)
                if candidate is None:
                    break
                self.launch(device, candidate)
            if not self.running:
                pending = [job for job in self.jobs if not self.finished(job)]
                return 'done' if not pending else 'blocked'
            if now - last_beat > HEARTBEAT_MINUTES * 60:
                self.heartbeat()
                last_beat = now
            time.sleep(30)


def kaggle_main():
    started = time.time()
    say('VIGOR-GS ablations on Kaggle: full + 4 ablations x VSGD -r1, WayveScene101 -r2, 3D-FRONT-T -r1')
    devices = gpus()
    if not devices:
        raise SystemExit('No GPU: Session options -> Accelerator -> GPU T4 x2')
    for index, name, memory in devices:
        say(f'GPU {index}: {name}, {memory} MiB')
    if not all('T4' in name for _, name, _ in devices):
        say('WARNING: the schedule and memory settings are made for T4 16 GB GPUs')
    if len(devices) < 2:
        say('WARNING: one GPU only; the jobs run one after another and need about twice the session time (GPU T4 x2 is the setting to pick)')
    home = Path(os.environ['VIGOR_HOME']) if LOCAL_TEST else choose_home()
    home.mkdir(parents=True, exist_ok=True)
    rclone_setup(home)
    output = home / 'ablations'
    output.mkdir(parents=True, exist_ok=True)
    say('pulling earlier results from Drive (resume)')
    rclone('copy', DRIVE_ABLATIONS, str(output), *RCLONE_FILTERS, '--exclude', 'logs/**', '--transfers', '8', '--checkers', '16')
    sessions = Sessions(output)
    used = sessions.used_before()
    available = QUOTA_HOURS - QUOTA_MARGIN - used - SESSION_OVERHEAD_HOURS
    say(f'quota: {used:.1f} of {QUOTA_HOURS:.0f} session hours used before this session')
    if available < 0.75:
        sessions.data['sessions'].pop()
        raise SystemExit(f'Only {available:.1f} h of the {QUOTA_HOURS:.0f} h budget left; stopping without using more GPU time.')
    session_hours = min(SESSION_HOURS, available)
    deadline = started + session_hours * 3600
    say(f'this session: up to {session_hours:.1f} h (until {time.strftime("%H:%M", time.localtime(deadline))})')

    repo, data = fetch_inputs(home)
    python_dependencies()
    build_extensions(home, repo)
    verify_environment(repo, home / '.cache' / 'torch')

    scheduler = Scheduler(repo, data, output, [index for index, _, _ in devices][:2], deadline)
    say(f'{len(scheduler.finished_jobs())}/{len(scheduler.jobs)} jobs already finished; about {scheduler.remaining_hours():.1f} GPU-hours '
        f'left (about {scheduler.remaining_hours() / max(1, min(2, len(devices))):.1f} h on {min(2, len(devices))} GPU(s))')
    pusher = Pusher(output, lambda: sessions.update(scheduler.finished_jobs()))
    pusher.push()  # the session record, before any long work
    pusher.start()
    outcome = 'error'
    try:
        outcome = scheduler.loop()
    finally:
        scheduler.stop_all()
        pusher.stop_event.set()
        say('writing the report')
        report = run([sys.executable, str(repo / 'ablations.py'), '--profile', PROFILE, '--root', str(output / 'runs'), '--data', str(data),
                      '--scenes', ','.join(SCENES), '--report'], check=False, capture=True, cwd=repo)
        if report.returncode != 0:
            say('report failed:\n' + report.stdout[-2000:])
        sessions.update(scheduler.finished_jobs(), ended=True)
        say('final push to Drive')
        pusher.push()
        verified = rclone('check', str(output), DRIVE_ABLATIONS, '--one-way', '--size-only', *RCLONE_FILTERS)
        say('Drive copy verified' if verified else 'WARNING: the Drive copy differs from the local one (see above); the next session pushes again')
        working = Path('/kaggle/working')
        if working.is_dir():
            for name in ('ablations_report.md', 'ablations_report.json', 'kaggle_sessions.json'):
                if (output / name).exists():
                    shutil.copy(output / name, working / name)
    done = scheduler.finished_jobs()
    say(f'{len(done)}/{len(scheduler.jobs)} jobs finished: {", ".join(done) or "none"}')
    if scheduler.failed:
        say('failed twice in this session (see logs/ on Drive): ' + ', '.join(f'{s}/{v}' for s, v in sorted(scheduler.failed)))
    if len(done) == len(scheduler.jobs):
        say(f'ALL {len(scheduler.jobs)} JOBS FINISHED. Report: {DRIVE_ABLATIONS}/ablations_report.md')
    else:
        say(f'Session ended ({outcome}). About {scheduler.remaining_hours():.1f} GPU-hours left; '
            f'{QUOTA_HOURS - sessions.data.get("total_hours", 0):.1f} h of the quota remain. Run this notebook again to continue.')


def main():
    if '--upload_bundle' in sys.argv:
        upload_bundle()
    elif '--kaggle_push' in sys.argv:
        kaggle_push(refresh_rclone='--refresh_rclone' in sys.argv)
    elif '--kaggle_status' in sys.argv:
        kaggle_status()
    elif '--kaggle_logs' in sys.argv:
        kaggle_logs()
    elif Path('/kaggle').is_dir() or LOCAL_TEST:
        kaggle_main()
    else:
        print(__doc__)
        print('Not on Kaggle. On this computer: python ablations_kaggle_t4.py --kaggle_push | --kaggle_status | --kaggle_logs')


if __name__ == '__main__':
    main()
