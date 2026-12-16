"""
VIGOR-GS ablations on a Colab VM (T4 by default, or L4), sent from this computer by ablations.sh with
`colab exec -f colab_ablations.py --env VIGOR_ABL_STEP=<step>` (follow: over `colab ssh`). All paths are on the VM.

It continues the ablation run of ablations_kaggle_t4.py (Phase II only, results in vigor_gs/ablations/, which is never
touched) in its own Drive folder, DACN_HK261/results/vigor_gs/ablations_with_joint_stage/:
    runs/     a copy of ablations/runs/ (made once, server side, without the per-view plane-sweep maps, glass previews
              and videos, which no remaining step reads), continued here
    inputs/   copies of kaggle_inputs/data_*.tar (the three scenes) and manifest.json
    code/     vigor_gs_quan_dang.tar.gz (uploaded by ablations.sh)
    logs/     the job logs;  ablations_report.{md,json}: the report of this run
ablations.py --profile kaggle_t4 (the same plan.json: schedule, caps, resolutions), now with the joint stage after
Phase II for every variant, the no_joint ablation and the no_separation ablation (see ablations.py). Finished steps are skipped (the 15 Phase II
runs of Kaggle are kept), interrupted ones resume from their checkpoints.

Steps:
    prepare  code and the three scenes onto the VM, and the runs from Drive to the VM disk
    setup    the CUDA environment (setup_colab_l4.sh with VIGOR_GPU; about 15-20 minutes on a new VM)
    check    the environment check and the plan (ablations.py --dry_run: what is left, time estimate)
    run      the runs, in the background: ablations.py; the runs are copied back to Drive every PUSH_MINUTES and at the
             end (never deleting anything there), with the report ablations_report.{md,json} and the job log
    follow / poll   the live log of a background step (ablations.sh uses them); exit code = the step's
    status   status.json, the remaining plan, the last log lines
    stop     stop the background run (its progress since the last copy is copied to Drive first)
    results  the report on Drive
No step has a time limit; PUSH_MINUTES is only how often the results are copied to Drive.
"""

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DRIVE = Path('/content/drive/MyDrive')
VIGOR = DRIVE / 'DACN_HK261/results/vigor_gs'
ABLATIONS = VIGOR / 'ablations_with_joint_stage'  # this run's own folder (vigor_gs/ablations/ is never touched)
DRIVE_RUNS = ABLATIONS / 'runs'
CODE_ARCHIVE = ABLATIONS / 'code' / 'vigor_gs_quan_dang.tar.gz'   # written by ablations.sh
DATA_ARCHIVES = ABLATIONS / 'inputs'               # copies of kaggle_inputs/data_*.tar
DATA_FILES = {'VSGD/0758': 'data_vsgd_0758.tar', 'WayveScene101/scene_001': 'data_wayve_scene_001.tar',
              '3D-FRONT-T/scene_1': 'data_3dfront_scene_1.tar'}
WORKSPACE = Path('/user-data/Lighting_GS')       # the layout setup_colab_l4.sh expects
REPO = WORKSPACE / 'vigor_gs_quan_dang'
DATA = WORKSPACE / 'vigor_gs_data'
LOCAL = Path('/content/vigor_ablations')         # runs/ on the VM disk; ablations.py writes its report next to it
RUNS = LOCAL / 'runs'
JOBS = LOCAL / 'jobs'
SETUP = REPO / 'setup_colab_l4.sh'
PROFILE = 'kaggle_t4'
GPU = os.environ.get('VIGOR_GPU', 'T4')
PUSH_MINUTES = 15
# Not copied to the VM: the per-view plane-sweep maps (Phase I-b is finished), glass previews, videos.
PULL_EXCLUDES = ['sweep/*.pt', 'glass_preview/', '*.mp4', '*.tmp', '*.copying']
PUSH_EXCLUDES = ['*.tmp', '*.copying', '*.lock', '*.resume.tmp']


def say(message):
    print(f'[{datetime.now(timezone.utc):%H:%M:%S} UTC] {message}', flush=True)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')


def require_drive():
    if not DRIVE.is_dir():
        raise SystemExit('Google Drive is not mounted: run `colab drivemount` (ablations.sh does).')


def rsync(source, target, excludes):
    if shutil.which('rsync') is None:
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'rsync'], check=True)
    command = ['rsync', '-rt', '--update', '--no-perms', '--no-owner', '--no-group', *(f'--exclude={e}' for e in excludes),
               f'{source}/', f'{target}/']
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        say(f'rsync {source} -> {target} returned {result.returncode}: {result.stderr.strip()[-500:]}')
    return result.returncode == 0


def pull_runs():
    """Drive -> VM (the newer copy of a file wins; nothing is deleted)."""
    if not DRIVE_RUNS.is_dir():
        raise SystemExit(f'{DRIVE_RUNS} not found: copy the Phase II runs there first (ablations.sh does it once)')
    RUNS.mkdir(parents=True, exist_ok=True)
    say(f'copying the runs from Drive to {RUNS} (without the plane-sweep maps)')
    if not rsync(DRIVE_RUNS, RUNS, PULL_EXCLUDES):
        raise SystemExit('could not copy the runs from Drive')


def link_recorded_sources():
    """
    The model configs of the runs record the scene path of the machine that trained Phase I (Kaggle:
    /kaggle/vigor/vigor_gs_data/<dataset>/<scene>), and every later step reads the scene from there. Where that path
    does not exist on this VM it becomes a symlink to the same scene under DATA (matched by <dataset>/<scene>); the
    configs themselves stay as they are.
    """
    recorded = set()
    for config in RUNS.glob('*/*/config.json'):
        try:
            source = json.loads(config.read_text()).get('source_path')
        except (OSError, json.JSONDecodeError):
            continue
        if source:
            recorded.add(source)
    for source in sorted(recorded):
        path = Path(source)
        target = DATA / path.parent.name / path.name
        if not (target / 'colmap' / 'frames.json').exists():
            raise SystemExit(f'{source} is recorded in the runs, but {target} has no colmap/frames.json')
        if path.exists():
            if (path / 'colmap' / 'frames.json').exists():
                continue
            raise SystemExit(f'{source} exists on this VM but holds no scene')
        if path.is_symlink():
            path.unlink()  # a dangling link from an earlier session
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)
        say(f'scene path of the runs: {source} -> {target}')


def push_runs():
    """VM -> Drive: the runs, the report and the logs (the newer copy wins; nothing on Drive is deleted)."""
    ok = rsync(RUNS, DRIVE_RUNS, PUSH_EXCLUDES)
    for name in ('ablations_report.md', 'ablations_report.json'):
        if (LOCAL / name).exists():
            shutil.copy2(LOCAL / name, ABLATIONS / name)
    return ok


def prepare():
    """In the background: unpack the code (this helper comes with it), then prepare_work."""
    require_drive()
    if not CODE_ARCHIVE.is_file():
        raise SystemExit(f'{CODE_ARCHIVE} not found: ablations.sh uploads it')
    expected = os.environ.get('VIGOR_CODE_BYTES')
    if expected and CODE_ARCHIVE.stat().st_size != int(expected):  # the Drive mount can show an older copy for a while
        raise SystemExit(f'{CODE_ARCHIVE.name} on the mounted Drive has {CODE_ARCHIVE.stat().st_size} bytes, the upload '
                         f'{expected}: Drive has not synced it to this VM yet; run `bash ablations.sh prepare setup check run` again shortly')
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    launch('prepare', f'tar --no-same-owner -xzf {shlex.quote(str(CODE_ARCHIVE))} -C {shlex.quote(str(WORKSPACE))}\n'
                      f'VIGOR_ABL_STEP=prepare_work VIGOR_GPU={shlex.quote(GPU)} python3 -u {shlex.quote(str(REPO / "colab_ablations.py"))}\n')


def prepare_work():
    require_drive()
    for path in [CODE_ARCHIVE, *(DATA_ARCHIVES / name for name in DATA_FILES.values())]:
        if not path.is_file():
            raise SystemExit(f'{path} not found')
        say(f'{path.relative_to(DRIVE)}: {path.stat().st_size / 2**30:.2f} GiB')
    free = shutil.disk_usage('/content').free
    say(f'free disk on the VM: {free / 2**30:.0f} GiB')
    if free < 50 * 2**30:
        raise SystemExit('Less than 50 GiB free on the VM (the CUDA environment, the scenes and about 11 GiB of runs).')
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    say(f'extracting {CODE_ARCHIVE.name}')
    subprocess.run(['tar', '--no-same-owner', '-xzf', str(CODE_ARCHIVE), '-C', str(WORKSPACE)], check=True)
    for scene, name in DATA_FILES.items():
        if (DATA / scene / 'colmap' / 'frames.json').exists():
            continue
        say(f'extracting {name}')
        subprocess.run(['tar', '--no-same-owner', '-xf', str(DATA_ARCHIVES / name), '-C', str(DATA)], check=True)
        for part in ('images', 'sparse/0', 'frames.json', 'masks'):
            if not (DATA / scene / 'colmap' / part).exists():
                raise SystemExit(f'{DATA / scene}/colmap/{part} is missing after extraction')
    pull_runs()
    link_recorded_sources()
    say('PREPARE SUCCESSFUL')


def activated(script):
    """A bash script run in the VIGOR-GS environment of setup_colab_l4.sh."""
    return f'set -euo pipefail\nexport VIGOR_GPU={shlex.quote(GPU)}\nsource {shlex.quote(str(SETUP))} --activate-only\ncd {shlex.quote(str(REPO))}\n{script}\n'


def ablations_command(*extra):
    return shlex.join(['python', '-u', 'ablations.py', '--profile', PROFILE, '--root', str(RUNS), '--data', str(DATA), *extra])


# ---------------------------------------------------------------- background jobs

def job_files(label):
    JOBS.mkdir(parents=True, exist_ok=True)
    return JOBS / f'{label}.log', JOBS / f'{label}.exit', JOBS / f'{label}.pid'


def job_running(label):
    _, exit_file, pid_file = job_files(label)
    if exit_file.exists() or not pid_file.exists():
        return False
    try:
        os.kill(int(pid_file.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def launch(label, script):
    """Run `script` (bash) detached from the notebook kernel; its log is copied to Drive (ablations/logs/) when it ends."""
    require_drive()
    if job_running(label):
        say(f'{label} is already running; following it')
        return
    log, exit_file, pid_file = job_files(label)
    exit_file.unlink(missing_ok=True)
    drive_log = ABLATIONS / 'logs' / f'colab_{GPU}_{label}_{stamp()}.log'
    runner = f'''
( bash -c {shlex.quote(script)} ) > {log} 2>&1
code=$?
mkdir -p {shlex.quote(str(drive_log.parent))} 2>/dev/null && cp {log} {shlex.quote(str(drive_log))} 2>/dev/null
echo $code > {exit_file}
'''
    env = dict(os.environ, VIGOR_REPO=str(REPO), VIGOR_DATA=str(DATA), VIGOR_CONDA_ROOT='/content/miniforge3', VIGOR_GPU=GPU,
               PYTHONUNBUFFERED='1')
    process = subprocess.Popen(['bash', '-c', runner], cwd=str(LOCAL), env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    pid_file.write_text(str(process.pid))
    say(f'{label} started in the background (pid {process.pid}); log {log}, copied to {drive_log.relative_to(DRIVE)} at the end')


def follow():
    """The job's log, live (bytes as written, tqdm bars included). Exit code: the job's, or 3 if it is not on this VM."""
    label = os.environ.get('VIGOR_JOB', 'run')
    log, exit_file, _ = job_files(label)
    if not (job_running(label) or exit_file.exists()):
        print(f'The job {label} is not running on this VM.', flush=True)
        sys.exit(3)
    out, offset, parent = sys.stdout.buffer, None, os.getppid()
    while True:
        if os.getppid() != parent:  # the ssh session that started this follower is gone
            sys.exit(0)
        try:
            size = log.stat().st_size
        except OSError:
            size = 0
        if offset is None:
            offset = max(0, size - (1 << 20))
        if size < offset:
            offset = 0
        if size > offset:
            with open(log, 'rb') as f:
                f.seek(offset)
                out.write(f.read(size - offset))
            out.flush()
            offset = size
        if exit_file.exists():
            code = int(exit_file.read_text().strip() or 1)
            print(f'\n==> {label} ended with exit code {code}', flush=True)
            sys.exit(code)
        if not job_running(label):
            print(f'\nThe job {label} stopped without an exit code (VM restarted?).', flush=True)
            sys.exit(3)
        time.sleep(1)


def poll():
    """Fallback of follow through `colab exec`: the new log lines since VIGOR_OFFSET, then a status line."""
    label = os.environ.get('VIGOR_JOB', 'run')
    offset = int(os.environ.get('VIGOR_OFFSET', '0') or 0)
    log, exit_file, _ = job_files(label)
    lines = log.read_text(errors='replace').replace('\r', '\n').splitlines() if log.exists() else []
    for line in lines[offset:]:
        print(line, flush=True)
    state = (exit_file.read_text().strip() or '1') if exit_file.exists() else 'running' if job_running(label) else 'missing'
    print(f'__VIGOR_STATUS__ {len(lines)} {state}', flush=True)


# ---------------------------------------------------------------- steps

def setup():
    launch('setup', f'export VIGOR_GPU={shlex.quote(GPU)}\nbash {shlex.quote(str(SETUP))}\n')


def check():
    launch('check', activated(f'bash {shlex.quote(str(SETUP))} --check\n' + ablations_command('--dry_run')))


def run():
    """The worker (this file with VIGOR_ABL_STEP=work) in the background, inside the environment."""
    launch('run', activated(f'VIGOR_ABL_STEP=work VIGOR_GPU={shlex.quote(GPU)} python -u {shlex.quote(str(REPO / "colab_ablations.py"))}'))


def work():
    """Inside the run job: pull, ablations.py, a copy to Drive every PUSH_MINUTES and at the end."""
    import threading

    require_drive()
    (JOBS / 'worker.pid').write_text(str(os.getpid()))  # `stop` signals this process only
    pull_runs()
    link_recorded_sources()
    stop_event = threading.Event()
    lock = threading.Lock()

    def pusher():
        while not stop_event.wait(PUSH_MINUTES * 60):
            with lock:
                ok = push_runs()
            say('runs copied to Drive' if ok else 'copy to Drive incomplete; retried at the next copy')

    thread = threading.Thread(target=pusher, daemon=True)
    thread.start()
    process = subprocess.Popen(shlex.split(ablations_command()), cwd=str(REPO), start_new_session=True)

    def forward(signum, _frame):  # `stop`: end ablations.py first, then copy what it wrote
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, forward)
    code = process.wait()
    stop_event.set()
    with lock:
        say('final copy of the runs and the report to Drive')
        ok = push_runs()
    say(f'ablations.py ended with exit code {code}; Drive copy {"complete" if ok else "INCOMPLETE (run `bash ablations.sh run` again)"}')
    sys.exit(code if ok else (code or 1))


def status():
    require_drive()
    for path in (RUNS / 'status.json', DRIVE_RUNS / 'status.json'):
        if path.exists():
            data = json.loads(path.read_text())
            say(f'{path}:')
            for scene, variants in data.items():
                for name, entry in variants.items():
                    if '/' not in name:
                        print(f'  {scene:8s} {name:20s} {entry.get("state")}  {entry.get("minutes") or ""}  {(entry.get("error") or "")[:120]}')
            break
    for label in ('run', 'check', 'setup'):
        log, exit_file, _ = job_files(label)
        if log.exists():
            state = 'running' if job_running(label) else f'ended ({exit_file.read_text().strip()})' if exit_file.exists() else 'stopped'
            tail = log.read_text(errors='replace').replace('\r', '\n').strip().splitlines()[-5:]
            say(f'job {label}: {state}\n    ' + '\n    '.join(tail))


def stop():
    _, _, pid_file = job_files('run')
    if not job_running('run'):
        say('no run job is running on this VM')
        return
    pid = int(pid_file.read_text())
    say('stopping the run (the worker copies its progress to Drive before it ends)')
    worker = JOBS / 'worker.pid'
    try:
        os.kill(int(worker.read_text()), signal.SIGTERM)  # the worker ends ablations.py, then copies to Drive
    except (OSError, ValueError):
        say('the worker is not running yet (still copying the runs from Drive?); stopping the whole job')
        os.killpg(pid, signal.SIGTERM)
    for _ in range(600):  # the final copy to Drive can take a few minutes
        if not job_running('run'):
            say('stopped')
            return
        time.sleep(1)
    os.killpg(pid, signal.SIGKILL)
    say('stopped (forced)')


def results():
    require_drive()
    path = ABLATIONS / 'ablations_report.md'
    print(path.read_text() if path.exists() else f'{path} not found yet', flush=True)


if __name__ == '__main__':
    steps = {'prepare': prepare, 'prepare_work': prepare_work, 'setup': setup, 'check': check, 'run': run, 'work': work, 'follow': follow, 'poll': poll,
             'status': status, 'stop': stop, 'results': results}
    step = os.environ.get('VIGOR_ABL_STEP', '')
    if step not in steps:
        raise SystemExit(f'Set VIGOR_ABL_STEP to one of {", ".join(steps)}')
    steps[step]()
