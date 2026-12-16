"""Colab L4 steps, sent from the local machine with colab exec -f (see setup.sh).

Set VIGOR_COLAB_STEP to prepare, setup, check, run, stop, or results with --env.
All paths below refer to the Colab VM, not to the local machine.

Continues the Modal run (modal_app.py): same scenes, model folders and train.py command. The model folders are the
Modal results on the mounted Drive (output/ is a symlink to them), so train.py resumes Modal's checkpoints and writes
its progress straight back. The saved model configs hold the lab paths (/user-data/Lighting_GS/...), so the code and
scene data are unpacked there. Scenes run in order WayveScene101 -> 3D-FRONT-T -> VSGD; a scene whose results.json
exists is skipped (VSGD is finished). VIGOR_SCENES=<name>,... (with --env) runs only those.
"""

from datetime import datetime, timezone
from pathlib import Path
import json
import os
import shlex
import shutil
import signal
import subprocess
import tarfile
import time


DRIVE = Path("/content/drive/MyDrive")
DRIVE_ROOT = DRIVE / "DACN_HK261/results"
RESULTS = DRIVE_ROOT / "vigor_gs"                       # output/, logs/ as written by modal_app.py
CODE_ARCHIVE = RESULTS / "colab_inputs/vigor_gs_quan_dang.tar.gz"
DATA_ARCHIVES = RESULTS / "kaggle_inputs"               # data_*.tar: <dataset>/<scene>/colmap
WORKSPACE = Path("/user-data/Lighting_GS")              # the lab layout of the saved model configs
REPO = WORKSPACE / "vigor_gs_quan_dang"
DATA = WORKSPACE / "vigor_gs_data"
SETUP = REPO / "setup_colab_l4.sh"
# name -> (scene under vigor_gs_data, model folder under output/, resolution, extra train.py args, data archive);
# identical to modal_app.SCENES.
SCENES = {
    "wayvescene101_scene_001_v2": ("WayveScene101/scene_001", "wayvescene101_scene_001_r2_v2", 2,
                                   "--max_tile_entries 2000000000", "data_wayve_scene_001.tar"),
    "3dfrontt_scene_1_v2": ("3D-FRONT-T/scene_1", "3dfrontt_scene_1_r1_v2", 1, "--max_tile_entries 2000000000",
                            "data_3dfront_scene_1.tar"),
    "vsgd_0758_v2": ("VSGD/0758", "vsgd_0758_r1_v2", 1, "--max_tile_entries 2000000000", "data_vsgd_0758.tar"),
}
CHECKPOINT_INTERVAL = 1000  # as modal_app.py


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def require_drive():
    if not DRIVE.is_dir():
        raise RuntimeError("Mount Google Drive first with colab drivemount.")


def selected():
    names = [n for n in os.environ.get("VIGOR_SCENES", "").split(",") if n] or list(SCENES)
    unknown = [n for n in names if n not in SCENES]
    if unknown:
        raise ValueError(f"Unknown scene(s) {unknown}; choose from {', '.join(SCENES)}")
    return names


def pending():
    names = []
    for name in selected():
        model = SCENES[name][1]
        if (RESULTS / "output" / model / "results.json").is_file():
            print(f"{name}: finished (results.json on Drive), skipped", flush=True)
        else:
            names.append(name)
    return names


def check_layout():
    for name in ("train.py", "render.py", "metrics.py", "setup_colab_l4.sh",
                 "submodules/simple-knn/setup.py", "submodules/diff-surfel-anych/setup.py"):
        if not (REPO / name).is_file():
            raise FileNotFoundError(REPO / name)
    for name in pending():
        colmap = DATA / SCENES[name][0] / "colmap"
        for part in ("images", "sparse/0", "frames.json", "masks"):
            if not (colmap / part).exists():
                raise FileNotFoundError(colmap / part)


def link_output():
    require_drive()
    target = RESULTS / "output"
    target.mkdir(parents=True, exist_ok=True)
    (RESULTS / "logs").mkdir(exist_ok=True)
    output = REPO / "output"
    if output.is_symlink():
        if output.resolve() != target.resolve():
            output.unlink()
    elif output.exists():
        backup = output.with_name("output_local_" + timestamp())
        output.rename(backup)
        print(f"Preserved local output: {backup}", flush=True)
    if not output.is_symlink():
        output.symlink_to(target, target_is_directory=True)
    print(f"Output: {output} -> {output.resolve()}", flush=True)


def check_output():
    require_drive()
    if not REPO.is_dir():
        raise RuntimeError("Repository missing on this VM; run prepare first.")
    output, target = REPO / "output", RESULTS / "output"
    if not output.exists() and not output.is_symlink():
        link_output()
    if not output.is_symlink() or output.resolve() != target.resolve():
        raise RuntimeError(f"Unexpected output path: {output}; expected a symlink to {target}.")


def prepare():
    require_drive()
    names = pending()
    archives = [CODE_ARCHIVE] + [DATA_ARCHIVES / SCENES[n][4] for n in names]
    for path in archives:
        if not path.is_file():
            raise FileNotFoundError(path)
        print(f"Archive: {path} ({path.stat().st_size / 1024**3:.2f} GiB)", flush=True)
    free = shutil.disk_usage("/content").free
    print(f"Free disk: {free / 1024**3:.1f} GiB", flush=True)
    if free < 40 * 1024**3:
        raise RuntimeError("Insufficient VM disk space (40 GiB needed for the CUDA environment and the inputs).")
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {CODE_ARCHIVE.name}...", flush=True)
    subprocess.run(["tar", "--no-same-owner", "-xzf", str(CODE_ARCHIVE), "-C", str(WORKSPACE)], check=True)
    for name in names:
        archive = DATA_ARCHIVES / SCENES[name][4]
        print(f"Extracting {archive.name}...", flush=True)
        subprocess.run(["tar", "--no-same-owner", "-xf", str(archive), "-C", str(DATA)], check=True)
    check_layout()
    link_output()
    print("PREPARE SUCCESSFUL", flush=True)


def stream_command(command, label):
    require_drive()
    logs = RESULTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{label}_{timestamp()}.log"
    env = dict(os.environ, VIGOR_REPO=str(REPO), VIGOR_DATA=str(DATA), VIGOR_CONDA_ROOT="/content/miniforge3",
               PYTHONUNBUFFERED="1")
    print(f"Log: {log}", flush=True)
    with log.open("w", buffering=1) as stream:
        process = subprocess.Popen(
            command, cwd=str(REPO), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1,
            start_new_session=True,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
            code = process.wait()
        except BaseException:
            # Ctrl+C in the kernel must not leave train.py using the GPU.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
    if code != 0:
        raise RuntimeError(f"{label} failed (exit {code}). Log: {log}")
    print(f"{label.upper()} SUCCESSFUL", flush=True)


def setup():
    check_layout()
    check_output()
    stream_command(["bash", str(SETUP)], "setup_colab_l4")


# modal_app._checkpoint_status: the saved model must use the same scene and resolution; restore latest.pth from the
# newest iteration_*.pth when it is missing.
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
print(f'== {model.name}', flush=True)
for phase, label in (('interface', 'Phase I'), ('reflection', 'Phase II')):
    latest = model / phase / 'latest.pth'
    if not checkpoints[phase]:
        print(f'{label}: no checkpoint yet; this phase starts after its prerequisites', flush=True)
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


def activated(script):
    return ["bash", "-c", f'set -euo pipefail\nsource "$VIGOR_REPO/setup_colab_l4.sh" --activate-only\n{script}']


def check():
    check_layout()
    check_output()
    lines = ['bash "$VIGOR_REPO/setup_colab_l4.sh" --check']
    for name in pending():
        source, model, resolution, _, _ = SCENES[name]
        lines.append(f"python - output/{model} {shlex.quote(str(DATA / source))} {resolution} <<'PY'\n{CHECKPOINTS}\nPY")
    stream_command(activated("\n".join(lines)), "check_colab_l4")


def run():
    check_layout()
    check_output()
    failed = []
    for name in pending():
        source, model, resolution, scene_args, _ = SCENES[name]
        command = (f"python -u train.py -s {shlex.quote(str(DATA / source))} -m output/{model} -r {resolution} "
                   f"--checkpoint_interval {CHECKPOINT_INTERVAL} {scene_args}")
        print(f"\n=== {name}: {command}", flush=True)
        # train.py chains Phase I (-a, sweep, -b), glass extraction, Phase II, the joint stage, test renders and
        # metrics, skipping finished steps and resuming interrupted ones.
        try:
            stream_command(activated(command), f"train_colab_l4_{name}")
        except RuntimeError as error:  # the next scene still runs, as in modal_app.py
            print(f"{name}: FAILED ({error})", flush=True)
            failed.append(name)
    results()
    if failed:
        raise RuntimeError(f"incomplete: {', '.join(failed)} (run setup.sh again to resume)")
    print("RUN SUCCESSFUL", flush=True)


def _process_info(pid):
    try:
        root = Path("/proc") / str(pid)
        fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
        command = [os.fsdecode(part) for part in (root / "cmdline").read_bytes().split(b"\0") if part]
        return {"ppid": int(fields[1]), "start": fields[19], "state": fields[0],
                "command": command, "cwd": Path(os.readlink(str(root / "cwd"))).resolve()}
    except (OSError, ValueError, IndexError):
        return None


def stop():
    scripts = {"train.py", "train_interface.py", "train_reflection.py", "train_joint.py", "render.py", "metrics.py",
               "setup_colab_l4.sh"}
    records = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit() and int(path.name) not in (1, os.getpid()):
            info = _process_info(int(path.name))
            if info is not None:
                records[int(path.name)] = info
    targets = {pid for pid, info in records.items() if info["cwd"] == REPO.resolve()
               and any(Path(arg).name in scripts for arg in info["command"][1:4])}
    while True:
        descendants = {pid for pid, info in records.items() if info["ppid"] in targets}
        if descendants.issubset(targets):
            break
        targets.update(descendants)
    if not targets:
        print("No VIGOR-GS training/setup processes are running.", flush=True)
        return

    def alive(pid):
        info = _process_info(pid)
        return info is not None and info["start"] == records[pid]["start"] and info["state"] != "Z"

    for pid in sorted(targets):
        if alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 30
    while any(alive(pid) for pid in targets) and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid in targets:
        if alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    print("Stopped VIGOR-GS processes: " + ", ".join(map(str, sorted(targets))), flush=True)


def results():
    require_drive()
    for name in selected():
        path = RESULTS / "output" / SCENES[name][1] / "results.json"
        if path.is_file():
            print(f"{name}: {path.relative_to(RESULTS)}", flush=True)
            print(json.dumps(json.loads(path.read_text()), indent=1), flush=True)
        else:
            print(f"{name}: no results.json yet", flush=True)


if __name__ == "__main__":
    action = os.environ.get("VIGOR_COLAB_STEP", "")
    actions = {"prepare": prepare, "setup": setup, "check": check, "run": run, "stop": stop, "results": results}
    if action not in actions:
        raise ValueError("Set --env VIGOR_COLAB_STEP=prepare|setup|check|run|stop|results in colab exec.")
    actions[action]()
