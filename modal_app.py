r"""Continue the VIGOR-GS lab runs (setup_lab_gpu.sh) on Modal GPUs, with results mirrored to Google Drive.

Same three scenes, model folders, train.py command and Drive layout as setup_lab_gpu.sh, so a run here resumes
the checkpoints the lab GPU left on Drive and pushes its progress back to the same place:

    gdrive:DACN_HK261/results/vigor_gs/output/<model>   (results)
    gdrive:DACN_HK261/results/vigor_gs/logs/            (train_modal_<scene>_<time>.log)

One-time setup, from this directory (Modal CLI installed, `modal token new` done):
    # 1. scene inputs -> Volume vigor-gs-data (only colmap/ is read; same layout as vigor_gs_data/)
    modal volume put vigor-gs-data ../vigor_gs_data/VSGD/0758/colmap /VSGD/0758/colmap
    modal volume put vigor-gs-data ../vigor_gs_data/3D-FRONT-T/scene_1/colmap /3D-FRONT-T/scene_1/colmap
    modal volume put vigor-gs-data ../vigor_gs_data/WayveScene101/scene_001/colmap /WayveScene101/scene_001/colmap
    # 2. the Drive remote of this machine's rclone -> Secret vigor-gs-rclone (only the [gdrive] section)
    modal secret create vigor-gs-rclone RCLONE_CONF="$(awk '/^\[/{f=($0=="[gdrive]")} f' ~/.config/rclone/rclone.conf)"

Run. The scenes run one after another, in the order given (default VSGD -> WayveScene101 -> 3D-FRONT-T), each in its
own L4 container (24 GB): train (Phase I, glass, Phase II, joint) -> render the test views -> metrics (PSNR, SSIM, LPIPS,
PSNR-M, SSIM-M, LPIPS-M, FPS in <model>/results.json). A scene that fails is reported and the next one starts. The run
lives as long as this terminal: closing it, Ctrl+C or losing the connection stops the container (the last sync is
kept, and the same command resumes from it; finished scenes are skipped quickly):
    modal run modal_app.py                                            # default scenes (DEFAULT_SCENES), in order
    modal run modal_app.py --scenes vsgd_0758_v2                      # one scene
    modal run modal_app.py --gpu L40S --scenes 3dfrontt_scene_1_v2    # another GPU type
    modal run modal_app.py --check                                    # build + GPU/extension check, no training
    modal run modal_app.py::status                                    # progress of every model on the Volume

How results survive (as on the lab GPU): the model folders live on the Volume vigor-gs-output. At start the
scene's folder is pulled from Drive (rclone copy --update, so the newer copy wins); every --sync-minutes and on
exit the Volume is committed and the folder is pushed back to Drive, then verified (size check). A crashed,
timed-out or preempted container therefore loses at most --sync-minutes of work, and re-running the same command
resumes from the last checkpoint (train.py skips finished phases and resumes interrupted ones).

Paths: the saved config.json of every model holds /user-data/Lighting_GS/vigor_gs_data/<scene> and later steps
read the scene from it, so the container reproduces the lab layout exactly (repo, data and output at the same
absolute paths as on the lab GPU).
"""

import pathlib
import shlex

import modal

REPO_DIR = pathlib.Path(__file__).resolve().parent

# The lab layout (setup_lab_gpu.sh: VIGOR_WORK=/user-data).
WORKSPACE = "/user-data/Lighting_GS"
REMOTE_REPO = f"{WORKSPACE}/vigor_gs_quan_dang"
DATA_ROOT = f"{WORKSPACE}/vigor_gs_data"                 # Volume vigor-gs-data
RESULTS_ROOT = "/user-data/vigor_gs_results_v2"          # Volume vigor-gs-output
RESULTS_LOCAL = f"{RESULTS_ROOT}/output"                 # <repo>/output links here, as on the lab GPU
LOGS_LOCAL = f"{RESULTS_ROOT}/logs"
DRIVE_ROOT = "gdrive:DACN_HK261/results/vigor_gs"
DRIVE_RESULTS = f"{DRIVE_ROOT}/output"
DRIVE_LOGS = f"{DRIVE_ROOT}/logs"
RCLONE_VERSION = "v1.68.2"
# output/other/ on Drive holds earlier runs: never pulled or pushed (setup_lab_gpu.sh _vigor_filters).
RCLONE_FILTERS = ["--exclude", "*.tmp", "--exclude", "*.resume.tmp", "--exclude", "other/**"]

# name -> (scene source relative to DATA_ROOT, model folder under output/, resolution, extra train.py args).
# Identical to VIGOR_SCENES in setup_lab_gpu.sh.
SCENES = {
    "vsgd_0758_v2": ("VSGD/0758", "vsgd_0758_r1_v2", 1, "--max_tile_entries 2000000000"),
    "wayvescene101_scene_001_v2": ("WayveScene101/scene_001", "wayvescene101_scene_001_r2_v2", 2,
                                   "--max_tile_entries 2000000000"),
    "3dfrontt_scene_1_v2": ("3D-FRONT-T/scene_1", "3dfrontt_scene_1_r1_v2", 1, "--max_tile_entries 2000000000"),
}
# 2026-11-24: Wayve restarts from scratch (its lab model was deleted from Drive): its Phase I-a checkpoint at 15k was
# saved right after a presence reset, so the glass patches were rejected. train_interface.py no longer resets on the
# last iteration of a run.
DEFAULT_SCENES = "vsgd_0758_v2,wayvescene101_scene_001_v2,3dfrontt_scene_1_v2"

app = modal.App("vigor-gs")
data_volume = modal.Volume.from_name("vigor-gs-data", create_if_missing=True)
output_volume = modal.Volume.from_name("vigor-gs-output", create_if_missing=True)
rclone_secret = modal.Secret.from_name("vigor-gs-rclone", required_keys=["RCLONE_CONF"])

_BUILD_IGNORE = ["**/build/**", "**/*.so", "**/*.egg-info/**", "**/__pycache__/**", "**/*.pyc"]

# The lab stack (setup_lab_gpu.sh / packages_lab_*.txt): Python 3.11, torch 2.9.1 cu128, gsplat 1.5.3.
# CUDA extensions are compiled here for T4 (7.5), A100 (8.0), L4/L40S (8.9) and H100 (9.0); no GPU is needed to build.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .env({"DEBIAN_FRONTEND": "noninteractive", "TZ": "Etc/UTC"})
    .apt_install("git", "build-essential", "curl", "unzip", "ca-certificates", "libgl1", "libglib2.0-0")
    .run_commands(
        f"curl -fsSL -o /tmp/rclone.zip https://downloads.rclone.org/{RCLONE_VERSION}/rclone-{RCLONE_VERSION}-linux-amd64.zip",
        f"unzip -q -j /tmp/rclone.zip rclone-{RCLONE_VERSION}-linux-amd64/rclone -d /usr/local/bin && rm /tmp/rclone.zip",
        "rclone version | head -1",
    )
    .pip_install("torch==2.9.1", "torchvision==0.24.1", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "numpy==1.26.4", "opencv-python-headless==4.11.0.86", "plyfile==1.1.3", "scipy==1.17.1",
        "matplotlib==3.11.2", "pillow==13.0.0", "tqdm==4.70.1", "pytest==9.2.0",
        "jaxtyping==0.3.11", "rich==15.0.0", "ninja==1.13.2", "setuptools<82", "wheel",
    )
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "TORCH_CUDA_ARCH_LIST": "7.5;8.0;8.9;9.0",
        "MAX_JOBS": "4",
        # Modal's add_python interpreter was built with clang, so setuptools would link the extensions with clang++,
        # which this image does not have: compile and link with the image's GNU toolchain (gcc 11) instead.
        "CC": "gcc",
        "CXX": "g++",
        "LDSHARED": "gcc -pthread -shared",
        "LDCXXSHARED": "g++ -pthread -shared",
    })
    # gsplat's PyPI wheel is pure Python and JIT-compiles on first use (as the lab GPU did); building the sdist
    # compiles gsplat.csrc once into the image instead of on every container start.
    .run_commands("pip install -v --no-build-isolation --no-binary gsplat gsplat==1.5.3")
    .add_local_dir(REPO_DIR / "submodules", f"{REMOTE_REPO}/submodules", copy=True, ignore=_BUILD_IGNORE)
    .run_commands(
        f"pip install --no-build-isolation --no-deps {REMOTE_REPO}/submodules/simple-knn",
        f"cd {REMOTE_REPO}/submodules/diff-surfel-anych && python setup.py build_ext --inplace",
    )
    .env({
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "MPLBACKEND": "Agg",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",   # less fragmentation in GPU memory
        "TORCH_HOME": f"{RESULTS_ROOT}/.cache/torch",   # LPIPS VGG weights, kept on the Volume
        "RCLONE_CONFIG": "/tmp/rclone/rclone.conf",
    })
    # The code is added at container start (not baked in), so editing it does not rebuild the CUDA extensions.
    .add_local_dir(
        REPO_DIR, REMOTE_REPO,
        ignore=["output", "output/**", "submodules/**", ".cache/**", ".conda/**", ".git/**", ".pytest_cache/**",
                "**/__pycache__/**", "**/*.pyc", "**/*.so", "*.tar.gz"],
    )
)

GPU_FUNCTION = dict(
    image=image,
    gpu="L4",
    cpu=8,
    memory=49152,
    volumes={DATA_ROOT: data_volume, RESULTS_ROOT: output_volume},
    secrets=[rclone_secret],
    timeout=24 * 60 * 60,   # Modal's maximum; a longer run resumes from its checkpoints on the next launch
)


# ---------------------------------------------------------------- helpers (run inside the container)
def _rclone(*args, check=True):
    import subprocess

    command = ["rclone", *args]
    print("+ " + shlex.join(command), flush=True)
    return subprocess.run(command, check=check).returncode


def _setup_rclone():
    import os

    path = pathlib.Path(os.environ["RCLONE_CONFIG"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(os.environ["RCLONE_CONF"].strip() + "\n")
    path.chmod(0o600)
    if _rclone("lsd", DRIVE_ROOT, "--max-depth", "1", check=False) != 0:
        raise RuntimeError(f"rclone cannot reach {DRIVE_ROOT}: check the vigor-gs-rclone secret (RCLONE_CONF).")


def _pull(model):
    """Drive -> Volume for one model folder (setup_lab_gpu.sh _vigor_pull); the newer copy of a file wins."""
    import subprocess

    exists = subprocess.run(["rclone", "lsf", f"{DRIVE_RESULTS}/{model}", "--max-depth", "1"],
                            capture_output=True, text=True)
    if exists.returncode != 0 or not exists.stdout.strip():
        print(f"No results for {model} on Drive yet: starting from scratch.", flush=True)
        return
    _rclone("copy", f"{DRIVE_RESULTS}/{model}", f"{RESULTS_LOCAL}/{model}", "--update", "--transfers", "4",
            "--drive-chunk-size", "64M", *RCLONE_FILTERS, "--stats", "30s", "--stats-one-line")
    output_volume.commit()


def _push(model, verify=False):
    """Volume -> Drive for one model folder and the logs (setup_lab_gpu.sh _vigor_push / _vigor_verify_drive)."""
    output_volume.commit()
    rc = _rclone("copy", f"{RESULTS_LOCAL}/{model}", f"{DRIVE_RESULTS}/{model}", "--update", "--transfers", "4",
                 "--drive-chunk-size", "64M", "--retries", "5", *RCLONE_FILTERS, "--stats", "60s",
                 "--stats-one-line", check=False)
    _rclone("copy", LOGS_LOCAL, DRIVE_LOGS, "--update", "--transfers", "2", "--retries", "5", check=False)
    if verify:
        ok = _rclone("check", f"{RESULTS_LOCAL}/{model}", f"{DRIVE_RESULTS}/{model}", "--one-way", "--size-only",
                     *RCLONE_FILTERS, check=False) == 0
        print("DRIVE COPY VERIFIED" if ok else "WARNING: the Drive copy differs from the Volume", flush=True)
        return rc == 0 and ok
    return rc == 0


def _link_output():
    import os

    pathlib.Path(RESULTS_LOCAL).mkdir(parents=True, exist_ok=True)
    pathlib.Path(LOGS_LOCAL).mkdir(parents=True, exist_ok=True)
    output = pathlib.Path(REMOTE_REPO) / "output"
    if output.is_symlink() or output.exists():
        if output.resolve() == pathlib.Path(RESULTS_LOCAL).resolve():
            return
        raise RuntimeError(f"{output} exists and is not the results link")
    os.symlink(RESULTS_LOCAL, output)


def _verify_environment(scene):
    """GPU, extensions and scene inputs (setup_lab_gpu.sh _vigor_verify), in a child process like train.py."""
    import subprocess
    import sys

    code = r"""
import os, sys, torch
from pathlib import Path
assert torch.cuda.is_available(), 'CUDA unavailable'
arch = 'sm_%d%d' % torch.cuda.get_device_capability()
print('GPU:', torch.cuda.get_device_name(), arch, 'torch', torch.__version__, 'cuda', torch.version.cuda, flush=True)
import gaussian_renderer  # puts the in-place diff_surfel_anych build first on sys.path
import diff_surfel_anych
from diff_surfel_anych import GaussianRasterizer, render_reflected_rays
assert Path(diff_surfel_anych.__file__).resolve().is_relative_to(Path('submodules/diff-surfel-anych').resolve())
from simple_knn._C import distCUDA2
assert torch.isfinite(distCUDA2(torch.rand(32, 3, device='cuda'))).all()
import gsplat
from gsplat import csrc  # the ahead-of-time build (no JIT)
from gsplat import rasterization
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
from scene.dataset_readers import readVigorSceneInfo
info = readVigorSceneInfo(sys.argv[1], init_points=32)
assert len(info.train_cameras) > 0 and len(info.test_cameras) > 0
print('inputs ready:', sys.argv[1], len(info.train_cameras), 'train /', len(info.test_cameras), 'test', flush=True)
"""
    subprocess.run([sys.executable, "-c", code, scene], check=True, cwd=REMOTE_REPO)


def _check_inputs(scene):
    for part in ("images", "sparse/0", "frames.json", "masks", "clean_image"):
        if not (pathlib.Path(scene) / "colmap" / part).exists():
            raise FileNotFoundError(f"missing scene input {scene}/colmap/{part}: upload it to the vigor-gs-data Volume "
                                    "(see the top of modal_app.py)")


def _checkpoint_status(model_path, scene, resolution):
    """setup_lab_gpu.sh _vigor_checkpoint_status: same scene and resolution as the saved model; restore latest.pth
    from the newest iteration_*.pth when it is missing. Scenes are compared by <dataset>/<scene id> only."""
    import json
    import os
    import shutil
    import sys

    sys.path.insert(0, REMOTE_REPO)
    from utils.checkpoint_utils import load_checkpoint

    model = pathlib.Path(model_path)
    identity = lambda p: pathlib.Path(p).parts[-2:]  # noqa: E731
    checkpoints = {phase: [p for p in (model / phase).glob("iteration_*.pth")
                           if p.stem.removeprefix("iteration_").isdigit()] for phase in ("interface", "reflection")}
    for phase in checkpoints:
        if (model / phase / "latest.pth").is_file():
            checkpoints[phase].append(model / phase / "latest.pth")
    if checkpoints["reflection"] and not checkpoints["interface"]:
        raise RuntimeError("Phase II checkpoint exists without its required Phase I checkpoint.")
    config = model / "config.json"
    if any(checkpoints.values()) and not config.is_file():
        raise FileNotFoundError(f"Saved checkpoints require the original model config: {config}")
    if config.is_file():
        saved = json.loads(config.read_text())
        if saved.get("resolution") != resolution or identity(saved.get("source_path", "")) != identity(scene):
            raise RuntimeError(f"Existing model uses different inputs or resolution: {config}")
    for phase, label in (("interface", "Phase I"), ("reflection", "Phase II")):
        latest = model / phase / "latest.pth"
        if not checkpoints[phase]:
            print(f"{label}: no checkpoint yet; this phase starts after its prerequisites.", flush=True)
            continue
        source = latest if latest.is_file() else max(checkpoints[phase],
                                                     key=lambda p: int(p.stem.removeprefix("iteration_")))
        state = load_checkpoint(str(source))
        if source != latest:
            temporary = latest.with_name("latest.pth.resume.tmp")
            shutil.copyfile(source, temporary)
            os.replace(temporary, latest)
            print(f"{label}: restored latest.pth from {source.name}", flush=True)
        print(f"{label}: saved iteration {state['iteration']}; train.py resumes or skips it.", flush=True)


def _summary(model):
    import json

    m = pathlib.Path(RESULTS_LOCAL) / model
    results = json.loads((m / "results.json").read_text()) if (m / "results.json").is_file() else None
    return {
        "phase_i": (m / "interface" / "latest.pth").is_file(),
        "glass_accepted": _glass_accepted(m),
        "phase_ii": (m / "reflection" / "latest.pth").is_file(),
        "render": (m / "test").is_dir(),
        "metrics": results is not None,
        "results": results,   # {method: {PSNR, SSIM, LPIPS, PSNR-M, SSIM-M, LPIPS-M, PSNR out-of-mask, FPS}}
    }


def _glass_accepted(m):
    import json

    try:
        return json.loads((m / "glass_geometry.json").read_text()).get("accepted")
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- Modal functions
@app.function(**GPU_FUNCTION)
def run_scene(name: str, extra_args: str = "", sync_minutes: int = 10, check: bool = False) -> dict:
    """One scene of setup_lab_gpu.sh `run`: pull, train.py (all phases, render, metrics), periodic + final push."""
    import subprocess
    import sys
    import threading
    import time

    source, model, resolution, scene_args = SCENES[name]
    scene = f"{DATA_ROOT}/{source}"
    _check_inputs(scene)
    _setup_rclone()
    _link_output()
    _verify_environment(scene)
    if check:
        return {"scene": name, "check": "ok"}

    _pull(model)
    _checkpoint_status(f"{RESULTS_LOCAL}/{model}", scene, resolution)

    stop = threading.Event()

    def periodic_sync():
        while not stop.wait(sync_minutes * 60):
            try:
                _push(model)
            except Exception as error:  # a failed sync is retried at the next interval
                print(f"sync failed ({error}); will retry", flush=True)

    syncer = threading.Thread(target=periodic_sync, daemon=True)
    syncer.start()

    log = pathlib.Path(LOGS_LOCAL) / f"train_modal_{name}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.log"
    # train.py chains Phase I (-a, sweep, -b), glass extraction, Phase II, the joint stage, test renders and metrics,
    # skipping finished steps and resuming interrupted ones.
    command = [sys.executable, "-u", "train.py", "-s", scene, "-m", f"output/{model}", "-r", str(resolution),
               "--checkpoint_interval", "1000", *shlex.split(scene_args), *shlex.split(extra_args)]
    print(f"=== {name}: {shlex.join(command)}\nLog: {log}", flush=True)
    returncode = 1
    try:
        with open(log, "w") as handle:
            process = subprocess.Popen(command, cwd=REMOTE_REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            for line in process.stdout:
                sys.stdout.write(line)
                handle.write(line)
            returncode = process.wait()
    finally:
        stop.set()
        syncer.join(timeout=60 * 30)
        synced = _push(model, verify=True)
        summary = {"scene": name, "model": model, "train_returncode": returncode, "drive_synced": synced,
                   **_summary(model)}
        print(f"=== {name} summary: {summary}", flush=True)
    return summary


@app.function(image=image, volumes={RESULTS_ROOT: output_volume}, timeout=600)
def status() -> None:
    """Progress of every model folder on the Volume (last logged iteration of each phase, render, metrics)."""
    import json

    root = pathlib.Path(RESULTS_LOCAL)
    if not root.is_dir():
        print("The vigor-gs-output Volume has no results yet.")
        return
    for model in sorted(p for p in root.iterdir() if p.is_dir()):
        phases = {}
        for phase in ("interface", "reflection", "joint"):
            jsonl = model / phase / "training.jsonl"
            if jsonl.is_file():
                lines = jsonl.read_text().strip().splitlines()
                phases[phase] = json.loads(lines[-1]).get("iteration") if lines else None
        print(f"{model.name:34s} {phases} glass_accepted={_glass_accepted(model)} "
              f"render={(model / 'test').is_dir()} metrics={(model / 'results.json').is_file()}")


@app.local_entrypoint()
def main(scenes: str = DEFAULT_SCENES, gpu: str = "L4", extra_args: str = "", sync_minutes: int = 10,
         check: bool = False):
    names = [s.strip() for s in scenes.split(",") if s.strip()]
    unknown = [s for s in names if s not in SCENES]
    if unknown or not names:
        raise SystemExit(f"unknown scene(s) {unknown}; choose from {', '.join(SCENES)}")
    if sync_minutes < 1:
        raise SystemExit("--sync-minutes must be at least 1")
    shlex.split(extra_args)  # fail here, not on the GPU, on bad quoting

    function = run_scene.with_options(gpu=gpu)
    print(f"Running {' -> '.join(names)} on {gpu}, one scene at a time; results -> {DRIVE_RESULTS}", flush=True)
    failures, table = [], []
    for name in names:  # sequential: the next scene starts when this one has finished (or failed)
        print(f"\n########## {name} ##########", flush=True)
        try:
            result = function.remote(name, extra_args=extra_args, sync_minutes=sync_minutes, check=check)
        except Exception as error:  # the scene's container failed; its last sync is on Drive, go on with the next
            print(f"{name}: FAILED ({type(error).__name__}: {error})", flush=True)
            failures.append(name)
            continue
        if check:
            print(f"{name}: {result}", flush=True)
            continue
        print(f"{name}: train.py exit {result['train_returncode']}, Drive synced: {result['drive_synced']}, "
              f"glass accepted: {result['glass_accepted']}, render: {result['render']}, metrics: {result['metrics']}",
              flush=True)
        if result["train_returncode"] != 0 or not result["metrics"]:
            failures.append(name)
        for method, values in (result["results"] or {}).items():
            table.append((name, method, values))

    if table:
        columns = ("PSNR", "SSIM", "LPIPS", "PSNR-M", "SSIM-M", "LPIPS-M", "FPS")
        print("\n" + f"{'scene':28s} {'method':12s} " + " ".join(f"{c:>8s}" for c in columns))
        for name, method, values in table:
            cells = [values.get(c) for c in columns]
            print(f"{name:28s} {method:12s} " + " ".join(f"{v:8.4f}" if isinstance(v, float) else f"{'-':>8s}"
                                                         for v in cells))
    if failures:
        raise SystemExit(f"incomplete: {', '.join(failures)} (re-run the same command to resume)")
