#!/usr/bin/env bash
# VIGOR-GS / NVIDIA L4 (SM 8.9) on Colab: environment install, verification and activation.
# VIGOR_GPU=T4 builds the same stack for a Colab T4 (SM 7.5) instead (ablations.sh); the default is L4.
# The same stack as the lab GPU and modal_app.py, so the Modal checkpoints resume unchanged:
#   Python 3.11, CUDA toolkit 12.8 (conda), torch 2.9.1 + torchvision 0.24.1 (cu128), gsplat 1.5.3 built ahead of
#   time for sm_89, simple-knn, diff-surfel-anych (in place), and the package pins of modal_app.py.
# Colab's own Python and torch are not used (2026-11: Python 3.13, torch 2.14 cu130, which gsplat 1.5.3 does not
# build against). Everything lives in /content/miniforge3, so a new Colab VM installs it again (about 15-20 minutes).
#
#   bash   /user-data/Lighting_GS/vigor_gs_quan_dang/setup_colab_l4.sh                  install (skipped when ready)
#   source /user-data/Lighting_GS/vigor_gs_quan_dang/setup_colab_l4.sh --activate-only  activate for training
#   bash   /user-data/Lighting_GS/vigor_gs_quan_dang/setup_colab_l4.sh --check          verify only

VIGOR_REPO="${VIGOR_REPO:-/user-data/Lighting_GS/vigor_gs_quan_dang}"
VIGOR_DATA="${VIGOR_DATA:-/user-data/Lighting_GS/vigor_gs_data}"
VIGOR_CONDA_ROOT="${VIGOR_CONDA_ROOT:-/content/miniforge3}"
VIGOR_ENV_PREFIX="$VIGOR_CONDA_ROOT/envs/vigor_gs"
VIGOR_GPU="${VIGOR_GPU:-L4}"
case "$VIGOR_GPU" in
  L4) VIGOR_CUDA_ARCH=8.9 ;;
  T4) VIGOR_CUDA_ARCH=7.5 ;;
  *) echo "Unsupported VIGOR_GPU=$VIGOR_GPU (L4 or T4)" >&2; return 2 2>/dev/null || exit 2 ;;
esac

_vigor_prepend() {
  local name="$1" directory="$2" current
  [[ -d "$directory" ]] || return 0
  current="${!name:-}"
  case ":$current:" in
    *":$directory:"*) ;;
    *) printf -v "$name" '%s' "$directory${current:+:$current}"; export "$name" ;;
  esac
}

_vigor_build_env() {
  export VIGOR_REPO VIGOR_DATA VIGOR_CONDA_ROOT VIGOR_ENV_PREFIX VIGOR_GPU VIGOR_CUDA_ARCH
  export CUDA_HOME="$VIGOR_ENV_PREFIX" CUDACXX="$VIGOR_ENV_PREFIX/bin/nvcc"
  # CUDA 12.8 supports the VM's GCC 13; the extensions are compiled with it.
  export CC=gcc CXX=g++ CUDAARCHS="${VIGOR_CUDA_ARCH/./}" TORCH_CUDA_ARCH_LIST="$VIGOR_CUDA_ARCH"
  export MAX_JOBS="${MAX_JOBS:-$(nproc)}" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
  # as modal_app.py; torch 2.9 reads PYTORCH_ALLOC_CONF (the old name alone prints a deprecation warning)
  export PYTORCH_ALLOC_CONF=expandable_segments:True PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export TORCH_HOME=/content/.cache/torch                    # LPIPS VGG weights
  unset PYTHONPATH
  _vigor_prepend PATH "$VIGOR_ENV_PREFIX/bin"
  _vigor_prepend LD_LIBRARY_PATH "$VIGOR_ENV_PREFIX/lib/python3.11/site-packages/torch/lib"
  _vigor_prepend LD_LIBRARY_PATH "$VIGOR_ENV_PREFIX/lib"
  _vigor_prepend LD_LIBRARY_PATH "$CUDA_HOME/targets/x86_64-linux/lib"
  _vigor_prepend CPATH "$CUDA_HOME/targets/x86_64-linux/include"
  _vigor_prepend LIBRARY_PATH "$CUDA_HOME/targets/x86_64-linux/lib"
  _vigor_prepend LIBRARY_PATH "$CUDA_HOME/targets/x86_64-linux/lib/stubs"
  _vigor_prepend LIBRARY_PATH "$CUDA_HOME/lib/stubs"
}

_vigor_verify() (
  set -euo pipefail
  _vigor_build_env
  cd "$VIGOR_REPO"
  python - <<'PY'
from pathlib import Path
import os, sys
import torch, torchvision, numpy
import cv2, scipy, PIL, plyfile, tqdm, matplotlib
assert sys.version_info[:2] == (3, 11), sys.version
assert torch.__version__.split('+')[0] == '2.9.1', torch.__version__
assert torchvision.__version__.split('+')[0] == '0.24.1', torchvision.__version__
assert torch.version.cuda == '12.8', torch.version.cuda
assert numpy.__version__ == '1.26.4', numpy.__version__
assert torch.cuda.is_available(), 'CUDA unavailable'
gpu = os.environ.get('VIGOR_GPU', 'L4')
assert torch.cuda.get_device_capability(0) == {'L4': (8, 9), 'T4': (7, 5)}[gpu], torch.cuda.get_device_capability(0)
assert gpu in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
import gaussian_renderer  # puts this checkout's in-place renderer first on sys.path
import diff_surfel_anych
from diff_surfel_anych import GaussianRasterizer, render_reflected_rays
assert Path(diff_surfel_anych.__file__).resolve().is_relative_to(Path('submodules/diff-surfel-anych').resolve())
from simple_knn._C import distCUDA2
assert torch.isfinite(distCUDA2(torch.rand(32, 3, device='cuda'))).all()
import gsplat
from gsplat import csrc, rasterization  # the ahead-of-time build (no JIT)
assert gsplat.__version__ == '1.5.3', gsplat.__version__
n = 256
means = torch.randn(n, 3, device='cuda') * 0.3 + torch.tensor([0.0, 0.0, 3.0], device='cuda')
colors = torch.rand(n, 3, device='cuda', requires_grad=True)
image, _, _ = rasterization(means, torch.nn.functional.normalize(torch.randn(n, 4, device='cuda'), dim=-1),
                            torch.full((n, 3), 0.05, device='cuda'), torch.full((n,), 0.5, device='cuda'), colors,
                            torch.eye(4, device='cuda')[None],
                            torch.tensor([[[100.0, 0, 32], [0, 100.0, 32], [0, 0, 1]]], device='cuda'), 64, 64, packed=False)
image.sum().backward()
assert torch.isfinite(image).all() and colors.grad.abs().sum() > 0
import train, render, metrics
from scene.dataset_readers import readVigorSceneInfo
data = Path(os.environ['VIGOR_DATA'])
for scene in ('WayveScene101/scene_001', '3D-FRONT-T/scene_1'):
    if (data / scene / 'colmap').is_dir():
        info = readVigorSceneInfo(str(data / scene), ignore_clean_images=True, init_points=32)
        assert len(info.train_cameras) > 0 and len(info.test_cameras) > 0
        print(f'inputs ready: {scene} ({len(info.train_cameras)} train / {len(info.test_cameras)} test)', flush=True)
print('VIGOR-GS CUDA stack ready:', torch.cuda.get_device_name(0), 'torch', torch.__version__, 'gsplat', gsplat.__version__, flush=True)
PY
)

_vigor_install() (
  set -euo pipefail
  [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]]
  cd "$VIGOR_REPO"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$VIGOR_GPU" || {
    echo "This installer requires a Colab NVIDIA $VIGOR_GPU session (VIGOR_GPU=$VIGOR_GPU)." >&2; exit 1;
  }
  if [[ -x "$VIGOR_ENV_PREFIX/bin/python" ]] && _vigor_verify; then
    echo 'Environment already installed and verified.'
    exit 0
  fi
  mkdir -p "$VIGOR_REPO/.tmp" "$VIGOR_REPO/.cache"
  export TMPDIR="$VIGOR_REPO/.tmp"
  if [[ ! -x "$VIGOR_CONDA_ROOT/bin/conda" ]]; then
    [[ ! -e "$VIGOR_CONDA_ROOT" ]] || {
      echo "Incomplete Miniforge: $VIGOR_CONDA_ROOT; preserve/rename it before retrying." >&2; exit 1;
    }
    curl -fsSL --retry 3 -o "$TMPDIR/miniforge.sh" \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    bash "$TMPDIR/miniforge.sh" -b -p "$VIGOR_CONDA_ROOT"
  fi
  export CONDA_PKGS_DIRS="$VIGOR_CONDA_ROOT/pkgs"
  local conda_bin="$VIGOR_CONDA_ROOT/bin/conda"
  if [[ ! -f "$VIGOR_ENV_PREFIX/conda-meta/history" ]]; then
    [[ ! -e "$VIGOR_ENV_PREFIX" ]] || {
      echo "Incomplete env: $VIGOR_ENV_PREFIX; preserve/rename it before retrying." >&2; exit 1;
    }
    "$conda_bin" create -y --override-channels -c conda-forge -p "$VIGOR_ENV_PREFIX" python=3.11 pip
  fi
  if ! "$VIGOR_ENV_PREFIX/bin/nvcc" --version 2>/dev/null | grep -q 'release 12\.8'; then
    "$conda_bin" install -y --override-channels \
      -c nvidia/label/cuda-12.8.1 -c nvidia -c conda-forge \
      -p "$VIGOR_ENV_PREFIX" cuda-toolkit=12.8
  fi
  _vigor_build_env
  # The pins of modal_app.py (the lab stack).
  python -m pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128
  python -m pip install --no-cache-dir numpy==1.26.4 opencv-python-headless==4.11.0.86 plyfile==1.1.3 \
    scipy==1.17.1 matplotlib==3.11.2 pillow==13.0.0 tqdm==4.70.1 pytest==9.2.0 jaxtyping==0.3.11 rich==15.0.0 \
    ninja==1.13.2 'setuptools<82' wheel
  # gsplat's PyPI wheel is pure Python and would JIT-compile on first use; the sdist compiles gsplat.csrc now.
  python -m pip install -v --no-cache-dir --no-build-isolation --no-binary gsplat gsplat==1.5.3
  local extension build stamp
  stamp="$(date -u +%Y%m%d_%H%M%S_%N)"
  for extension in simple-knn diff-surfel-anych; do
    build="$VIGOR_REPO/submodules/$extension/build"
    if [[ -e "$build" ]]; then
      mv -- "$build" "${build}.before-l4-${stamp}"
    fi
  done
  python -m pip install -v --no-cache-dir --no-build-isolation --no-deps \
    --force-reinstall "$VIGOR_REPO/submodules/simple-knn"
  # VIGOR-GS must load its own renderer, including the reflected-ray CUDA kernels.
  (cd submodules/diff-surfel-anych && python setup.py build_ext --inplace --force)
  _vigor_verify
  # Fetch the metric weights before the long training job starts.
  python - <<'PY'
from lpipsPyTorch import LPIPS
import torch
with torch.no_grad():
    metric = LPIPS(net_type='vgg').cuda().eval()
    image = torch.zeros(1, 3, 64, 64, device='cuda')
    assert torch.isfinite(metric(image, image)).all()
print('LPIPS VGG ready.', flush=True)
PY
  python -m pip freeze > "$VIGOR_REPO/.cache/colab_l4_packages.txt"
)

_vigor_main() {
  case "${1:-}" in
    --activate-only)
      [[ -x "$VIGOR_ENV_PREFIX/bin/python" && -x "$VIGOR_ENV_PREFIX/bin/nvcc" ]] || {
        echo 'Run setup_colab_l4.sh first.' >&2; return 1;
      }
      _vigor_build_env
      cd "$VIGOR_REPO"
      ;;
    --check) _vigor_verify ;;
    '') _vigor_install ;;
    *) echo 'Usage: bash setup_colab_l4.sh [--check]; source setup_colab_l4.sh --activate-only' >&2; return 2 ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  _vigor_main "$@"
else
  set -euo pipefail
  _vigor_main "$@"
fi
