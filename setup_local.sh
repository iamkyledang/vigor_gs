#!/usr/bin/env bash
# VIGOR-GS on the local laptop: Ubuntu 24.04, RTX 3060 Laptop 6 GB (sm_86), driver 535 (CUDA <= 12.2),
# system CUDA toolkit 11.7 at /usr/local/cuda-11.7, gcc-11 (nvcc 11.7 rejects gcc 13).
#
#   bash setup_local.sh            # create .conda/ and build the CUDA extensions
#   source setup_local.sh --env    # only export the environment (CUDA_HOME, caches, PATH)
#
# The env lives in .conda/ (gitignored). /home is nearly full, so every cache goes to
# ../.cache on the same disk as the repo.
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CACHE="$REPO/../.cache/vigor_local"
mkdir -p "$CACHE"/{conda_pkgs,pip,tmp,torch}

export CUDA_HOME=/usr/local/cuda-11.7
export PATH="$CUDA_HOME/bin:$REPO/.conda/bin:$PATH"
export CC=gcc-11 CXX=g++-11
export TORCH_CUDA_ARCH_LIST=8.6
export CONDA_PKGS_DIRS="$CACHE/conda_pkgs" PIP_CACHE_DIR="$CACHE/pip" TMPDIR="$CACHE/tmp" TORCH_HOME="$CACHE/torch"

if [[ "${1:-}" == --env ]]; then
    return 0 2>/dev/null || exit 0
fi

cd "$REPO"
if [[ ! -x .conda/bin/python ]]; then
    "$HOME/miniconda3/bin/conda" create -y -p .conda python=3.10
fi
# torch cu118 with the system nvcc 11.7: same CUDA major, so torch only warns about the minor version.
.conda/bin/python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
.conda/bin/python -m pip install -r requirements.txt
# torch 2.0.1's cpp_extension imports pkg_resources, which recent setuptools no longer ships.
.conda/bin/python -m pip install "setuptools<70"
.conda/bin/python -m pip install --no-build-isolation submodules/simple-knn
# gsplat: the 3DGS rasterizer of the reflection field (Step 2), built from source against torch 2.0.1 / nvcc 11.7.
.conda/bin/python -m pip install --no-build-isolation "gsplat==1.5.3" "jaxtyping<0.3" "rich>=12" ninja
(cd submodules/diff-surfel-anych && rm -rf build && "$REPO/.conda/bin/python" setup.py build_ext --inplace)
if [[ -d submodules/diff-gaussian-rasterization ]]; then
    .conda/bin/python -m pip install --no-build-isolation submodules/diff-gaussian-rasterization
fi
.conda/bin/python - <<'EOF'
import torch
import simple_knn._C  # noqa: F401
import gaussian_renderer  # noqa: F401  (puts the in-place diff_surfel_anych on sys.path)
import diff_surfel_anych  # noqa: F401
import gsplat
print('gsplat', gsplat.__version__)
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.get_device_name(0))
EOF
echo "Done. Activate with: source setup_local.sh --env"
