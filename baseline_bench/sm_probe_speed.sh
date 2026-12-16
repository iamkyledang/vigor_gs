#!/bin/bash
# usage: [TORCH_EXT=dir] run_probe.sh <model_dir> <seconds> <log>
source /user-data/Lighting_GS/vigor_gs_quan_dang/setup_lab_gpu.sh --activate-only >/dev/null
export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export TMPDIR=/user-data/baseline_bench/sm_probe/tmp TORCH_EXTENSIONS_DIR=${TORCH_EXT:-/user-data/baseline_bench/torch_extensions/spectromotion}
# cpp_extension.load does not put the build dir on sys.path; SpectroMotion imports the plugins by name
export PYTHONPATH="$TORCH_EXTENSIONS_DIR/renderutils_plugin:$TORCH_EXTENSIONS_DIR/nvdiffrast_plugin${PYTHONPATH:+:$PYTHONPATH}"
cd /user-data/Lighting_GS/baselines_code/SpectroMotion
timeout --signal=INT "$2" /user-data/baseline_bench/envs/spectromotion/bin/python run_wayvescene.py --_stage train.py \
  -s /user-data/Lighting_GS/datasets/WayveScene101/scene_001 -m "$1" --eval --load2gpu_on_the_fly -r 2 \
  --deform_chunk_size 65536 --checkpoint_interval 1000 --resume auto > "$3" 2>&1
echo "PROBE_EXIT $?" >> "$3"
