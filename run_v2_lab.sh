#!/usr/bin/env bash
# VIGOR-GS v2 (residual G_R, virtual camera off) on the lab GPU, in the foreground: run it inside tmux, on the lab.
#
#   cd /user-data/Lighting_GS_ablations/vigor_gs_quan_dang && bash run_v2_lab.sh
#
# The 6 runs: residual_lambda0 on vsgd, wayve, 3dfront, then residual_ramp on vsgd, wayve, 3dfront, the main-experiment
# configuration (ablations.py --profile lab_main: 30k / 30k / 9k, caps 1M / 500k, -r 1 / 2 / 1), every run trained
# from scratch. What the Google Cloud VM trained (vsgd/residual_lambda0: Phase I and the start of Phase II) is pulled
# from Drive and resumed from its checkpoint; finished runs are skipped. Results go to
# gdrive:DACN_HK261/results/vigor_gs/output/vigor_gs_v2 every 15 minutes and at the end (lab folder /user-data/vigor_gs_v2).
#
# Ctrl+C stops the run cleanly: the training is stopped, what it wrote is copied to Drive, then the script ends.
# Running the same command again resumes from the latest checkpoints (latest.pth, every 1000 iterations).
# The log is also written to /user-data/vigor_gs_v2/jobs/run.log. No step has a time limit.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")"

export LAB_CODE="$PWD"
export LAB_ENV_REPO="${LAB_ENV_REPO:-/user-data/Lighting_GS/vigor_gs_quan_dang}"
export LAB_DATA="${LAB_DATA:-/user-data/Lighting_GS/vigor_gs_data}"
export LAB_OUT="${LAB_OUT:-/user-data/vigor_gs_v2}"
export DRIVE_ROOT="${DRIVE_ROOT:-gdrive:DACN_HK261/results/vigor_gs/output/vigor_gs_v2}"
export PROFILE=lab_main
export ABLATION_ARGS="${ABLATION_ARGS:---only residual_lambda0,residual_ramp --scenes vsgd,wayve,3dfront --order variant}"
export PUSH_MINUTES="${PUSH_MINUTES:-15}"
export JOB=run

say() { printf '[%s] %s\n' "$(date -u '+%H:%M:%S UTC')" "$*"; }

# One GPU job at a time: the training of the ExODE-GS ablations (or another VIGOR-GS run) must have finished. Only the
# Python training processes count: a wrapper still copying its results to Drive (rclone) does not use the GPU.
busy="$(pgrep -af '[p]ython.*(ablations_causal|ablations_exode|train_refiner|run_exode)|[a]blations\.py --profile' || true)"
if [[ -n "$busy" ]]; then
  echo "Another training job is still running on this GPU; start this one when it has finished:" >&2
  printf '%s\n' "$busy" | cut -c1-160 >&2
  exit 1
fi

JOBS="$LAB_OUT/jobs"
mkdir -p "$JOBS"
echo $$ > "$JOBS/run.pid"
rm -f "$JOBS/run.exit"
printf '\n===== run_v2_lab.sh started %s =====\n' "$(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> "$JOBS/run.log"  # a restart appends
say "VIGOR-GS v2 on the lab: $ABLATION_ARGS (profile $PROFILE) -> $DRIVE_ROOT"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h "$LAB_OUT" | tail -1

# The worker of ablations_lab_gpu.sh, in the foreground: Drive -> lab, configs pointed at the lab, ablations.py, Drive
# copies every PUSH_MINUTES and at the end. hami_filter.py drops the GPU sharing layer's "[HAMI-core ERROR ...]
# Device 0 OOM" lines (PyTorch frees its cache and retries; harmless noise). The filter and tee ignore Ctrl+C so the
# final Drive copy is still printed and logged.
code=0
bash ablations_lab_gpu.sh lab_work 2>&1 | ( trap '' INT; exec python3 -u hami_filter.py ) | ( trap '' INT; exec tee -a "$JOBS/run.log" ) || code=$?
echo "$code" > "$JOBS/run.exit"
say "run_v2_lab.sh ended with exit code $code (run the same command again to resume; finished runs are skipped)"
exit "$code"
