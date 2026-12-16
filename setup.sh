#!/usr/bin/env bash
# Run locally: package -> upload -> new L4 session -> mount Drive -> prepare/setup/check/run.
# Continues the Modal run (modal_app.py) on a Colab L4: WayveScene101 -> 3D-FRONT-T (VSGD is finished), resuming the
# checkpoints in MyDrive/DACN_HK261/results/vigor_gs/output/ and writing straight back there (see colab_l4.py).
#   bash setup.sh                                   # the whole flow
#   VIGOR_SCENES=3dfrontt_scene_1_v2 bash setup.sh  # only some scenes
# Afterwards, from this computer:
#   colab --auth oauth2 exec -s vigor-gs-l4 --env VIGOR_COLAB_STEP=results -f colab_l4.py   # results.json
#   colab --auth oauth2 exec -s vigor-gs-l4 --env VIGOR_COLAB_STEP=stop -f colab_l4.py      # stop training
#   colab --auth oauth2 stop -s vigor-gs-l4                                                 # release the VM
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
HELPER="$SCRIPT_DIR/colab_l4.py"
DRIVE_ROOT="gdrive:DACN_HK261/results"
SESSION="${VIGOR_SESSION:-vigor-gs-l4}"
SCENES="${VIGOR_SCENES:-}"

for tool in colab rclone tar gzip; do
  command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 1; }
done
for path in "$HELPER" "$SCRIPT_DIR/setup_colab_l4.sh" "$SCRIPT_DIR/train.py"; do
  [[ -f "$path" ]] || { echo "Missing source: $path" >&2; exit 1; }
done

printf '\n==> VIGOR-GS: package code\n'
mkdir -p "$WORKSPACE/colab_upload"
tar -czf "$WORKSPACE/colab_upload/vigor_gs_quan_dang.tar.gz" -C "$WORKSPACE" \
  --exclude='vigor_gs_quan_dang/output' \
  --exclude='vigor_gs_quan_dang/output_local_*' \
  --exclude='vigor_gs_quan_dang/report' --exclude='vigor_gs_quan_dang/assets' \
  --exclude='*/.git' --exclude='*/.conda' --exclude='*/.cache' --exclude='*/.tmp' \
  --exclude='*/.pytest_cache' --exclude='*/__pycache__' --exclude='*.pyc' --exclude='*.so' \
  --exclude='*.egg-info' --exclude='*/build' --exclude='*/build.before-*' \
  --exclude='*.pth' --exclude='*.ply' --exclude='*.mp4' \
  vigor_gs_quan_dang
ls -lh "$WORKSPACE/colab_upload/vigor_gs_quan_dang.tar.gz"

printf '\n==> VIGOR-GS: upload to Drive\n'
rclone copyto "$WORKSPACE/colab_upload/vigor_gs_quan_dang.tar.gz" \
  "$DRIVE_ROOT/vigor_gs/colab_inputs/vigor_gs_quan_dang.tar.gz" --progress --drive-chunk-size 64M
rclone lsl "$DRIVE_ROOT/vigor_gs/kaggle_inputs" --include 'data_*.tar'

printf '\n==> VIGOR-GS: create L4 session\n'
colab --auth oauth2 new -s "$SESSION" --gpu L4

printf '\n==> VIGOR-GS: mount Drive (complete authorization if prompted)\n'
colab --auth oauth2 drivemount -s "$SESSION"

run_step() {
  local step="$1"
  local timeout="$2"
  printf '\n==> VIGOR-GS: %s\n' "$step"
  colab --auth oauth2 exec -s "$SESSION" --timeout "$timeout" \
    --env "VIGOR_COLAB_STEP=$step" --env "VIGOR_SCENES=$SCENES" \
    -f "$HELPER"
}

run_step prepare 3600
run_step setup 7200
run_step check 3600
run_step run 86400

echo "VIGOR-GS: Colab L4 run completed. Results: MyDrive/DACN_HK261/results/vigor_gs/output/<model>/results.json"
printf '\n==> VIGOR-GS: release the L4 session\n'
colab --auth oauth2 stop -s "$SESSION"
