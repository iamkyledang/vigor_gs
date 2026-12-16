#!/usr/bin/env bash
# Score the baseline reruns (2026-12-06) on the lab GPU with the table's evaluator, exactly as
# run_baseline_bench.sh metrics does (eval_masked_baselines.py, vigor_gs_data reference, -r of the run), plus
# consistency checks: rows of the table that were never scored on the lab (3D-FRONT-T at native size, the v2 rows).
#
#   bash rescore_reruns_lab.sh          # foreground; resumable (finished items are skipped; FORCE=1 redoes them)
#
# Renders come from Drive into $WORK/renders; results go to $WORK/metrics/<method>__<scene>.json.
set -o pipefail
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LG=/user-data/Lighting_GS
REPO=$LG/vigor_gs_quan_dang
VDATA=$LG/vigor_gs_data
BASE_PY=$REPO/.conda/bin/python
WORK=${WORK:-/user-data/baseline_bench/reruns_20261206}
DRIVE=gdrive:DACN_HK261/results
RR=baselines_summary/reruns/runs
FORCE=${FORCE:-0}
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$WORK"/{renders,metrics,logs,tmp}
export TMPDIR="$WORK/tmp"

# id (method__scene) | kind | scene (vigor_gs_data) | -r | renders folder on Drive | gt folder on Drive
ITEMS=(
  "glint__vsgd|rerun|VSGD/0758|1|$RR/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758/eval/d49c8bdab870d27c/pred|$RR/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758/eval/d49c8bdab870d27c/gt"
  "rt__vsgd|rerun|VSGD/0758|1|$RR/RT-Splatting/VSGD_0758_r1/test/ours_61000/renders|$RR/RT-Splatting/VSGD_0758_r1/test/ours_61000/gt"
  "deformable__wayve|rerun|WayveScene101/scene_001|2|$RR/Deformable 3DGS/WayveScene101_scene_001_r2/scene_001/test/ours_40000/renders|$RR/Deformable 3DGS/WayveScene101_scene_001_r2/scene_001/test/ours_40000/gt"
  "spectromotion__wayve|rerun|WayveScene101/scene_001|2|$RR/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001/test/ours_40000/renders|$RR/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001/test/ours_40000/gt"
  "glint__3dfront|rerun|3D-FRONT-T/scene_1|1|$RR/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1/eval/da30955e72123e90/pred|$RR/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1/eval/da30955e72123e90/gt"
  "rt__3dfront|check|3D-FRONT-T/scene_1|1|RT-Splatting/3DFRONT/test/ours_61000/renders|RT-Splatting/3DFRONT/test/ours_61000/gt"
  "deformable__3dfront|check|3D-FRONT-T/scene_1|1|Deformable-3D-Gaussians/output/3d-front-t/scene_1/test/ours_40000/renders|Deformable-3D-Gaussians/output/3d-front-t/scene_1/test/ours_40000/gt"
  "spectromotion__3dfront|check|3D-FRONT-T/scene_1|1|SpectroMotion/output/3d-front-t/scene_1/test/ours_40000/renders|SpectroMotion/output/3d-front-t/scene_1/test/ours_40000/gt"
  "quan_dang__3dfront|check|3D-FRONT-T/scene_1|1|vigor_gs/output/3dfrontt_scene_1_r1_v2/test/ours_30000/renders|vigor_gs/output/3dfrontt_scene_1_r1_v2/test/ours_30000/gt"
  "quan_dang_v2__vsgd|check|VSGD/0758|1|vigor_gs/output/vigor_gs_v2/runs/vsgd/residual_lambda0/test/joint_30000/renders|vigor_gs/output/vigor_gs_v2/runs/vsgd/residual_lambda0/test/joint_30000/gt"
  "quan_dang_v2__wayve|check|WayveScene101/scene_001|2|vigor_gs/output/vigor_gs_v2/runs/wayve/residual_lambda0/test/joint_30000/renders|vigor_gs/output/vigor_gs_v2/runs/wayve/residual_lambda0/test/joint_30000/gt"
  "quan_dang_v2__3dfront|check|3D-FRONT-T/scene_1|1|vigor_gs/output/vigor_gs_v2/runs/3dfront/residual_lambda0/test/joint_30000/renders|vigor_gs/output/vigor_gs_v2/runs/3dfront/residual_lambda0/test/joint_30000/gt"
)

log() { echo "[$(date '+%H:%M:%S')] $*"; }
# shellcheck disable=SC1091
source "$REPO/setup_lab_gpu.sh" --activate-only >/dev/null || { echo "cannot activate $REPO/.conda" >&2; exit 1; }
export TMPDIR="$WORK/tmp"

failed=0
for entry in "${ITEMS[@]}"; do
    IFS='|' read -r id kind scene r renders gt <<< "$entry"
    out="$WORK/metrics/$id.json"
    if [[ -f "$out" && "$FORCE" != 1 ]]; then log "$id: done"; continue; fi
    for pair in "renders|$renders" "gt|$gt"; do
        name="${pair%%|*}" src="${pair#*|}" dst="$WORK/renders/$id/${pair%%|*}"
        [[ -f "$dst/.fetched" && "$FORCE" != 1 ]] && continue
        log "$id: fetch $name <- $src"
        rclone copy "$DRIVE/$src" "$dst" --transfers 8 && touch "$dst/.fetched" || { log "$id: fetch $name FAILED"; failed=1; continue 2; }
    done
    log "$id ($kind): scoring at -r $r against $VDATA/$scene"
    ( cd "$BENCH/evaluator" && "$BASE_PY" eval_masked_baselines.py --scene_dir "$VDATA/$scene" -r "$r" \
          --renders "$WORK/renders/$id/renders" --gt "$WORK/renders/$id/gt" --out "$out" --label "$id" ) \
        2>&1 | tee "$WORK/logs/$id.log"
    if [[ -f "$out" ]]; then
        log "$id: $(python3 -c "import json;r=json.load(open('$out'));m=r['mean'];print('%dx%d PSNR %.3f PSNR-M %.3f SSIM %.4f LPIPS %.4f GT-check %.1f'%(*r['eval_size'],m['PSNR'],m['PSNR in-mask'],m['SSIM'],m['LPIPS'],m.get('GT check PSNR',float('nan'))))")"
    else
        log "$id: FAILED (see $WORK/logs/$id.log)"; failed=1
    fi
done
log "finished$([[ $failed == 0 ]] && echo '' || echo ' with failures')"
exit $failed
