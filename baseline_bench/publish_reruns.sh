#!/usr/bin/env bash
# Publish the rescored baseline reruns (2026-12-06) to Drive results/baselines_summary/<Method>/<Scene>/ (renders, gt,
# metrics.json), the layout of run_baseline_bench.sh publish. What was there is first moved (server side, nothing deleted)
# to <Method>/_previous/<Scene>_<old setting>_20261206/. No fps.json: FPS of the reruns is not measured yet.
#
#   bash publish_reruns.sh <folder with the lab metrics/<method>__<scene>.json>
set -uo pipefail
METRICS="${1:?metrics folder}"
B=gdrive:DACN_HK261/results/baselines_summary
RR=$B/reruns/runs
STAMP=20261206
log() { echo "[$(date '+%H:%M:%S')] $*"; }

# id | Method folder | Scene folder | tag of what it replaces | renders on Drive | gt on Drive
ITEMS=(
  "glint__vsgd|GLINT|VSGD_0758|scale1.0|$RR/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758/eval/d49c8bdab870d27c/pred|$RR/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758/eval/d49c8bdab870d27c/gt"
  "rt__vsgd|RT-Splatting|VSGD_0758|-|$RR/RT-Splatting/VSGD_0758_r1/test/ours_61000/renders|$RR/RT-Splatting/VSGD_0758_r1/test/ours_61000/gt"
  "deformable__wayve|Deformable 3DGS|WayveScene101_scene_001|r1|$RR/Deformable 3DGS/WayveScene101_scene_001_r2/scene_001/test/ours_40000/renders|$RR/Deformable 3DGS/WayveScene101_scene_001_r2/scene_001/test/ours_40000/gt"
  "spectromotion__wayve|SpectroMotion|WayveScene101_scene_001|r1|$RR/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001/test/ours_40000/renders|$RR/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001/test/ours_40000/gt"
  "glint__3dfront|GLINT|3D-FRONT-T_scene_1|r2|$RR/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1/eval/da30955e72123e90/pred|$RR/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1/eval/da30955e72123e90/gt"
  "glint__wayve|GLINT|WayveScene101_scene_001|scale1.0|-|-"
)

failed=0
for entry in "${ITEMS[@]}"; do
    IFS='|' read -r id method scene tag renders gt <<< "$entry"
    dst="$B/$method/$scene"
    if [[ "$tag" == "-" ]]; then
        # RT-Splatting VSGD -r 1: renders/gt/metrics were published on 2026-12-04 (old -r 2 folder already in _previous);
        # only its fps.json is still the -r 2 measurement.
        if rclone lsf "$dst/fps.json" >/dev/null 2>&1 && [[ -n "$(rclone lsf "$dst" --include fps.json)" ]]; then
            rclone moveto "$dst/fps.json" "$B/$method/_previous/${scene}_r2_20261204/fps.json" && log "$id: old -r 2 fps.json -> _previous" || failed=1
        fi
    else
        backup="$B/$method/_previous/${scene}_${tag}_$STAMP"
        if [[ -n "$(rclone lsf "$dst" 2>/dev/null)" ]]; then
            log "$id: $dst -> $backup"
            # Drive moves the whole folder server side, so $dst is usually gone afterwards (rmdirs then has nothing to do)
            rclone move "$dst" "$backup" --transfers 8 || { log "$id: backup FAILED"; failed=1; continue; }
            rclone rmdirs "$dst" --leave-root >/dev/null 2>&1 || true
        fi
    fi
    [[ "$renders" == "-" ]] && { log "$id: pending (no new run yet)"; continue; }
    for pair in "renders|$renders" "gt|$gt"; do
        name="${pair%%|*}" src="${pair#*|}"
        rclone copy "$src" "$dst/$name" --transfers 8 && rclone check "$src" "$dst/$name" --one-way >/dev/null 2>&1 \
            || { log "$id: $name FAILED"; failed=1; }
    done
    rclone copyto "$METRICS/$id.json" "$dst/metrics.json" || { log "$id: metrics FAILED"; failed=1; }
    log "$id: published $(rclone lsf "$dst" | tr '\n' ' ')"
done
log "done$([[ $failed == 0 ]] || echo ' WITH FAILURES')"
exit $failed
