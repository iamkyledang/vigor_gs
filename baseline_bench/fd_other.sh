#!/bin/bash
# 4DGS on the other scenes of each dataset (lab GPU, 2026-12-09/10), queued behind the SpectroMotion run (sm_other.sh):
#   1. waits until sm_other.sh has exited (one GPU job at a time; FPS only on an idle GPU),
#   2. per scene, smallest first: 4DGaussians/lab_gpu/setup_lab_gpu.sh run --scenes <name> (train, render the test split,
#      eval_masked_baselines.py -> metrics.json, publish to Drive 4DGS/<Scene>/ and 4DGS/_runs/<Scene>/),
#   3. fps_4dgs.py on the idle GPU (same protocol as bench_20261208.sh) -> 4DGS/<Scene>/fps.json,
#   4. STATUS.md -> Drive 4DGS/_runs/STATUS_other_scenes.md.
# A scene is not started when its time budget would run past the lab GPU's expiry (DEADLINE); 4DGS cannot resume a
# run, so an unfinished one would be lost anyway. Resumable: finished steps are skipped.
#   tmux new -d -s fd_other "bash fd_other.sh; exec bash"      bash fd_other.sh status
# Settings as the first scenes (paper config arguments/hypernerf/default.py, 14000 fine iterations; VSGD and 3D-FRONT-T
# -r 1, WayveScene101 -r 2 with --no_ds).
set -o pipefail
LG=/user-data/Lighting_GS
FD=$LG/4DGaussians
BENCH=$LG/vigor_gs_quan_dang/baseline_bench
VDATA=$LG/vigor_gs_data
W=${FD_OTHER_WORK:-/user-data/baseline_bench/fd_other}
DEST=gdrive:DACN_HK261/results/baselines_summary/4DGS
DEADLINE=$(date -d "${FD_DEADLINE:-2026-12-10 00:00 UTC}" +%s)   # lab GPU expiry: 2026-12-10 07:00 UTC+7
export PATH=$HOME/.local/bin:$PATH
mkdir -p "$W/logs"

# name | vigor_gs_data scene | Drive name | hours to reserve (train + render + score + fps, about 1.3x the first scenes)
SCENES=(
    "3dfrontt_scene_2|3D-FRONT-T/scene_2|3D-FRONT-T_scene_2|1.0"
    "3dfrontt_scene_3|3D-FRONT-T/scene_3|3D-FRONT-T_scene_3|1.0"
    "vsgd_0806|VSGD/0806|VSGD_0806|1.0"
    "vsgd_0763|VSGD/0763|VSGD_0763|1.5"   # 481 train / 120 test views
    "wayvescene101_scene_005|WayveScene101/scene_005|WayveScene101_scene_005|1.8"
    "wayvescene101_scene_025|WayveScene101/scene_025|WayveScene101_scene_025|1.8"
)

log() { echo "[$(date -u '+%F %T')Z] $*" | tee -a "$W/driver.log"; }
state() { cat "$W/state_$1" 2>/dev/null || echo pending; }
set_state() { echo "$2" > "$W/state_$1"; publish_status; }

publish_status() {
    {
        echo "# 4DGS, other scenes (lab GPU run of 2026-12-09/10)"
        echo
        echo "Updated $(date -u '+%F %H:%M') UTC. Driver: vigor_gs_quan_dang/baseline_bench/fd_other.sh (work dir $W on the lab)."
        echo "Settings as the first scenes: arguments/hypernerf/default.py, 14000 fine iterations; VSGD / 3D-FRONT-T -r 1, WayveScene101 -r 2 --no_ds."
        echo
        echo "| Scene | State | PSNR | PSNR-M | SSIM | LPIPS | FPS |"
        echo "|---|---|---|---|---|---|---|"
        local e name drive
        for e in "${SCENES[@]}"; do
            IFS='|' read -r name _ drive _ <<< "$e"
            echo "| $drive | $(state "$name") | $(python3 - "$FD/output/$name/metrics.json" "$FD/output/$name/fps.json" <<'PY'
import json, sys
try:
    m = json.load(open(sys.argv[1]))['mean']; s = '%.3f | %.3f | %.4f | %.4f' % (m['PSNR'], m['PSNR in-mask'], m['SSIM'], m['LPIPS'])
except Exception:
    s = '- | - | - | -'
try:
    f = '%.2f' % json.load(open(sys.argv[2]))['fps']
except Exception:
    f = '-'
print(s + ' | ' + f)
PY
) |"
        done
    } > "$W/STATUS.md"
    rclone copyto "$W/STATUS.md" "$DEST/_runs/STATUS_other_scenes.md" >/dev/null 2>&1 || true
}

wait_for_spectromotion() {
    # the tmux pane of sm_other.sh becomes a plain `bash` (exec) once the driver exits, so it no longer matches
    if pgrep -f "sm_other/sm_other.sh" >/dev/null; then
        log "waiting for the SpectroMotion driver (sm_other.sh) to exit"
        while pgrep -f "sm_other/sm_other.sh" >/dev/null; do sleep 120; done
        log "SpectroMotion driver exited"
        sleep 60
    fi
}

fps_scene() {  # name vscene drive
    local name=$1 vscene=$2 drive=$3 out=$FD/output/$1/fps.json extra=()
    [[ -f "$out" ]] && return 0
    [[ $name == wayvescene101_* ]] && extra=(-- --no_ds)   # as train.py / render.py (render.py's defaults override cfg_args)
    log "$name: fps_4dgs.py"
    ( source "$FD/lab_gpu/setup_lab_gpu.sh"; _activate && cd "$FD" \
      && PYTHONPATH="$FD:$BENCH${PYTHONPATH:+:$PYTHONPATH}" timeout 3600 python "$BENCH/fps_4dgs.py" \
           --model "$FD/output/$name" --source "$VDATA/$vscene/colmap" --configs arguments/hypernerf/default.py \
           --iteration 14000 --out "$out" --label "4DGS / $drive" "${extra[@]}" ) 2>&1 \
        | grep --line-buffered -v "HAMI-core\|Reading camera" | tee "$W/logs/fps_$name.log"
    [[ -f "$out" ]] || { log "$name: fps FAILED (see $W/logs/fps_$name.log)"; return 1; }
    log "$name: $(python3 -c "import json;r=json.load(open('$out'));print('%.3f FPS at %dx%d, %d views'%(r['fps'],*r['size'],r['frames']))")"
}

main() {
    log "fd_other.sh started; deadline $(date -u -d @"$DEADLINE" '+%F %T') UTC"
    publish_status
    wait_for_spectromotion
    local e name vscene drive hours
    for e in "${SCENES[@]}"; do
        IFS='|' read -r name vscene drive hours <<< "$e"
        [[ $(state "$name") == done ]] && continue
        if [[ ! -f "$FD/output/$name/metrics.json" ]]; then
            if (( $(date +%s) + ${hours%.*} * 3600 + (${hours#*.} * 360) > DEADLINE )); then
                log "$name: skipped, ${hours} h would run past the deadline"; set_state "$name" "skipped (no time left)"; continue
            fi
            set_state "$name" "training"
            log "$name: setup_lab_gpu.sh run --scenes $name"
            ( cd "$FD/lab_gpu" && bash setup_lab_gpu.sh run --scenes "$name" ) 2>&1 | tee -a "$W/logs/run_$name.log"
            if [[ ! -f "$FD/output/$name/metrics.json" ]]; then
                log "$name: FAILED (see $W/logs/run_$name.log and $FD/output/logs/${name}_*.log)"; set_state "$name" failed; continue
            fi
        fi
        set_state "$name" "fps"
        if fps_scene "$name" "$vscene" "$drive"; then
            rclone copyto "$FD/output/$name/fps.json" "$DEST/$drive/fps.json" && cp -f "$FD/output/$name/fps.json" "$W/logs/" \
                && set_state "$name" done || { log "$name: fps.json upload failed"; set_state "$name" "scored (fps upload failed)"; }
        else
            set_state "$name" "scored (fps failed)"
        fi
    done
    publish_status
    log "all done: $(for e in "${SCENES[@]}"; do IFS='|' read -r name _ <<< "$e"; echo -n "$name=$(state "$name") "; done)"
}

case "${1:-main}" in
    main) main ;;
    status) publish_status; cat "$W/STATUS.md" ;;
    *) echo "usage: $0 [main|status]"; exit 2 ;;
esac
