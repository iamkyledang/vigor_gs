#!/usr/bin/env bash
# Fill the gaps of baselines_summary (2026-12-08), first scene of each dataset only, on the lab GPU:
#   - GLINT / WayveScene101 (-r 2 = ratio 0.5, spatial_scale 30.898, finished 2026-12-07): score at 1635x612 + publish
#   - FPS of the 2026-12 reruns: GLINT (VSGD, 3D-FRONT-T, WayveScene101), RT-Splatting VSGD, Deformable 3DGS and
#     SpectroMotion WayveScene101
#   - FPS of the new baselines: EnvGS, TR-Gaussians, 4DGS (3 scenes each)
# Same protocol as run_baseline_bench.sh fps (fps_common.py: method's own code, final checkpoint, test views at the
# training resolution, 1 warm-up + 3 timed passes, idle GPU only). The rows measured on 2026-11-29 are not measured
# again: a calibration run of Deformable 3DGS / VSGD on 2026-12-08 gave 35.22 FPS vs 34.79 then (+1.2 %).
#
#   bash bench_20261208.sh fetch     # rerun weights + GLINT Wayve renders from Drive (CPU)
#   bash bench_20261208.sh metrics   # score GLINT / WayveScene101
#   bash bench_20261208.sh fps       # the 15 FPS measurements, one after another
#   bash bench_20261208.sh publish   # GLINT Wayve renders/gt/metrics.json + every fps.json -> Drive baselines_summary
#   bash bench_20261208.sh all       # the four steps
#   bash bench_20261208.sh status
# Resumable: finished items are skipped (FORCE=1 redoes them). Logs: $WORK/logs/.
set -o pipefail
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LG=/user-data/Lighting_GS
REPO=$LG/vigor_gs_quan_dang
CODE=$LG/baselines_code
VDATA=$LG/vigor_gs_data
GLINT_DIR=$LG/GLINT
BASE_PY=$REPO/.conda/bin/python
OLD=/user-data/baseline_bench                  # envs of run_baseline_bench.sh (deformable, spectromotion, viet)
WORK=${WORK:-/user-data/baseline_bench/bench_20261208}
DRIVE=gdrive:DACN_HK261/results
B=$DRIVE/baselines_summary
RR=$B/reruns/runs
FORCE=${FORCE:-0}
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$WORK"/{runs,renders,metrics,fps,logs,tmp}
export TMPDIR="$WORK/tmp"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

declare -A METHOD_DIR=([glint]="GLINT" [rt]="RT-Splatting" [deformable]="Deformable 3DGS" [spectromotion]="SpectroMotion"
                       [envgs]="EnvGS" [tr]="TR-Gaussians" [fourdgs]="4DGS")
declare -A SCENE_DIR=([vsgd]="VSGD_0758" [wayve]="WayveScene101_scene_001" [3dfront]="3D-FRONT-T_scene_1")
declare -A VSCENE=([vsgd]="VSGD/0758" [wayve]="WayveScene101/scene_001" [3dfront]="3D-FRONT-T/scene_1")
declare -A NAME=([vsgd]="vsgd_0758" [wayve]="wayvescene101_scene_001" [3dfront]="3dfrontt_scene_1")
# GLINT reruns: Drive run folder | ratio | lab prepared data (camera views of the run)
declare -A GLINT=(
  [vsgd]="$RR/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758|1.0|$GLINT_DIR/results/glint/vsgd/0758/_prepared"
  [3dfront]="$RR/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1|1.0|$GLINT_DIR/results/glint/3d-front-t/scene_1/_prepared"
  [wayve]="$RR/GLINT/WayveScene101_scene_001_r2_scale30.9/wayvescene101/scene_001|0.5|$GLINT_DIR/results/glint/wayvescene101/scene_001/_prepared"
)
GLINT_WAYVE_EVAL="$RR/GLINT/WayveScene101_scene_001_r2_scale30.9/wayvescene101/scene_001/eval/0103347c4525c035"
# other runs to fetch: key | Drive folder (weights + cfg_args)
declare -A FETCH=(
  [rt/vsgd]="$RR/RT-Splatting/VSGD_0758_r1"
  [deformable/wayve]="$RR/Deformable 3DGS/WayveScene101_scene_001_r2/scene_001"
  [spectromotion/wayve]="$RR/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001"
  [tr/vsgd]="$B/TR-Gaussians/_runs/VSGD_0758"
  [tr/wayve]="$B/TR-Gaussians/_runs/WayveScene101_scene_001"
)
FPS_ITEMS=(glint/vsgd glint/wayve glint/3dfront rt/vsgd deformable/wayve spectromotion/wayve
           envgs/vsgd envgs/wayve envgs/3dfront tr/vsgd tr/wayve tr/3dfront fourdgs/vsgd fourdgs/wayve fourdgs/3dfront)

# the scene folder a run was trained on (cfg_args source_path), on this machine
source_of() {  # run folder | fallback
    local s
    s="$(python3 - "$1/cfg_args" <<'PY'
import re, sys
m = re.search(r"source_path='([^']*)'", open(sys.argv[1]).read())
print(m.group(1) if m else '')
PY
)"
    [[ "$s" == *Lighting_GS/* ]] && s="$LG/${s#*Lighting_GS/}"
    [[ -d "$s" ]] && echo "$s" || echo "$2"
}

# ---------------------------------------------------------------- fetch
cmd_fetch() {
    local failed=0 s key run ratio prep
    for s in "${!GLINT[@]}"; do
        IFS='|' read -r run ratio prep <<< "${GLINT[$s]}"
        local dst="$WORK/runs/glint/$s"
        [[ -f "$dst/checkpoints/latest.pt" && "$FORCE" != 1 ]] && continue
        log "fetch glint/$s checkpoint (step 60000)"
        rclone copyto "$run/checkpoints/step_060000.pt" "$dst/checkpoints/latest.pt" && rclone copyto "$run/config.json" "$dst/config.json" \
            || { log "fetch glint/$s FAILED"; failed=1; }
    done
    for key in "${!FETCH[@]}"; do
        local dst="$WORK/runs/$key"
        [[ -f "$dst/.fetched" && "$FORCE" != 1 ]] && continue
        log "fetch $key"
        rclone copy "${FETCH[$key]}" "$dst" --transfers 8 --exclude "/test/**" --exclude "/train/**" --exclude "/checkpoints/**" \
            --exclude "/logs/**" --exclude "events.out.*" --exclude "*.mp4" && touch "$dst/.fetched" || { log "fetch $key FAILED"; failed=1; }
    done
    for name in renders gt; do
        local src="$GLINT_WAYVE_EVAL/$([[ $name == renders ]] && echo pred || echo gt)" dst="$WORK/renders/glint__wayve/$name"
        [[ -f "$dst/.fetched" && "$FORCE" != 1 ]] && continue
        log "fetch glint/wayve $name"
        rclone copy "$src" "$dst" --transfers 8 && touch "$dst/.fetched" || { log "fetch glint/wayve $name FAILED"; failed=1; }
    done
    return $failed
}

# ---------------------------------------------------------------- metrics
cmd_metrics() {
    local out="$WORK/metrics/glint__wayve.json"
    if [[ -f "$out" && "$FORCE" != 1 ]]; then log "metrics glint/wayve: done"; return 0; fi
    log "metrics glint/wayve at 1635x612 (ratio 0.5)"
    ( source "$REPO/setup_lab_gpu.sh" --activate-only >/dev/null && export TMPDIR="$WORK/tmp" && cd "$BENCH/evaluator" \
      && "$BASE_PY" eval_masked_baselines.py --scene_dir "$VDATA/WayveScene101/scene_001" -r 2 --size 1635x612 \
           --renders "$WORK/renders/glint__wayve/renders" --gt "$WORK/renders/glint__wayve/gt" --out "$out" --label glint__wayve ) \
        2>&1 | tee "$WORK/logs/metrics_glint__wayve.log"
    [[ -f "$out" ]] || { log "metrics glint/wayve FAILED"; return 1; }
    log "metrics glint/wayve: $(python3 -c "import json;r=json.load(open('$out'));m=r['mean'];print('%dx%d PSNR %.3f PSNR-M %.3f SSIM %.4f LPIPS %.4f GT-check %.1f'%(*r['eval_size'],m['PSNR'],m['PSNR in-mask'],m['SSIM'],m['LPIPS'],m.get('GT check PSNR',float('nan'))))")"
}

# ---------------------------------------------------------------- fps
vigor_toolchain() {
    source "$REPO/setup_lab_gpu.sh" --activate-only >/dev/null || return 1
    export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export TMPDIR="$WORK/tmp"
}

fps_one() {  # method/scene
    local key="$1" m="${1%/*}" s="${1#*/}" out="$WORK/fps/${1/\//__}.json" logf="$WORK/logs/fps_${1/\//__}.log"
    local label="${METHOD_DIR[$m]} / ${SCENE_DIR[$s]}"
    if [[ -f "$out" && "$FORCE" != 1 ]]; then log "fps $key: done ($(python3 -c "import json;print('%.3f'%json.load(open('$out'))['fps'])"))"; return 0; fi
    log "fps $key"
    case "$m" in
        glint)
            local run ratio prep
            IFS='|' read -r run ratio prep <<< "${GLINT[$s]}"
            ( source "$GLINT_DIR/setup_lab_gpu.sh" --activate-only >/dev/null && cd "$GLINT_DIR" \
              && PYTHONPATH="$GLINT_DIR:$BENCH${PYTHONPATH:+:$PYTHONPATH}" python "$BENCH/fps_glint.py" --prepared "$prep" \
                   --checkpoint "$WORK/runs/glint/$s/checkpoints/latest.pt" --ratio "$ratio" --out "$out" --label "$label" ) ;;
        rt)
            local code="$CODE/vigor_gs_viet_huynh" model="$WORK/runs/rt/$s"
            ( vigor_toolchain && export TORCH_EXTENSIONS_DIR="$OLD/torch_extensions/viet" && cd "$code" \
              && PYTHONPATH="$code:$BENCH" "$OLD/envs/viet/bin/python" "$BENCH/fps_viet.py" --kind rt --model "$model" \
                   --source "$(source_of "$model" "$VDATA/${VSCENE[$s]}")" --out "$out" --label "$label" ) ;;
        deformable|spectromotion)
            local code="$CODE/$([[ $m == deformable ]] && echo Deformable-3D-Gaussians || echo SpectroMotion)" model="$WORK/runs/$m/$s"
            ( vigor_toolchain && export TORCH_EXTENSIONS_DIR="$OLD/torch_extensions/$m" && cd "$code" \
              && PYTHONPATH="$code:$BENCH" "$OLD/envs/$m/bin/python" "$BENCH/fps_$m.py" --model "$model" \
                   --source "$(source_of "$model" "$VDATA/${VSCENE[$s]}")" --out "$out" --label "$label" ) ;;
        envgs)
            ( source "$LG/EnvGS/lab_gpu/setup_lab_gpu.sh"; _activate && cd "$LG/EnvGS" \
              && PYTHONPATH="$LG/EnvGS:$BENCH${PYTHONPATH:+:$PYTHONPATH}" python "$BENCH/fps_envgs.py" \
                   --config "configs/exps/envgs/vigor/envgs_${NAME[$s]}.yaml" --out "$out" --label "$label" ) ;;
        tr)
            local model="$WORK/runs/tr/$s"
            [[ $s == 3dfront ]] && model="$LG/TR-Gaussians/output/3dfrontt_scene_1"
            ( source "$LG/TR-Gaussians/lab_gpu/setup_lab_gpu.sh"; _activate && cd "$LG/TR-Gaussians" \
              && PYTHONPATH="$LG/TR-Gaussians:$BENCH${PYTHONPATH:+:$PYTHONPATH}" python "$BENCH/fps_trgs.py" --model "$model" \
                   --source "$LG/tr_gaussians_data/${NAME[$s]}" --iteration 30000 --max_mirror 1 --out "$out" --label "$label" ) ;;
        fourdgs)
            local extra=()
            [[ $s == wayve ]] && extra=(-- --no_ds)   # the lab run's per-scene flag (train.py and render.py)
            ( source "$LG/4DGaussians/lab_gpu/setup_lab_gpu.sh"; _activate && cd "$LG/4DGaussians" \
              && PYTHONPATH="$LG/4DGaussians:$BENCH${PYTHONPATH:+:$PYTHONPATH}" python "$BENCH/fps_4dgs.py" \
                   --model "$LG/4DGaussians/output/${NAME[$s]}" --source "$VDATA/${VSCENE[$s]}/colmap" \
                   --configs arguments/hypernerf/default.py --iteration 14000 --out "$out" --label "$label" "${extra[@]}" ) ;;
    esac 2>&1 | grep --line-buffered -v "HAMI-core\|Reading camera" | tee "$logf"
    if [[ -f "$out" ]]; then log "fps $key: $(python3 -c "import json;r=json.load(open('$out'));print('%.3f FPS at %dx%d, %d views'%(r['fps'],*r['size'],r['frames']))")"
    else log "fps $key FAILED (see $logf)"; return 1; fi
}

cmd_fps() {
    local failed=0 k
    for k in "${FPS_ITEMS[@]}"; do fps_one "$k" || failed=1; done
    return $failed
}

# ---------------------------------------------------------------- publish
cmd_publish() {
    local failed=0 k dst
    dst="$B/GLINT/WayveScene101_scene_001"
    if [[ -f "$WORK/metrics/glint__wayve.json" ]]; then
        log "publish glint/wayve -> $dst"
        rclone copy "$GLINT_WAYVE_EVAL/pred" "$dst/renders" --transfers 8 && rclone check "$GLINT_WAYVE_EVAL/pred" "$dst/renders" --one-way >/dev/null 2>&1 || failed=1
        rclone copy "$GLINT_WAYVE_EVAL/gt" "$dst/gt" --transfers 8 && rclone check "$GLINT_WAYVE_EVAL/gt" "$dst/gt" --one-way >/dev/null 2>&1 || failed=1
        rclone copyto "$WORK/metrics/glint__wayve.json" "$dst/metrics.json" || failed=1
    else
        log "publish glint/wayve: not scored yet"; failed=1
    fi
    for k in "${FPS_ITEMS[@]}"; do
        local f="$WORK/fps/${k/\//__}.json" m="${k%/*}" s="${k#*/}"
        [[ -f "$f" ]] || { log "publish fps $k: not measured"; failed=1; continue; }
        rclone copyto "$f" "$B/${METHOD_DIR[$m]}/${SCENE_DIR[$s]}/fps.json" && log "fps.json -> ${METHOD_DIR[$m]}/${SCENE_DIR[$s]}" || failed=1
    done
    return $failed
}

cmd_status() {
    echo "metrics: $(ls "$WORK/metrics" 2>/dev/null | tr '\n' ' ')"
    echo "fps:     $(ls "$WORK/fps" 2>/dev/null | wc -l) / ${#FPS_ITEMS[@]}"
    for f in "$WORK"/fps/*.json; do [[ -f "$f" ]] && python3 -c "import json;r=json.load(open('$f'));print('   %-40s %8.3f FPS  %dx%d  %2d views  %s'%(r.get('label'),r['fps'],*r['size'],r['frames'],r['measured']))"; done
    return 0
}

case "${1:-}" in
    fetch) cmd_fetch ;;
    metrics) cmd_metrics ;;
    fps) shift; if [[ $# -gt 0 ]]; then for k in "$@"; do fps_one "$k"; done; else cmd_fps; fi ;;
    publish) cmd_publish ;;
    status) cmd_status ;;
    all) cmd_fetch || { log "fetch failed: stopping"; exit 1; }
         cmd_metrics; m=$?; cmd_fps; f=$?; cmd_publish; p=$?
         log "done: metrics $([[ $m == 0 ]] && echo ok || echo FAILED), fps $([[ $f == 0 ]] && echo ok || echo 'with failures'), publish $([[ $p == 0 ]] && echo ok || echo 'with failures')"
         cmd_status ;;
    *) sed -n '2,19p' "$0"; exit 1 ;;
esac
