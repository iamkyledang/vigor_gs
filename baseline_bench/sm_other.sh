#!/bin/bash
# SpectroMotion on the other two scenes of each dataset (lab GPU, 2026-12-08/09), one scene at a time.
# Run inside tmux:  tmux new -s spectromotion "bash sm_other.sh 2>&1 | tee -a /user-data/baseline_bench/sm_other/driver.log"
# Per scene: SpectroMotion's own runner (train -> render -> metrics; --resume auto) at the table's training resolution,
# then eval_masked_baselines.py (metrics.json), fps_spectromotion.py (fps.json, idle GPU) and a Drive sync to
# baselines_summary/SpectroMotion/<Scene>/ (renders, gt, metrics.json, fps.json) and SpectroMotion/_runs/<Scene>/
# (the run without checkpoints / renders, logs). Only the newest 2 checkpoints are kept on disk while training.
# Before the lab GPU expires, an unfinished scene's run and newest checkpoint go to SpectroMotion/_runs/<Scene>_partial/.

set -u
export PATH=$HOME/.local/bin:$PATH
LG=/user-data/Lighting_GS
SM=$LG/baselines_code/SpectroMotion
B=/user-data/baseline_bench
W=$B/sm_other
S=$B/sm_inputs
BENCH=$LG/vigor_gs_quan_dang/baseline_bench
VDATA=$LG/vigor_gs_data
BASE_PY=$LG/vigor_gs_quan_dang/.conda/bin/python
SMPY=$B/envs/spectromotion/bin/python
TE=$B/torch_extensions/spectromotion_lab
DRIVE_SUM=gdrive:DACN_HK261/results/baselines_summary
DRIVE_SM_OLD=gdrive:DACN_HK261/results/SpectroMotion/output
DEADLINE=$(date -u -d "2026-12-10T00:00:00Z" +%s)   # lab GPU expiry (07:00 UTC+7 on 10/12)
PUSH_PARTIAL_AT=$((DEADLINE - 50*60))
KEEP_CKPT=2
mkdir -p "$W"/{logs,metrics,fps,status} "$S"

# key | runner | dataset dir (under datasets/ and vigor_gs_data/) | output dir (under SpectroMotion/output) | -r | summary name | tar on Drive
SCENES=(
  "vsgd_0763|run_VSGD.py|VSGD/0763|vsgd/0763|1|VSGD_0763|data_vsgd_0763.tar"
  "vsgd_0806|run_VSGD.py|VSGD/0806|vsgd/0806|1|VSGD_0806|data_vsgd_0806.tar"
  "3dft_2|run_3DFRONTT.py|3D-FRONT-T/scene_2|3d-front-t/scene_2|1|3D-FRONT-T_scene_2|"
  "3dft_3|run_3DFRONTT.py|3D-FRONT-T/scene_3|3d-front-t/scene_3|1|3D-FRONT-T_scene_3|"
  "wayve_005|run_wayvescene.py|WayveScene101/scene_005|wayvescene101/scene_005|2|WayveScene101_scene_005|"
  "wayve_025|run_wayvescene.py|WayveScene101/scene_025|wayvescene101/scene_025|2|WayveScene101_scene_025|data_wayve_scene_025.tar"
)

log() { echo "[sm_other $(date -u '+%m-%d %H:%M:%S')Z] $*"; }
status() { echo "$2 $(date -u '+%Y-%m-%d %H:%M')Z ${3:-}" > "$W/status/$1"; }
state() { [[ -f "$W/status/$1" ]] && awk '{print $1}' "$W/status/$1" || echo pending; }

sm_env() {  # environment SpectroMotion trained in on the lab (probe of 2026-12-08)
    source "$LG/vigor_gs_quan_dang/setup_lab_gpu.sh" --activate-only >/dev/null || return 1
    export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export TMPDIR="$W/tmp" TORCH_EXTENSIONS_DIR="$TE"
    mkdir -p "$TMPDIR"
    # torch's cpp_extension.load does not put the build dirs on sys.path; SpectroMotion imports the plugins by name
    export PYTHONPATH="$TE/renderutils_plugin:$TE/nvdiffrast_plugin${PYTHONPATH:+:$PYTHONPATH}"
}

uploading() { pgrep -f "tar -xf - -C /user-data/Lighting_GS" >/dev/null; }

# ---------------------------------------------------------------- data
data_ready() {  # key ds tar
    local key=$1 ds=$2 tar=$3 src=$LG/datasets/$2
    if [[ -n "$tar" ]]; then
        if [[ ! -f "$src/colmap/split.json" && ! -f "$src/.sm_extracted" ]]; then
            [[ -f "$S/$tar" ]] || return 1          # rclone renames .partial on completion
            log "$key: extracting $tar"
            local x="$S/x_$key"; rm -rf "$x"; mkdir -p "$x"
            tar -xf "$S/$tar" -C "$x" || { log "$key: extract FAILED"; return 1; }
            local c; c=$(find "$x" -type d -name colmap -path "*/${ds##*/}/colmap" | head -1)
            [[ -n "$c" ]] || { log "$key: no ${ds##*/}/colmap in $tar"; return 1; }
            mkdir -p "$(dirname "$src")"
            [[ -e "$src" ]] && mv "$src" "${src}.before_sm_$(date +%s)"
            mv "$(dirname "$c")" "$src" && touch "$src/.sm_extracted" && rm -rf "$x" && rm -f "$S/$tar"
            log "$key: data in $src ($(du -sh "$src" | cut -f1))"
        fi
        if [[ $key == vsgd_0763 && ! -f "$S/seed_0763.done" ]]; then return 1; fi
        return 0
    fi
    # uploaded from the local machine: the datasets/ stream is complete once the vigor_gs_data stream has started
    [[ -d "$src/colmap" ]] || return 1
    [[ -d "$VDATA/VSGD/0763" ]] || ! uploading
}

vdata_ready() { [[ -d "$VDATA/$1/colmap" ]] && ! uploading; }

seed_0763() {  # the T4/L4 run of 2026-11 stopped at iteration 11000; train.py --resume auto continues it if settings match
    local m=$SM/output/vsgd/0763
    if ls "$m"/checkpoints/checkpoint_*.pth >/dev/null 2>&1; then touch "$S/seed_0763.done"; return; fi
    mkdir -p "$m/checkpoints"
    log "vsgd_0763: fetching checkpoint_00011000.pth of the 2026-11 run (resume seed)"
    if rclone copy "$DRIVE_SM_OLD/vsgd/0763/checkpoints" "$m/checkpoints" --include "/checkpoint_00011000.pth"; then
        log "vsgd_0763: seed ready"
    else
        log "vsgd_0763: seed fetch failed; training from scratch"; rm -f "$m"/checkpoints/*.partial
    fi
    touch "$S/seed_0763.done"
}

# ---------------------------------------------------------------- training
watch_ckpts() {  # model scene_name: prune old checkpoints, push a partial run before the deadline
    local m=$1 name=$2 pushed=0
    while sleep 60; do
        ls -1 "$m"/checkpoints/checkpoint_*.pth 2>/dev/null | sort | head -n -$KEEP_CKPT | xargs -r rm -f
        if (( pushed == 0 && $(date +%s) >= PUSH_PARTIAL_AT )); then
            local last; last=$(ls -1 "$m"/checkpoints/checkpoint_*.pth 2>/dev/null | sort | tail -1)
            if [[ -n "$last" ]]; then
                log "$name: GPU expires soon: pushing the partial run ($(basename "$last")) to SpectroMotion/_runs/${name}_partial"
                rclone copy "$m" "$DRIVE_SUM/SpectroMotion/_runs/${name}_partial" --exclude "/checkpoints/**" --exclude "/test/**" --exclude "/train/**" \
                    && rclone copy "$last" "$DRIVE_SUM/SpectroMotion/_runs/${name}_partial/checkpoints" \
                    && log "$name: partial run pushed" || log "$name: partial push FAILED"
                pushed=1
            fi
        fi
    done
}

trained() { [[ -f "$1/point_cloud/iteration_40000/point_cloud.ply" && -d "$1/test/ours_40000/renders" && -d "$1/test/ours_40000/gt" ]]; }

train_scene() {  # key runner ds out r name
    local key=$1 runner=$2 ds=$3 m=$SM/output/$4 r=$5 name=$6 attempt rc
    for attempt in 1 2; do
        trained "$m" && return 0
        log "$name: SpectroMotion $runner --scenes ${ds##*/} -r $r (attempt $attempt)"
        status "$key" training "attempt $attempt"
        watch_ckpts "$m" "$name" & local wpid=$!
        ( sm_env && cd "$SM" && "$SMPY" "$runner" --scenes "${ds##*/}" -r "$r" ) 2>&1 | tee -a "$W/logs/train_$key.log"
        rc=${PIPESTATUS[0]}
        kill "$wpid" 2>/dev/null; wait "$wpid" 2>/dev/null
        log "$name: runner exit $rc"
        trained "$m" && return 0
        if grep -aq "differ from the checkpoint\|Training camera identities differ" "$W/logs/train_$key.log"; then
            log "$name: checkpoint not resumable with this code: moving it aside, training from scratch"
            mv "$m/checkpoints" "$m/checkpoints_rejected_$(date +%s)"
        fi
        (( $(date +%s) >= DEADLINE )) && break
    done
    return 1
}

# ---------------------------------------------------------------- scoring, fps, publish
score_scene() {  # key ds out r name (vigor_gs_data/<ds> must be uploaded: see vdata_ready)
    local key=$1 ds=$2 m=$SM/output/$3 r=$4 name=$5
    local out=$W/metrics/$name.json
    [[ -f "$out" ]] && return 0
    log "$name: eval_masked_baselines.py -r $r"
    ( source "$LG/vigor_gs_quan_dang/setup_lab_gpu.sh" --activate-only >/dev/null && export TMPDIR="$W/tmp" && cd "$BENCH/evaluator"       && "$BASE_PY" eval_masked_baselines.py --scene_dir "$VDATA/$ds" -r "$r" --renders "$m/test/ours_40000/renders"            --gt "$m/test/ours_40000/gt" --out "$out" --label "SpectroMotion / $name" ) 2>&1 | tee "$W/logs/metrics_$key.log"
    [[ -f "$out" ]] || { log "$name: metrics FAILED"; return 1; }
    log "$name: $(python3 -c "import json;r=json.load(open('$out'));m=r['mean'];print('%dx%d PSNR %.3f PSNR-M %.3f SSIM %.4f LPIPS %.4f GT-check %.1f'%(*r['eval_size'],m['PSNR'],m['PSNR in-mask'],m['SSIM'],m['LPIPS'],m.get('GT check PSNR',float('nan'))))")"
}

fps_scene() {  # key ds out name
    local key=$1 ds=$2 m=$SM/output/$3 name=$4 out=$W/fps/$4.json
    [[ -f "$out" ]] && return 0
    log "$name: fps_spectromotion.py"
    ( sm_env && cd "$SM" && PYTHONPATH="$SM:$BENCH:$PYTHONPATH" timeout 3600 "$SMPY" "$BENCH/fps_spectromotion.py" --model "$m" \
        --source "$LG/datasets/$ds" --out "$out" --label "SpectroMotion / $name" ) 2>&1 | tee "$W/logs/fps_$key.log"
    [[ -f "$out" ]] && log "$name: $(python3 -c "import json;print('FPS %.3f'%json.load(open('$out'))['fps'])")" || { log "$name: fps FAILED"; return 1; }
}

publish_scene() {  # key out name
    local key=$1 m=$SM/output/$2 name=$3 dst=$DRIVE_SUM/SpectroMotion/$3 ok=0
    log "$name: syncing to baselines_summary/SpectroMotion/$name and _runs/$name"
    rclone copy "$m/test/ours_40000/renders" "$dst/renders" || ok=1
    rclone copy "$m/test/ours_40000/gt" "$dst/gt" || ok=1
    [[ -f "$W/metrics/$name.json" ]] && { rclone copyto "$W/metrics/$name.json" "$dst/metrics.json" || ok=1; }
    [[ -f "$W/fps/$name.json" ]] && { rclone copyto "$W/fps/$name.json" "$dst/fps.json" || ok=1; }
    rclone copy "$m" "$DRIVE_SUM/SpectroMotion/_runs/$name" --exclude "/checkpoints/**" --exclude "/checkpoints_rejected_*/**" \
        --exclude "/test/**" --exclude "/train/**" || ok=1
    rclone copy "$W/logs" "$DRIVE_SUM/SpectroMotion/_runs/$name/logs" --include "*_$key.log" || ok=1
    (( ok == 0 )) && log "$name: synced" || log "$name: sync had errors (rerun: bash sm_other.sh publish)"
    return $ok
}

publish_status() {
    local f=$W/STATUS.md e key name
    { echo "# SpectroMotion, other scenes (lab GPU run of 2026-12-08/09)"; echo
      echo "Updated $(date -u '+%Y-%m-%d %H:%M') UTC. Driver: sm_other.sh (bench dir /user-data/baseline_bench/sm_other on the lab)."
      echo "Training resolution as in the table: VSGD -r 1, WayveScene101 -r 2, 3D-FRONT-T -r 1; 40000 iterations (SpectroMotion default)."
      echo "VSGD_0763 resumed the 2026-11 run's checkpoint at iteration 11000 if the code accepted it (see its train log)."; echo
      echo "| Scene | State | Since | Note | PSNR | PSNR-M | SSIM | LPIPS | FPS |"; echo "|---|---|---|---|---|---|---|---|---|"
      for e in "${SCENES[@]}"; do
          IFS='|' read -r key _ _ _ _ name _ <<< "$e"
          local st="pending - -"; [[ -f "$W/status/$key" ]] && st=$(cat "$W/status/$key")
          local s1 s2 s3 rest; read -r s1 s2 s3 rest <<< "$st"
          local nums; nums=$(python3 - "$W/metrics/$name.json" "$W/fps/$name.json" <<'PY'
import json, sys
try: m = json.load(open(sys.argv[1]))['mean']; a = '%.3f | %.3f | %.4f | %.4f' % (m['PSNR'], m['PSNR in-mask'], m['SSIM'], m['LPIPS'])
except Exception: a = '- | - | - | -'
try: f = '%.2f' % json.load(open(sys.argv[2]))['fps']
except Exception: f = '-'
print(a + ' | ' + f)
PY
)
          echo "| $name | $s1 | $s2 $s3 | ${rest:--} | $nums |"
      done; } > "$f"
    rclone copyto "$f" "$DRIVE_SUM/SpectroMotion/_runs/STATUS_other_scenes.md" >/dev/null 2>&1 || true
}

# ---------------------------------------------------------------- main
cmd_publish() {  # re-sync every finished scene
    local e key runner ds out r name tar
    for e in "${SCENES[@]}"; do
        IFS='|' read -r key runner ds out r name tar <<< "$e"
        trained "$SM/output/$out" && publish_scene "$key" "$out" "$name"
    done
    publish_status
}

finish_scene() {  # key ds out r name: metrics + sync once vigor_gs_data/<ds> is on the lab
    local key=$1 ds=$2 out=$3 r=$4 name=$5
    vdata_ready "$ds" || { log "$name: vigor_gs_data/$ds still uploading: scoring deferred"; return 1; }
    status "$key" scoring
    score_scene "$key" "$ds" "$out" "$r" "$name"
    fps_scene "$key" "$ds" "$out" "$name"
    local note; note=$(python3 -c "import json;print('PSNR %.3f'%json.load(open('$W/metrics/$name.json'))['mean']['PSNR'])" 2>/dev/null || echo "no metrics")
    if publish_scene "$key" "$out" "$name"; then status "$key" done "$note"; else status "$key" trained "sync errors"; return 1; fi
}

catch_up() {  # finish trained scenes whose evaluator data has arrived
    local e key runner ds out r name tar
    for e in "${SCENES[@]}"; do
        IFS='|' read -r key runner ds out r name tar <<< "$e"
        [[ "$(state "$key")" == trained ]] && finish_scene "$key" "$ds" "$out" "$r" "$name"
    done
    publish_status
}

main() {
    log "start; GPU expires $(date -u -d @$DEADLINE '+%m-%d %H:%M')Z; disk free $(df -h /user-data | awk 'NR==2{print $4}')"
    [[ -f "$S/seed_0763.done" ]] || seed_0763 &
    local e key runner ds out r name tar picked pending announced=""
    while :; do
        catch_up
        picked=""; pending=0
        for e in "${SCENES[@]}"; do
            IFS='|' read -r key runner ds out r name tar <<< "$e"
            case "$(state "$key")" in done|failed|trained|scoring) continue ;; esac
            pending=1
            if data_ready "$key" "$ds" "$tar"; then picked=$e; break; fi
        done
        (( pending == 0 )) && break
        if (( $(date +%s) >= DEADLINE )); then log "lab GPU expired: stopping"; break; fi
        if [[ -z "$picked" ]]; then
            [[ -z "$announced" ]] && { log "waiting for data (uploads / Drive downloads still running)"; announced=1; }
            sleep 60; continue
        fi
        announced=""
        IFS='|' read -r key runner ds out r name tar <<< "$picked"
        publish_status
        if train_scene "$key" "$runner" "$ds" "$out" "$r" "$name"; then
            rm -rf "$SM/output/$out/checkpoints"      # final weights stay in point_cloud/, deform/, deform_Env/, cubemap/
            status "$key" trained
            fps_scene "$key" "$ds" "$out" "$name"     # GPU idle now
        else
            status "$key" failed "see logs/train_$key.log"
            log "$name: FAILED"
        fi
        publish_status
        log "disk free $(df -h /user-data | awk 'NR==2{print $4}')"
    done
    # every scene trained (or failed): wait for the last evaluator uploads, at most 6 h
    local tries=0
    while (( tries < 360 )); do
        catch_up
        local left=0
        for e in "${SCENES[@]}"; do IFS='|' read -r key _ <<< "$e"; [[ "$(state "$key")" == trained ]] && left=1; done
        (( left == 0 )) && break
        sleep 60; tries=$((tries + 1))
    done
    publish_status
    log "all done: $(for e in "${SCENES[@]}"; do IFS='|' read -r key _ _ _ _ name _ <<< "$e"; echo -n "$name=$(state "$key") "; done)"
}

case "${1:-main}" in
    main) main ;;
    catch_up) catch_up ;;
    publish) cmd_publish ;;
    status) publish_status; cat "$W/STATUS.md" ;;
    *) echo "usage: $0 [main|publish|status]"; exit 2 ;;
esac
