#!/usr/bin/env bash
# GLINT WayveScene101/scene_001 -r 2, spatial_scale 30.898 on the lab GPU (ws-phieu-499), continuing the Kaggle run
# (reruns_kaggle_t4.py job glint_wayve_r2_scale, stopped at step 7000 on 2026-12-06) in the same Drive run folder.
#
#   tmux new -s glint_wayve 'bash ~/glint_wayve/glint_wayve_lab.sh'      (attach: tmux attach -t glint_wayve)
#
# Same command and settings as the Kaggle job (--ray-chunk-size 0 --num-workers 2 are part of GLINT's resume
# signature); the scene data is data_wayve_scene_001.tar from the reruns inputs (sha256 checked), so GLINT's
# content-based resume check accepts the Kaggle checkpoint.
# Drive sync as on Kaggle: the run folder every SYNC_SECONDS without latest.pt and the numbered checkpoints, then the
# newest checkpoints/step_NNNNNN.pt under its own name; KEEP of them stay on Drive and here. At the start the newest
# step file on Drive becomes checkpoints/latest.pt when it is newer than the local one. On exit (finished, error or
# Ctrl+C): a final push and a check that the Drive copy is complete. No time limits.
set -uo pipefail

BASE="${GLINT_WAYVE_BASE:-$HOME/glint_wayve}"
DRIVE_RUN="gdrive:DACN_HK261/results/baselines_summary/reruns/runs/GLINT/WayveScene101_scene_001_r2_scale30.9"
DRIVE_LOGS="gdrive:DACN_HK261/results/baselines_summary/reruns/logs/glint_lab"
RUN="$BASE/run"                       # = the Drive run folder
DATA="$BASE/datasets/WayveScene101"
# GLINT's resume check identifies the scene by the last two parts of the _prepared path: on Kaggle it was
# .../glint_prepared/GLINT/WayveScene101_scene_001_r2_scale30.9/scene_001/_prepared, so the same tail is kept here.
PREPARED="$BASE/prepared/GLINT/WayveScene101_scene_001_r2_scale30.9"
LOGS="$BASE/logs"
MODEL="$RUN/wayvescene101/scene_001"
SYNC_SECONDS=600
KEEP=2
export PATH="$HOME/.local/bin:$PATH"
FILTERS=(--exclude '*.tmp' --exclude '*.partial' --exclude '*.write' --exclude '_prepared/**'
         --exclude 'checkpoints/step_*.pt' --exclude 'checkpoints/latest.pt' --exclude 'checkpoints.previous_*/**'
         --exclude '*.lock')

say() { echo "[$(date '+%H:%M:%S')] $*"; }

pull() {
    say "Drive -> here: $DRIVE_RUN"
    rclone copy "$DRIVE_RUN" "$RUN" "${FILTERS[@]}" --transfers 8 --checkers 16 || return 1
    local drive_newest local_newest
    drive_newest="$(rclone lsf "$DRIVE_RUN/wayvescene101/scene_001/checkpoints" --files-only --include 'step_*.pt' | sort | tail -1)"
    local_newest="$(ls "$MODEL/checkpoints" 2>/dev/null | grep -E '^step_[0-9]+\.pt$' | sort | tail -1)"
    if [[ -z "$drive_newest" ]]; then
        say "no step_*.pt on Drive"
    elif [[ -f "$MODEL/checkpoints/latest.pt" && ! "$drive_newest" > "$local_newest" ]]; then
        say "resume: local latest.pt (newest local $local_newest, Drive $drive_newest)"
    else
        mkdir -p "$MODEL/checkpoints"
        rclone copyto "$DRIVE_RUN/wayvescene101/scene_001/checkpoints/$drive_newest" "$MODEL/checkpoints/latest.pt.partial" || return 1
        mv "$MODEL/checkpoints/latest.pt.partial" "$MODEL/checkpoints/latest.pt"
        say "resume: Drive $drive_newest -> checkpoints/latest.pt"
    fi
}

push() {
    rclone copy "$RUN" "$DRIVE_RUN" "${FILTERS[@]}" --transfers 4 --checkers 8 --drive-chunk-size 64M --retries 3 || return 1
    local folder="$MODEL/checkpoints" remote="$DRIVE_RUN/wayvescene101/scene_001/checkpoints" newest on_drive
    newest="$(ls "$folder" 2>/dev/null | grep -E '^step_[0-9]+\.pt$' | sort | tail -1)"
    if [[ -n "$newest" ]]; then
        on_drive="$(rclone lsf "$remote" --files-only --include 'step_*.pt' | sort)" || return 1
        if ! grep -qx "$newest" <<<"$on_drive"; then
            rclone copyto "$folder/$newest" "$remote/$newest" --drive-chunk-size 64M --retries 3 || return 1
            say "[sync] checkpoint $newest -> Drive"
            on_drive="$(printf '%s\n%s\n' "$on_drive" "$newest" | grep . | sort)"
        fi
        rclone deletefile "$remote/latest.pt" >/dev/null 2>&1 || true   # step files replace it on Drive
        head -n -"$KEEP" <<<"$on_drive" | while read -r old; do [[ -n "$old" ]] && rclone deletefile "$remote/$old"; done
        ls "$folder" | grep -E '^step_[0-9]+\.pt$' | sort | head -n -"$KEEP" | while read -r old; do rm -f "$folder/$old"; done
    fi
    rclone copy "$LOGS" "$DRIVE_LOGS" --transfers 2 --retries 3
}

verify() {
    local ok=0 newest size remote_size
    rclone check "$RUN" "$DRIVE_RUN" --one-way --size-only "${FILTERS[@]}" || ok=1
    newest="$(ls "$MODEL/checkpoints" 2>/dev/null | grep -E '^step_[0-9]+\.pt$' | sort | tail -1)"
    if [[ -n "$newest" ]]; then
        size="$(stat -c %s "$MODEL/checkpoints/$newest")"
        remote_size="$(rclone lsjson "$DRIVE_RUN/wayvescene101/scene_001/checkpoints/$newest" | python3 -c 'import json,sys; e=json.load(sys.stdin); print(e[0]["Size"] if e else -1)')"
        [[ "$size" == "$remote_size" ]] || { say "WARNING: $newest on Drive: $remote_size bytes, here $size"; ok=1; }
    fi
    if [[ $ok -eq 0 ]]; then say "DRIVE COPY VERIFIED"; else say "WARNING: the Drive copy differs; run this script again to push"; fi
}

mkdir -p "$RUN" "$PREPARED" "$LOGS"
[[ -f "$DATA/scene_001/colmap/frames.json" && -d "$DATA/scene_001/glint/diffrens" ]] || { say "missing scene data in $DATA"; exit 1; }
pull || { say "pull from Drive failed"; exit 1; }

cd /user-data/Lighting_GS/GLINT || exit 1
export GLINT_RESULTS_LOCAL="$RUN" GLINT_LOGS_LOCAL="$LOGS"
source ./setup_lab_gpu.sh || exit 1
_glint_activate || exit 1

(while sleep "$SYNC_SECONDS"; do push >>"$LOGS/sync.log" 2>&1 || echo "[$(date '+%H:%M:%S')] sync failed; retried next time" >>"$LOGS/sync.log"; done) &
SYNC_PID=$!
finish() {
    kill "$SYNC_PID" 2>/dev/null; wait "$SYNC_PID" 2>/dev/null
    say "final push to Drive"
    push && verify
}
trap finish EXIT

LOG="$LOGS/glint_wayve_$(date -u +%Y%m%d_%H%M%S).log"
say "log: $LOG   (Drive sync every $((SYNC_SECONDS / 60)) min: $LOGS/sync.log)"
.conda/bin/python -u run_wayvescene.py --scenes scene_001 -r 2 --spatial-scale 30.898 --ray-chunk-size 0 --num-workers 2 \
    --data-root "$DATA" --output-root "$PREPARED" 2>&1 | tee "$LOG"
code=${PIPESTATUS[0]}
if [[ $code -eq 0 && -f "$MODEL/results.json" ]]; then
    say "FINISHED: $MODEL/results.json"
else
    say "GLINT stopped (exit $code); run this script again to resume from the last checkpoint"
fi
exit "$code"
