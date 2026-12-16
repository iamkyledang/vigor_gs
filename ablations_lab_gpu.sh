#!/usr/bin/env bash
# VIGOR-GS ablations with the joint stage on the lab workstation (ws-phieu-449, RTX PRO 6000 24 GB) instead of Colab.
# It is the same run as ablations.sh: the same Drive folder (vigor_gs/ablations_with_joint_stage/), the same plan
# (ablations.py --profile kaggle_t4: resolutions, caps, schedule), finished variants skipped, an interrupted one resumed
# from its checkpoint (latest.pth). Run on this computer:
#
#   bash ablations_lab_gpu.sh            # push check run: code to the lab, environment check + plan, start and follow
#   bash ablations_lab_gpu.sh push       # copy the code to the lab (refused while the run is going)
#   bash ablations_lab_gpu.sh check      # pull runs/ from Drive, check the environment, print the plan (--dry_run)
#   bash ablations_lab_gpu.sh run        # start the run in the background on the lab (unless it runs) and follow it
#   bash ablations_lab_gpu.sh follow     # follow the live log again
#   bash ablations_lab_gpu.sh status     # running or not, status.json, the last log lines
#   bash ablations_lab_gpu.sh stop       # stop the run; what it wrote is copied to Drive first
#   bash ablations_lab_gpu.sh fps        # FPS of every finished run measured again on the lab GPU (measure_fps.py), written
#                                        # over the runs' FPS (render_stats.json, results.json), report rewritten, all copied
#                                        # to Drive; background job, followed live. FPS_ARGS="--force" measures again runs
#                                        # that already have fps_<gpu>.json
#   bash ablations_lab_gpu.sh fps-follow | fps-status | fps-stop    # the same as follow / status / stop for that job
# check, run, follow, status and stop also work when started on the lab itself, in $LAB_CODE.
#
# The residual candidates (2026-11-29) at the main-experiment configuration, every run trained from scratch, in
# their own Drive folder and lab folder (only they train there):
#   export DRIVE_ROOT=gdrive:DACN_HK261/results/vigor_gs/output/vigor_gs_v2 LAB_OUT=/user-data/vigor_gs_v2 \
#          PROFILE=lab_main ABLATION_ARGS="--only residual_lambda0,residual_ramp"
#   bash ablations_lab_gpu.sh check; bash ablations_lab_gpu.sh run     (status / follow / stop with the same exports)
#
# On the lab (all paths below can be overridden with the variables of the same name):
#   LAB_CODE  /user-data/Lighting_GS_ablations/vigor_gs_quan_dang   this repository, kept apart from the main-experiment
#             checkout (/user-data/Lighting_GS/vigor_gs_quan_dang), whose code and runs are not touched
#   LAB_ENV_REPO  /user-data/Lighting_GS/vigor_gs_quan_dang         its .conda environment (setup_lab_gpu.sh) is reused:
#             the CUDA sources under submodules/ are the same
#   LAB_DATA  /user-data/Lighting_GS/vigor_gs_data                  the three scenes (already there)
#   LAB_OUT   /user-data/vigor_ablations                            runs/ (a copy of Drive's), jobs/, the report
# The run copies runs/ and the report back to Drive every PUSH_MINUTES and at the end (newer files win, nothing on Drive
# is deleted), and its log to logs/lab_run_<time>.log. No step has a time limit. The run is a background job on the lab
# (setsid nohup): closing this terminal or Ctrl+C stops following it, not the run.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
# The lab login (user@host) is kept out of git: put LAB_SSH="${LAB_SSH:-user@host}" in lab_gpu/lab.env, or export LAB_SSH.
[[ -f "$SCRIPT_DIR/lab_gpu/lab.env" ]] && source "$SCRIPT_DIR/lab_gpu/lab.env"
LAB_SSH="${LAB_SSH:?set LAB_SSH=user@host, or put it in lab_gpu/lab.env}"
LAB_KEY="${LAB_KEY:-$HOME/.ssh/id_rsa}"
LAB_CODE="${LAB_CODE:-/user-data/Lighting_GS_ablations/vigor_gs_quan_dang}"
LAB_ENV_REPO="${LAB_ENV_REPO:-/user-data/Lighting_GS/vigor_gs_quan_dang}"
LAB_DATA="${LAB_DATA:-/user-data/Lighting_GS/vigor_gs_data}"
LAB_OUT="${LAB_OUT:-/user-data/vigor_ablations}"
DRIVE_ROOT="${DRIVE_ROOT:-gdrive:DACN_HK261/results/vigor_gs/ablations_with_joint_stage}"
PUSH_MINUTES="${PUSH_MINUTES:-15}"
RECONNECT_SECONDS="${RECONNECT_SECONDS:-60}"
SSH_OPTS=(-o UpdateHostKeys=no -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -o ConnectTimeout=30 -i "$LAB_KEY")
RUNS="$LAB_OUT/runs"
JOBS="$LAB_OUT/jobs"
FPS_ARGS="${FPS_ARGS:-}"  # extra flags of measure_fps.py (e.g. --force)
ABLATION_ARGS="${ABLATION_ARGS:-}"  # extra flags of every ablations.py call (e.g. --only residual_lambda0,residual_ramp)
PROFILE="${PROFILE:-kaggle_t4}"  # ablations.py --profile: kaggle_t4 (the ablation suite) or lab_main (main-experiment configuration)
JOB="${JOB:-run}"  # the background job the steps act on: run (ablations.py) or fps (measure_fps.py)
job_files() {
  LOG="$JOBS/$JOB.log"; EXIT_FILE="$JOBS/$JOB.exit"; PID_FILE="$JOBS/$JOB.pid"
  if [[ "$JOB" == run ]]; then WORKER_FILE="$JOBS/worker.pid"; else WORKER_FILE="$JOBS/${JOB}_worker.pid"; fi
}
job_files
PULL_EXCLUDES=(--exclude 'sweep/*.pt' --exclude 'glass_preview/**' --exclude '*.mp4' --exclude '*.tmp' --exclude '*.copying' --exclude '*.partial')
# A finished variant is known by its results.json and the report reads only JSON, so the model weights, point clouds and
# renders (about 7 GB per scene) are pulled only for the variants still to run (and the variants they copy Phase I from).
HEAVY_EXCLUDES=(--exclude '*.pth' --exclude '*.ply' --exclude '*.pt' --exclude '*.png' --exclude '*.jpg' --exclude '*.npy' --exclude '*.npz')
PUSH_EXCLUDES=(--exclude '*.tmp' --exclude '*.copying' --exclude '*.lock' --exclude '*.resume.tmp' --exclude '*.partial')
# Single-stream downloads: the multi-thread download of large files from Drive broke on the lab (sizes/md5 differ,
# "failed to find object after copy"); every failed file is retried.
RCLONE_FLAGS=(--multi-thread-streams 0 --transfers 4 --checkers 16 --retries 10 --low-level-retries 20 --stats 1m --stats-one-line)

say() { printf '[%s] %s\n' "$(date -u '+%H:%M:%S UTC')" "$*"; }

# ================================================================ on this computer

on_lab() {  # on_lab <lab step>: run this script's step on the lab (the pushed copy), passing the path settings
  if [[ "$SCRIPT_DIR" == "$LAB_CODE" ]]; then JOB="$JOB" FPS_ARGS="$FPS_ARGS" ABLATION_ARGS="$ABLATION_ARGS" PROFILE="$PROFILE" PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-}" bash "$LAB_CODE/ablations_lab_gpu.sh" "$1"; return; fi  # already on the lab
  ssh "${SSH_OPTS[@]}" "$LAB_SSH" \
    "JOB='$JOB' FPS_ARGS='$FPS_ARGS' ABLATION_ARGS='$ABLATION_ARGS' PROFILE='$PROFILE' PYTORCH_ALLOC_CONF='${PYTORCH_ALLOC_CONF:-}' LAB_CODE='$LAB_CODE' LAB_ENV_REPO='$LAB_ENV_REPO' LAB_DATA='$LAB_DATA' LAB_OUT='$LAB_OUT' DRIVE_ROOT='$DRIVE_ROOT' PUSH_MINUTES='$PUSH_MINUTES' bash '$LAB_CODE/ablations_lab_gpu.sh' $1"
}

push_code() {
  [[ "$SCRIPT_DIR" != "$LAB_CODE" ]] || { echo "push copies the code from your computer: run it there, not on the lab" >&2; return 1; }
  if ssh "${SSH_OPTS[@]}" "$LAB_SSH" "for j in run fps; do [ -f '$JOBS'/\$j.pid ] && [ ! -f '$JOBS'/\$j.exit ] && kill -0 \$(cat '$JOBS'/\$j.pid) 2>/dev/null && exit 0; done; exit 1"; then
    echo "A job (run or fps) is going on the lab; the code is not replaced under it (bash ablations_lab_gpu.sh stop / fps-stop first)." >&2
    return 1
  fi
  say "copy the code to $LAB_SSH:$LAB_CODE"
  # The same files as ablations.sh uploads to Colab; unpacked into a fresh folder, then swapped in.
  tar -czf - -C "$WORKSPACE" \
    --exclude='vigor_gs_quan_dang/output' --exclude='vigor_gs_quan_dang/output_local_*' \
    --exclude='vigor_gs_quan_dang/report' --exclude='vigor_gs_quan_dang/assets' --exclude='vigor_gs_quan_dang/paper' \
    --exclude='*/.git' --exclude='*/.conda' --exclude='*/.cache' --exclude='*/.tmp' \
    --exclude='*/.pytest_cache' --exclude='*/__pycache__' --exclude='*.pyc' --exclude='*.so' \
    --exclude='*.egg-info' --exclude='*/build' --exclude='*/build.before-*' \
    --exclude='*.pth' --exclude='*.ply' --exclude='*.mp4' \
    vigor_gs_quan_dang \
  | ssh "${SSH_OPTS[@]}" "$LAB_SSH" "set -e; parent=\$(dirname '$LAB_CODE'); mkdir -p \"\$parent\"; rm -rf \"\$parent/.incoming\"; mkdir \"\$parent/.incoming\"
      tar --no-same-owner -xzf - -C \"\$parent/.incoming\"; rm -rf '$LAB_CODE'; mv \"\$parent/.incoming/vigor_gs_quan_dang\" '$LAB_CODE'; rmdir \"\$parent/.incoming\"
      echo \"code on the lab: \$(du -sh '$LAB_CODE' | cut -f1) in $LAB_CODE\""
  # gaussian_renderer loads diff_surfel_anych from this checkout's submodules/ (built in place); the archive has no .so,
  # so the build of the environment's checkout is reused, after checking that the extension's sources are the same.
  ssh "${SSH_OPTS[@]}" "$LAB_SSH" "set -e; ext=submodules/diff-surfel-anych
      sources() { (cd \"\$1/\$ext\" && find . -path './build*' -prune -o \\( -name '*.cu' -o -name '*.h' -o -name '*.cpp' -o -name '*.py' \\) -print | sort | xargs md5sum | md5sum); }
      if [ \"\$(sources '$LAB_ENV_REPO')\" != \"\$(sources '$LAB_CODE')\" ]; then
        echo 'diff-surfel-anych differs from the build in $LAB_ENV_REPO: build it in $LAB_CODE (python setup.py build_ext --inplace)' >&2; exit 1; fi
      cp '$LAB_ENV_REPO'/\$ext/diff_surfel_anych/_C*.so '$LAB_CODE'/\$ext/diff_surfel_anych/
      echo 'diff_surfel_anych: compiled extension copied from $LAB_ENV_REPO (same sources)'"
}

follow() {  # the run's log, live, until it ends; reconnects when ssh drops
  local code
  while true; do
    if on_lab lab_follow; then return 0; fi
    code=$?
    case "$code" in
      255) echo; say "ssh to the lab dropped; the run keeps going. Reconnecting in ${RECONNECT_SECONDS}s (Ctrl+C to stop following)"; sleep "$RECONNECT_SECONDS" ;;
      99) echo "No run on the lab: start it with  bash ablations_lab_gpu.sh run" >&2; return 1 ;;
      *) echo "The run ended with exit code $code (bash ablations_lab_gpu.sh status)" >&2; return "$code" ;;
    esac
  done
}

# ================================================================ on the lab

activate() {
  export PATH="$HOME/.local/bin:$PATH"  # rclone
  command -v rclone >/dev/null || { echo "rclone not found on the lab (bash setup_lab_gpu.sh rclone)" >&2; return 1; }
  set +eu
  # setup_lab_gpu.sh finds its .conda through VIGOR_REPO; its default is the lab's /user-data layout, so name the
  # environment's checkout explicitly (a Google Cloud VM keeps it under ~/work).
  export VIGOR_REPO="$LAB_ENV_REPO"
  # shellcheck disable=SC1091
  source "$LAB_ENV_REPO/setup_lab_gpu.sh" --activate-only
  local rc=$?
  set -eu
  (( rc == 0 )) || { echo "Could not activate the environment of $LAB_ENV_REPO" >&2; return 1; }
  cd "$LAB_CODE"
}

ablations() { local extra=(); read -ra extra <<< "$ABLATION_ARGS"; python -u ablations.py --profile "$PROFILE" --root "$RUNS" --data "$LAB_DATA" "${extra[@]}" "$@"; }

pull_runs() {  # needs activate (the plan comes from ablations.py --dry_run)
  mkdir -p "$RUNS"
  say "Drive -> lab: the results, configs and logs of every run ($DRIVE_ROOT/runs -> $RUNS, newer files win)"
  rclone copy "$DRIVE_ROOT/runs" "$RUNS" "${PULL_EXCLUDES[@]}" "${HEAVY_EXCLUDES[@]}" --update "${RCLONE_FLAGS[@]}"
  local plan dirs dir
  plan="$(ablations --dry_run)" || { printf '%s\n' "$plan"; return 1; }
  printf '%s\n' "$plan"
  # "  scene/name: to run ..." and, for a variant that copies Phase I, "... (Phase I copied from source)"
  dirs="$( { printf '%s\n' "$plan" | sed -nE 's#^  ([a-z0-9_]+/[a-z0-9_]+): to run.*#\1#p'
            printf '%s\n' "$plan" | sed -nE 's#^  ([a-z0-9_]+)/[a-z0-9_]+: to run.*\(Phase I copied from ([a-z0-9_]+)\).*#\1/\2#p'; } | sort -u)"
  for dir in $dirs; do
    if ! rclone lsf "$DRIVE_ROOT/runs/$dir" --max-depth 1 > /dev/null 2>&1; then
      say "Drive -> lab: $dir is not on Drive yet (a new run: nothing to resume)"; continue
    fi
    say "Drive -> lab: everything of $dir (still to run)"
    rclone copy "$DRIVE_ROOT/runs/$dir" "$RUNS/$dir" "${PULL_EXCLUDES[@]}" --update "${RCLONE_FLAGS[@]}"
  done
}

relocate_runs() {  # runs started on another machine (the Google Cloud VM): point their configs at this machine's folders
  # Later steps read the scene from <model>/config.json (source_path), so a resumed run needs the path of this machine;
  # the scene is found by its last two folders (as in plan.json), the model by where the config lies.
  python - "$RUNS" "$LAB_DATA" <<'PY'
import json, os, sys
from pathlib import Path
runs, data = Path(sys.argv[1]), Path(sys.argv[2])
for config in sorted(list(runs.glob('*/*/config.json')) + list(runs.glob('*/*/*/config.json'))):
    try:
        values = json.loads(config.read_text())
    except (OSError, ValueError):
        continue
    model = config.parent if config.parent.parent.parent == runs else config.parent.parent
    changed = {}
    source = values.get('source_path')
    if source and not (Path(source) / 'colmap' / 'frames.json').exists():
        here = data / Path(source).parent.name / Path(source).name
        if (here / 'colmap' / 'frames.json').exists():
            changed['source_path'] = str(here)
    if values.get('model_path') and values['model_path'] != str(model):
        changed['model_path'] = str(model)
    if changed:
        values.update(changed)
        temporary = config.with_name(config.name + '.tmp')
        temporary.write_text(json.dumps(values, indent=2))
        os.replace(temporary, config)
        print(f'  {config.relative_to(runs)}: ' + ', '.join(f'{k} -> {v}' for k, v in changed.items()))
PY
}

push_runs() {
  rclone copy "$RUNS" "$DRIVE_ROOT/runs" "${PUSH_EXCLUDES[@]}" --update "${RCLONE_FLAGS[@]}" || return 1
  local name
  for name in ablations_report.md ablations_report.json; do
    [[ -f "$LAB_OUT/$name" ]] && { rclone copyto "$LAB_OUT/$name" "$DRIVE_ROOT/$name" || return 1; }
  done
  return 0
}

running() { [[ -f "$PID_FILE" && ! -f "$EXIT_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; }

missing_sources() {  # scene paths recorded in the runs' configs that do not exist here (a problem only for unfinished runs)
  python - "$RUNS" <<'PY'
import json, sys
from pathlib import Path
for config in sorted(Path(sys.argv[1]).glob('*/*/config.json')):
    try:
        source = json.loads(config.read_text()).get('source_path')
    except (OSError, ValueError):
        continue
    if source and not (Path(source) / 'colmap' / 'frames.json').exists():
        print(f'  {config.parent.relative_to(sys.argv[1])}: {source}')
PY
}

lab_check() {
  activate
  mkdir -p "$LAB_OUT"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  df -h "$LAB_OUT" | tail -1
  if running; then say "the run is going: the plan below reads its runs as they are"; ablations --dry_run; else pull_runs; relocate_runs; fi
  local missing
  missing="$(missing_sources)"
  [[ -z "$missing" ]] || printf 'Scene paths recorded in configs but absent on the lab (fine for finished variants):\n%s\n' "$missing"
}

lab_start() {
  mkdir -p "$JOBS"
  if running; then say "the run is already going (pid $(cat "$PID_FILE"))"; return 0; fi
  rm -f "$EXIT_FILE"
  : > "$LOG"
  local worker=lab_work
  [[ "$JOB" == run ]] || worker="lab_${JOB}_work"
  setsid nohup bash -c "JOB='$JOB' FPS_ARGS='$FPS_ARGS' bash '$LAB_CODE/ablations_lab_gpu.sh' $worker; echo \$? > '$EXIT_FILE'" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PID_FILE"
  say "$JOB started on the lab (pid $!, log $LOG)"
}

lab_fps_work() {  # the background job: the runs' weights from Drive, measure_fps.py (written over the FPS), the report, Drive
  activate
  if [[ -f "$JOBS/run.pid" && ! -f "$JOBS/run.exit" ]] && kill -0 "$(cat "$JOBS/run.pid")" 2>/dev/null; then
    say "the ablation run is going on this GPU: it would slow the frames down. Wait for it (or stop it), then run fps again."
    exit 1
  fi
  echo $$ > "$WORKER_FILE"
  local started code=0 ok=1 name fps_args=()
  started="$(date -u '+%Y%m%d_%H%M%S')"
  read -ra fps_args <<< "$FPS_ARGS"
  say "FPS of the ablations on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv  # another program on the GPU slows the frames
  mkdir -p "$RUNS"
  say "Drive -> lab: configs, glass planes, scores and model weights of every run (no point clouds, no renders)"
  rclone copy "$DRIVE_ROOT/runs" "$RUNS" "${PULL_EXCLUDES[@]}" --exclude '*.ply' --exclude 'test/**' --exclude 'train/**' \
    --exclude 'sweep/**' --exclude '*.png' --exclude '*.jpg' --update "${RCLONE_FLAGS[@]}"
  python -u measure_fps.py --root "$RUNS" --data "$LAB_DATA" "${fps_args[@]}" || code=$?
  say "the report again, with the new FPS"
  ablations --report > /dev/null || code=$?
  say "lab -> Drive: fps_<gpu>.json, render_stats.json, results.json of the runs; the FPS tables and the report"
  rclone copy "$RUNS" "$DRIVE_ROOT/runs" --include '*/*/fps_*.json' --include '*/*/render_stats.json' --include '*/*/results.json' \
    --update "${RCLONE_FLAGS[@]}" || ok=0
  for name in "$LAB_OUT"/fps_*.md "$LAB_OUT"/fps_*.csv "$LAB_OUT/ablations_report.md" "$LAB_OUT/ablations_report.json"; do
    [[ -f "$name" ]] && { rclone copyto "$name" "$DRIVE_ROOT/$(basename "$name")" || ok=0; }
  done
  rclone copyto "$LOG" "$DRIVE_ROOT/logs/lab_fps_${started}.log" || ok=0
  if (( ok )); then say "Drive copy complete: $DRIVE_ROOT"; else say "Drive copy INCOMPLETE: run  bash ablations_lab_gpu.sh fps  again (measured runs are not measured again)"; (( code )) || code=1; fi
  exit "$code"
}

lab_work() {  # the background job: pull, ablations.py, copies to Drive every PUSH_MINUTES and at the end
  activate
  say "VIGOR-GS ablations ($PROFILE plan) on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  pull_runs
  relocate_runs
  local started child pusher code ok=1
  started="$(date -u '+%Y%m%d_%H%M%S')"
  echo $$ > "$WORKER_FILE"  # `stop` signals this process only
  ( trap 'kill $(jobs -p) 2>/dev/null; exit 0' TERM  # ends with its sleep (an in-flight copy finishes first)
    while true; do
      sleep $(( PUSH_MINUTES * 60 )) & wait $!
      if push_runs; then say "runs copied to Drive"; else say "copy to Drive incomplete; retried at the next copy"; fi
    done ) &
  pusher=$!
  local extra=(); read -ra extra <<< "$ABLATION_ARGS"
  setsid python -u ablations.py --profile "$PROFILE" --root "$RUNS" --data "$LAB_DATA" "${extra[@]}" &  # its own process group
  child=$!
  trap 'kill -TERM -- "-$child" 2>/dev/null || kill -TERM "$child" 2>/dev/null || true' TERM INT
  code=0
  wait "$child" || code=$?
  while kill -0 "$child" 2>/dev/null; do wait "$child" || code=$?; done  # a trapped signal interrupts wait
  trap '' INT; trap - TERM  # a second Ctrl+C must not cut the final Drive copy short
  kill "$pusher" 2>/dev/null || true
  wait "$pusher" 2>/dev/null || true
  say "ablations.py ended with exit code $code; final copy of the runs and the report to Drive (wait for \"Drive copy complete\"; Ctrl+C is ignored now)"
  push_runs || ok=0
  rclone copyto "$LOG" "$DRIVE_ROOT/logs/lab_run_${started}.log" || ok=0
  if (( ok )); then
    say "Drive copy complete: $DRIVE_ROOT"
  else
    say "Drive copy INCOMPLETE: run  bash ablations_lab_gpu.sh run  again (finished work is skipped)"
    (( code )) || code=1
  fi
  exit "$code"
}

lab_follow() {
  [[ -f "$LOG" ]] || exit 3
  if ! running && [[ ! -f "$EXIT_FILE" ]]; then exit 99; fi  # no job (99: never a job's own exit code here)
  tail -n 200 -f "$LOG" &
  local tailer=$!
  trap 'kill "$tailer" 2>/dev/null' EXIT
  local parent=$PPID
  while running; do
    sleep 2
    [[ "$(ps -o ppid= -p $$ | tr -d ' ')" == "$parent" ]] || exit 0  # ssh closed: stop following
  done
  sleep 2
  exit "$(cat "$EXIT_FILE" 2>/dev/null || echo 1)"
}

lab_status() {
  if running; then echo "$JOB: going (pid $(cat "$PID_FILE"))"
  elif [[ -f "$EXIT_FILE" ]]; then echo "$JOB: ended, exit code $(cat "$EXIT_FILE")"
  else echo "$JOB: not started"; fi
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  if [[ -f "$RUNS/status.json" ]]; then
    python3 - "$RUNS/status.json" <<'PY'
import json, sys
for scene, variants in json.load(open(sys.argv[1])).items():
    print(f'{scene:8}', '  '.join(f'{name}={v.get("state")}' for name, v in variants.items()))
PY
  fi
  [[ -f "$LOG" ]] && { echo "--- last lines of $LOG"; tr '\r' '\n' < "$LOG" | grep -v '^\s*$' | tail -n 15; }
}

lab_stop() {
  if ! running; then echo "No $JOB job is going on the lab."; return 0; fi
  if [[ "$JOB" != run ]]; then  # measure_fps.py writes each run's files atomically: stopping loses only the run being timed
    kill -TERM -- "-$(cat "$PID_FILE")" 2>/dev/null || kill -TERM "$(cat "$PID_FILE")"
    say "$JOB stopped (bash ablations_lab_gpu.sh fps starts it again; measured runs are kept)"; return 0
  fi
  # The worker only: it stops ablations.py (and its training process), then copies what they wrote to Drive.
  kill -TERM "$(cat "$WORKER_FILE")"
  say "stop sent; the job copies its results to Drive before it ends (bash ablations_lab_gpu.sh status)"
}

# ================================================================ dispatch

STEPS=("$@")
(( ${#STEPS[@]} )) || STEPS=(push check run)
for step in "${STEPS[@]}"; do
  case "$step" in
    fps|fps-follow|fps-status|fps-stop) JOB=fps; job_files ;;
    push|check|run|start|follow|follow-once|status|stop) JOB=run; job_files ;;
    *) ;;  # lab_* steps: the job comes with JOB from the caller
  esac
  case "$step" in
    push) push_code ;;
    fps) printf '\n==> fps (lab)\n'; on_lab lab_start; follow ;;
    fps-follow) follow ;;
    fps-status) on_lab lab_status ;;
    fps-stop) on_lab lab_stop ;;
    check) printf '\n==> check (lab)\n'; on_lab lab_check ;;
    run) printf '\n==> run (lab)\n'; on_lab lab_start; follow ;;
    start) on_lab lab_start ;;  # start without following (gcp_vigor.sh)
    follow-once) on_lab lab_follow ;;  # one attempt, its exit code returned: 255 = ssh lost, 99 = no job (gcp_vigor.sh)
    follow) follow ;;
    status) on_lab lab_status ;;
    stop) on_lab lab_stop ;;
    lab_check|lab_start|lab_work|lab_fps_work|lab_follow|lab_status|lab_stop) "$step" ;;
    *) echo "Unknown step: $step (push, check, run, follow, status, stop, fps, fps-follow, fps-status, fps-stop)" >&2; exit 2 ;;
  esac
done
