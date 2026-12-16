#!/usr/bin/env bash
# VIGOR-GS ablations with the joint stage, on a Colab T4 through the Colab CLI. Run on this computer:
#
#   bash ablations.sh                 # everything: Drive folder, code upload, new T4 session, prepare, setup, check, run
#   bash ablations.sh run             # follow / restart the run in the existing session (finished work is skipped)
#   bash ablations.sh status          # status.json, the plan left, the last log lines
#   bash ablations.sh results         # the report (ablations_report.md)
#   bash ablations.sh stop            # stop the run (its progress is copied to Drive first)
#   bash ablations.sh release         # release the Colab VM
#   GPU=L4 bash ablations.sh          # an L4 instead (session vigor-abl-l4)
#   HIGH_MEM=0 bash ablations.sh      # a standard-RAM T4 (high RAM needs Colab Pro; the frozen-render caches use ~5-8 GB)
#
# What it does: continues the Kaggle ablation run (ablations_kaggle_t4.py, Phase II only, in vigor_gs/ablations/, never
# touched) in its own Drive folder vigor_gs/ablations_with_joint_stage/: every variant gets the joint stage after Phase II
# (scored as test/joint_4000), plus the no_joint ablation (full's Phase II model) and the no_separation ablation (one
# field fitted to the original images for the whole Phase I, without the plane sweep: no variant here reads
# reflection-removed images; scored on its direct image test/direct_16000; its own
# Phase I, about 3 h per scene on a T4, 2 h on an L4). Finished variants are skipped. Same plan as Kaggle: VSGD -r 1,
# WayveScene101 -r 2, 3D-FRONT-T -r 1, Phase I 16k / Phase II 4k, caps 500k / 200k Gaussians. See ablations.py and
# colab_ablations.py (the steps on the VM).
#
# Drive (gdrive:DACN_HK261/results/vigor_gs/ablations_with_joint_stage/):
#   runs/     copied once from ablations/runs/ (server side, never overwriting; without the per-view plane-sweep maps,
#             glass previews and videos), then continued by the run; copied back from the VM every 15 minutes
#   inputs/   copies of kaggle_inputs/data_*.tar and manifest.json      code/  this repository (uploaded each time)
#   logs/     job logs                                                  ablations_report.{md,json}  the report
#
# No step has a time limit: each one runs as a background job on the VM, and this script follows its log until it ends
# (over colab ssh). Ctrl+C stops following, not the job; `bash ablations.sh run` follows it again.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
HELPER="$SCRIPT_DIR/colab_ablations.py"
VIGOR_DRIVE="gdrive:DACN_HK261/results/vigor_gs"
DRIVE_ROOT="$VIGOR_DRIVE/ablations_with_joint_stage"
GPU="${GPU:-T4}"
case "$GPU" in T4|L4) ;; *) echo "Unsupported GPU: $GPU (T4 or L4)" >&2; exit 2 ;; esac
HIGH_MEM="${HIGH_MEM:-1}"
SESSION="${SESSION:-vigor-abl-${GPU,,}}"
POLL_SECONDS="${POLL_SECONDS:-60}"
EXEC_TIMEOUT=300  # per colab exec call (starting a job, reading a status), not a limit on the job itself
STEPS=("$@")
(( ${#STEPS[@]} )) || STEPS=(prepare setup check run)

for tool in colab rclone tar gzip ssh; do
  command -v "$tool" >/dev/null || { echo "Missing command: $tool" >&2; exit 1; }
done
for path in "$HELPER" "$SCRIPT_DIR/setup_colab_l4.sh" "$SCRIPT_DIR/ablations.py" "$SCRIPT_DIR/train_joint.py"; do
  [[ -f "$path" ]] || { echo "Missing source: $path" >&2; exit 1; }
done

copy_phase_two_runs() {  # once: ablations/runs -> ablations_with_joint_stage/runs, server side, never overwriting
  if rclone lsf "$DRIVE_ROOT/copied_from_ablations.json" 2>/dev/null | grep -q .; then
    echo "Drive folder ready: $DRIVE_ROOT (runs copied from ablations/ earlier)"
    return
  fi
  printf '\n==> copy the Phase II runs into %s (server side; about 11 GB, 4.4k files)\n' "$DRIVE_ROOT"
  rclone copy "$VIGOR_DRIVE/ablations/runs" "$DRIVE_ROOT/runs" --ignore-existing \
    --exclude 'sweep/*.pt' --exclude 'glass_preview/**' --exclude '*.mp4' --exclude '*.tmp' \
    --transfers 16 --checkers 32 --retries 5 --stats 1m --stats-one-line
  rclone copy "$VIGOR_DRIVE/kaggle_inputs" "$DRIVE_ROOT/inputs" --ignore-existing --include 'data_*.tar' --include 'manifest.json'
  # The check compares every copied file with its source (sizes); a mismatch stops here.
  rclone check "$VIGOR_DRIVE/ablations/runs" "$DRIVE_ROOT/runs" --one-way --size-only \
    --exclude 'sweep/*.pt' --exclude 'glass_preview/**' --exclude '*.mp4' --exclude '*.tmp'
  printf '{"source": "%s", "copied": "%s", "excluded": ["sweep/*.pt", "glass_preview/**", "*.mp4", "*.tmp"]}\n' \
    "$VIGOR_DRIVE/ablations/runs" "$(date '+%Y-%m-%d %H:%M:%S %z')" | rclone rcat "$DRIVE_ROOT/copied_from_ablations.json"
}

if [[ " ${STEPS[*]} " == *" prepare "* ]]; then
  copy_phase_two_runs

  printf '\n==> package the code\n'
  mkdir -p "$WORKSPACE/colab_upload"
  ARCHIVE="$WORKSPACE/colab_upload/vigor_gs_quan_dang_ablations.tar.gz"
  tar -czf "$ARCHIVE" -C "$WORKSPACE" \
    --exclude='vigor_gs_quan_dang/output' --exclude='vigor_gs_quan_dang/output_local_*' \
    --exclude='vigor_gs_quan_dang/report' --exclude='vigor_gs_quan_dang/assets' --exclude='vigor_gs_quan_dang/paper' \
    --exclude='*/.git' --exclude='*/.conda' --exclude='*/.cache' --exclude='*/.tmp' \
    --exclude='*/.pytest_cache' --exclude='*/__pycache__' --exclude='*.pyc' --exclude='*.so' \
    --exclude='*.egg-info' --exclude='*/build' --exclude='*/build.before-*' \
    --exclude='*.pth' --exclude='*.ply' --exclude='*.mp4' \
    vigor_gs_quan_dang
  ls -lh "$ARCHIVE"
  rclone copyto "$ARCHIVE" "$DRIVE_ROOT/code/vigor_gs_quan_dang.tar.gz" --drive-chunk-size 64M
  CODE_BYTES="$(stat -c %s "$ARCHIVE")"

  # `colab status` exits 0 even for a session that does not exist, so the list of active sessions decides.
  if colab --auth oauth2 sessions 2>/dev/null | grep -v '^\[colab\]' | grep -qw -- "$SESSION"; then
    printf '\n==> using the existing session %s\n' "$SESSION"
  else
    printf '\n==> new %s session %s\n' "$GPU" "$SESSION"
    flags=(--gpu "$GPU")
    [[ "$HIGH_MEM" == 1 ]] && flags+=(--high-mem)
    colab --auth oauth2 new -s "$SESSION" "${flags[@]}"
  fi
  printf '\n==> mount Drive (complete the authorization if prompted)\n'
  colab --auth oauth2 drivemount -s "$SESSION"
fi

helper() {  # helper <step> [KEY=VALUE ...]: one short colab exec of colab_ablations.py
  local step="$1"; shift
  local envs=(--env "VIGOR_ABL_STEP=$step" --env "VIGOR_GPU=$GPU")
  for kv in "$@"; do envs+=(--env "$kv"); done
  colab --auth oauth2 exec -s "$SESSION" --timeout "$EXEC_TIMEOUT" "${envs[@]}" -f "$HELPER"
}

SSH_OPTS=(-o "ProxyCommand=colab --auth oauth2 ssh --proxy-mode -s $SESSION" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null
          -o LogLevel=ERROR -o ServerAliveInterval=30 -o ServerAliveCountMax=4)
FOLLOW="${FOLLOW:-ssh}"  # FOLLOW=poll: one status line per POLL_SECONDS through colab exec instead

follow_job() {  # the job's log, live; returns its exit code (the job keeps running if this stops)
  local job="$1" code
  [[ "$FOLLOW" == poll ]] && { poll_job "$job"; return; }
  while true; do
    ssh "${SSH_OPTS[@]}" "root@$SESSION" "VIGOR_ABL_STEP=follow VIGOR_JOB=$job python3 -" < "$HELPER" && return 0
    code=$?
    case "$code" in
      255) echo; echo "(ssh to $SESSION dropped; the job keeps running; reconnecting in ${POLL_SECONDS}s, Ctrl+C to stop following)"; sleep "$POLL_SECONDS" ;;
      3) echo "The job $job is not running on this VM (new session?); start it with: bash ablations.sh $job" >&2; return 1 ;;
      *) echo "The job $job ended with exit code $code" >&2; return 1 ;;
    esac
  done
}

poll_job() {
  local job="$1" offset=0 out status state
  while true; do
    if ! out="$(helper poll "VIGOR_JOB=$job" "VIGOR_OFFSET=$offset" 2>&1)"; then
      printf '%s\n' "$out" | tail -n 3; echo "(could not reach the session; retrying)"; sleep "$POLL_SECONDS"; continue
    fi
    printf '%s\n' "$out" | grep -v '^__VIGOR_STATUS__' | grep -v '^\[colab\]' || true
    status="$(printf '%s\n' "$out" | grep '^__VIGOR_STATUS__' | tail -n 1)"
    offset="$(awk '{print $2}' <<<"$status")"; state="$(awk '{print $3}' <<<"$status")"
    [[ -n "$offset" ]] || offset=0
    case "$state" in
      running) sleep "$POLL_SECONDS" ;;
      missing) echo "The job $job is not running on this VM; start it with: bash ablations.sh $job" >&2; return 1 ;;
      0) return 0 ;;
      *) echo "The job $job ended with exit code $state" >&2; return 1 ;;
    esac
  done
}

for step in "${STEPS[@]}"; do
  case "$step" in
    prepare)
      printf '\n==> ablations (%s): %s\n' "$GPU" "$step"
      helper prepare "VIGOR_CODE_BYTES=${CODE_BYTES:-}"
      follow_job prepare ;;
    setup|check|run)
      printf '\n==> ablations (%s): %s\n' "$GPU" "$step"
      helper "$step"
      follow_job "$step" ;;
    status|results|stop)
      printf '\n==> ablations (%s): %s\n' "$GPU" "$step"
      helper "$step" ;;
    release)
      colab --auth oauth2 stop -s "$SESSION" ;;
    *) echo "Unknown step: $step (prepare, setup, check, run, status, results, stop, release)" >&2; exit 2 ;;
  esac
done

echo "VIGOR-GS ablations: ${STEPS[*]} done. Results: $DRIVE_ROOT/ (ablations_report.md, runs/)"
