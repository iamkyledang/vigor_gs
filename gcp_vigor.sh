#!/usr/bin/env bash
# VIGOR-GS v2 runs (ablations.py --profile lab_main: residual_lambda0 / residual_ramp, main-experiment configuration,
# every run from scratch) on a Google Cloud GPU VM, driven from this computer only. Results go to the same Drive folder
# as on the lab (vigor_gs/output/vigor_gs_v2), through ablations_lab_gpu.sh pointed at the VM.
#
#   bash gcp_vigor.sh up                     # THE one command: create the VM if missing, set it up if not done, start or
#                                            # resume the runs and follow the live log (run it again any time to re-attach)
#   bash gcp_vigor.sh detach                 # the same as `up`, in the background (like a detached tmux session):
#                                            # closing the terminal does not stop it; this computer must stay on and online
#   bash gcp_vigor.sh attach                 # the live log of the detached `up` (Ctrl+C detaches again). After this
#                                            # computer was turned off: attach starts a new watcher and shows the live log
#   bash gcp_vigor.sh detach-stop            # end the background `up` here (the runs on the VM keep going)
#   bash gcp_vigor.sh resume                 # after `stop`: start the VM and the runs again, detached (each phase
#                                            # continues from its latest.pth; finished runs are skipped)
#   bash gcp_vigor.sh gpu-check              # can this project run a GPU now? (quotas; nothing is created)
#   bash gcp_vigor.sh request-quota          # file the quota increases the chosen GPU needs (Google reviews them)
#   bash gcp_vigor.sh create                 # create the VM, trying zones until one has capacity (billing starts)
#   bash gcp_vigor.sh setup                  # code + 3 scenes + rclone config to the VM, build the environment (live)
#   bash gcp_vigor.sh check                  # pull the Drive folder on the VM, print the plan (6 runs "to run")
#   bash gcp_vigor.sh run                    # start (or resume) the 6 runs and follow the live log; a preempted Spot
#                                            # VM is started again and the runs resume from their checkpoints
#   bash gcp_vigor.sh follow                 # follow the live log again (Ctrl+C stops following, not the runs)
#   bash gcp_vigor.sh status | stop          # job status / stop the job (results copied to Drive first)
#   bash gcp_vigor.sh ssh                    # a shell on the VM
#   bash gcp_vigor.sh vm-stop | vm-start     # stop / start the VM (a stopped VM bills only its disk)
#   bash gcp_vigor.sh delete                 # delete the VM and its disk (gcloud asks to confirm)
#
# Settings (environment variables):
#   GPU=l4 (default)  g2-standard-8:  1 x L4 24 GB, 8 vCPU, 32 GB RAM (~2x slower than the lab GPU). The project's quota
#                     allows exactly one L4 (2026-11-30); the RTX PRO 6000 request was denied.
#   GPU=g4            g4-standard-48: 1 x RTX PRO 6000 96 GB, 48 vCPU, 180 GB RAM (needs the RTX PRO 6000 quota)
#   SPOT=1 (default)  Spot VM (~60% cheaper; Google may stop it at any time, `run` starts it again); SPOT=0 standard
#   GCP_ZONES="us-central1-b ..."   zones tried in order by `create` (defaults below, cheapest region first)
#   ABLATION_ARGS     default "--only residual_lambda0,residual_ramp --scenes vsgd,wayve,3dfront --order variant": all 6 runs (lambda 0 on the 3 scenes, then lambda 1); finished runs are skipped
#                     (L4 Spot: ~190-260 h, ~$105-145 of the credits; VSGD first, then Wayve, then 3D-FRONT-T)
#   AUTO_POWEROFF=1   the VM powers itself off 2 minutes after the job ends (credits stop, except the disk)
#   QUOTA_EMAIL       contact address for request-quota (optional; Google may ask for one)
#
# Do not run these variants on the lab at the same time: both would write the same runs in vigor_gs_v2 on Drive.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PROJECT="${GCP_PROJECT:-vigorgs}"
GPU="${GPU:-l4}"
SPOT="${SPOT:-1}"
case "$GPU" in
  g4) MACHINE=g4-standard-48; DISK_TYPE=hyperdisk-balanced; GPU_CPUS=48; FAMILY=NVIDIA_RTX_PRO_6000
      DEFAULT_ZONES="us-central1-b us-central1-c us-central1-f us-east4-b us-east4-c us-west1-a us-west1-b us-west1-c" ;;
  l4) MACHINE=g2-standard-8; DISK_TYPE=pd-balanced; GPU_CPUS=8; FAMILY=NVIDIA_L4
      # US first (cheapest), then Singapore (~20% more, closest to Vietnam) and the Netherlands, when the US has no free L4
      DEFAULT_ZONES="us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west1-c asia-southeast1-a asia-southeast1-b asia-southeast1-c europe-west4-a europe-west4-b europe-west4-c" ;;
  *) echo "GPU must be g4 or l4" >&2; exit 2 ;;
esac
ZONES="${GCP_ZONES:-$DEFAULT_ZONES}"
NAME="${GCP_VM:-vigor-gs-$GPU}"
DISK_GB="${DISK_GB:-200}"  # env + CUDA toolkit ~15 GB, scenes ~8 GB, 6 runs with checkpoints ~40 GB; the project's
                           # balanced/SSD disk quota (SSD_TOTAL_GB) is 250 GB per region
IMAGE_FAMILY="${IMAGE_FAMILY:-common-cu129-ubuntu-2204-nvidia-580}"  # Deep Learning VM: NVIDIA driver 580 (Blackwell ok)
IMAGE_PROJECT=deeplearning-platform-release
AUTO_POWEROFF="${AUTO_POWEROFF:-1}"
WATCH_SECONDS="${WATCH_SECONDS:-120}"  # how often a stopped VM / lost connection is checked again while following
STATE_DIR="$SCRIPT_DIR/.cache"; ZONE_FILE="$STATE_DIR/gcp_vigor_$NAME.zone"

REMOTE_USER="${GCP_USER:-$USER}"  # gcloud compute ssh logs in with the local user name
WORK="/home/$REMOTE_USER/work"
export LAB_KEY="$HOME/.ssh/google_compute_engine"
export LAB_CODE="$WORK/Lighting_GS_ablations/vigor_gs_quan_dang" LAB_ENV_REPO="$WORK/Lighting_GS/vigor_gs_quan_dang"
export LAB_DATA="$WORK/Lighting_GS/vigor_gs_data" LAB_OUT="$WORK/vigor_gs_v2"
export DRIVE_ROOT="${DRIVE_ROOT:-gdrive:DACN_HK261/results/vigor_gs/output/vigor_gs_v2}" PROFILE=lab_main
export ABLATION_ARGS="${ABLATION_ARGS:---only residual_lambda0,residual_ramp --scenes vsgd,wayve,3dfront --order variant}"
# 24 GB L4: the joint stage peaked at 19.3-20.5 GB in the main runs; expandable segments avoid fragmentation OOMs.
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
LOCAL_DATA="${LOCAL_DATA:-$WORKSPACE/vigor_gs_data}"
SCENE_DIRS=(VSGD/0758 WayveScene101/scene_001 3D-FRONT-T/scene_1)

say() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
gc() { gcloud --project "$PROJECT" "$@"; }
zone() { [[ -f "$ZONE_FILE" ]] && cat "$ZONE_FILE" || { echo "No VM recorded: run  bash gcp_vigor.sh create" >&2; exit 1; }; }
vm_status() { gc compute instances describe "$NAME" --zone "$(zone)" --format='value(status)' 2>/dev/null || echo MISSING; }
vm_ip() { gc compute instances describe "$NAME" --zone "$(zone)" --format='value(networkInterfaces[0].accessConfigs[0].natIP)'; }
remote() { gc compute ssh "$NAME" --zone "$(zone)" --command "$1"; }

quota_value() {  # quota_value <quotaId> [dimension filter, e.g. gpu_family=NVIDIA_RTX_PRO_6000,region=us-central1]
  gc beta quotas info describe "$1" --service=compute.googleapis.com --format=json 2>/dev/null | python3 -c "
import json, sys
want = dict(kv.split('=') for kv in '${2:-}'.split(',') if kv)
best = None
for info in json.load(sys.stdin).get('dimensionsInfos', []):
    dims = info.get('dimensions', {}) or {}
    locations = info.get('applicableLocations', []) or []
    if any(k != 'region' and dims.get(k) != v for k, v in want.items()):
        continue
    if 'region' in want and want['region'] not in locations and dims.get('region') != want['region']:
        continue
    value = info.get('details', {}).get('value')
    best = int(value) if value is not None else 0
    if dims: break  # a specific dimension beats the default
print(best if best is not None else 0)"
}

gpu_check() {
  local global cpus region ok=1 family_ok
  global="$(gc compute project-info describe --format=json | python3 -c "import json,sys;print(int({q['metric']:q['limit'] for q in json.load(sys.stdin)['quotas']}.get('GPUS_ALL_REGIONS',0)))")"
  cpus="$(gc compute project-info describe --format=json | python3 -c "import json,sys;print(int({q['metric']:q['limit'] for q in json.load(sys.stdin)['quotas']}.get('CPUS_ALL_REGIONS',0)))")"
  say "project $PROJECT, GPU=$GPU ($MACHINE, $([[ "$SPOT" == 1 ]] && echo Spot || echo standard))"
  printf '  %-44s %s (need >= 1)\n' "GPUs, all regions (GPUS_ALL_REGIONS)" "$global"; (( global >= 1 )) || ok=0
  printf '  %-44s %s (need >= %s)\n' "vCPUs, all regions (CPUS_ALL_REGIONS)" "$cpus" "$GPU_CPUS"; (( cpus >= GPU_CPUS )) || ok=0
  family_ok=0
  for region in $(printf '%s\n' $ZONES | sed 's/-[a-z]$//' | sort -u); do
    local value
    if [[ "$GPU" == g4 ]]; then value="$(quota_value GPUS-PER-GPU-FAMILY-per-project-region "gpu_family=$FAMILY,region=$region")"
    else value="$(gc compute regions describe "$region" --format=json | python3 -c "import json,sys;print(int({q['metric']:q['limit'] for q in json.load(sys.stdin)['quotas']}.get('NVIDIA_L4_GPUS',0)))")"; fi
    printf '  %-44s %s\n' "$FAMILY GPUs in $region" "$value"
    (( value >= 1 )) && family_ok=1
  done
  (( family_ok )) || ok=0
  if (( ok )); then
    say "quotas allow one $GPU VM. Whether a zone has a free GPU right now is only known when creating: bash gcp_vigor.sh create"
  else
    say "NOT runnable yet: a quota above is too low. File the increases with  bash gcp_vigor.sh request-quota  (Google reviews"
    say "them, usually minutes to 2 days; you get an email), then run gpu-check again."
    return 1
  fi
}

request_quota() {
  local region failed=0
  if [[ -z "${QUOTA_EMAIL:-}" ]]; then
    echo "Google requires a contact email for quota increases. Run:  QUOTA_EMAIL=you@example.com bash gcp_vigor.sh request-quota" >&2
    return 2
  fi
  local why="Research training of 3D Gaussian splatting models (university thesis); one $GPU GPU VM for about 5-10 days."
  file() {  # file <quota id> <value> [dimensions]
    say "request: $1 ${3:+($3) }-> $2"
    if ! gc beta quotas preferences create --service=compute.googleapis.com --quota-id="$1" --preferred-value="$2" \
        ${3:+--dimensions="$3"} --justification="$why" --email="$QUOTA_EMAIL"; then
      say "  NOT filed (see the message above; if it says the preference already exists, it was filed before)"; failed=$((failed + 1))
    fi
  }
  file GPUS-ALL-REGIONS-per-project 1
  if [[ "$GPU" == g4 ]]; then
    file CPUS-ALL-REGIONS-per-project 52
    for region in us-central1 us-east4 us-west1; do file GPUS-PER-GPU-FAMILY-per-project-region 1 "region=$region,gpu_family=$FAMILY"; done
  fi
  if (( failed )); then say "$failed request(s) not filed"; return 1; fi
  say "all filed; Google emails $QUOTA_EMAIL its decision. Track them: console IAM & Admin -> Quotas & System Limits, or"
  say "  gcloud beta quotas preferences list --project $PROJECT    (then: bash gcp_vigor.sh gpu-check)"
}

startup_script() {  # runs as root at every boot: power off once the job has ended in this boot (saves credits)
  cat <<EOF
#!/bin/bash
[ "$AUTO_POWEROFF" = 1 ] || exit 0
boot=\$(date +%s)
exit_file="$LAB_OUT/jobs/run.exit"
nohup bash -c "while true; do if [ -f \$exit_file ] && [ \\\$(stat -c %Y \$exit_file) -gt \$boot ]; then logger 'vigor-gs: job ended, powering off in 2 minutes'; sleep 120; poweroff; fi; sleep 60; done" >/dev/null 2>&1 &
EOF
}

create() {
  if [[ -f "$ZONE_FILE" ]] && [[ "$(vm_status)" != MISSING ]]; then say "$NAME already exists in $(zone) ($(vm_status))"; return 0; fi
  mkdir -p "$STATE_DIR"
  local script="$STATE_DIR/gcp_vigor_startup.sh" spot=() zone output
  startup_script > "$script"
  [[ "$SPOT" == 1 ]] && spot=(--provisioning-model=SPOT --instance-termination-action=STOP)
  for zone in $ZONES; do
    say "trying $zone: $MACHINE ${spot:+(Spot)}"
    if output="$(gc compute instances create "$NAME" --zone "$zone" --machine-type "$MACHINE" \
        --maintenance-policy=TERMINATE "${spot[@]}" --image-family "$IMAGE_FAMILY" --image-project "$IMAGE_PROJECT" \
        --boot-disk-size "${DISK_GB}GB" --boot-disk-type "$DISK_TYPE" --scopes=default \
        --metadata=install-nvidia-driver=True --metadata-from-file=startup-script="$script" 2>&1)"; then
      echo "$zone" > "$ZONE_FILE"
      say "created $NAME in $zone. Billing runs while it is RUNNING (stop it with vm-stop). Next: bash gcp_vigor.sh setup"
      return 0
    fi
    if echo "$output" | grep -q "RESOURCE_POOL_EXHAUSTED\|resources available"; then say "  no free $MACHINE in $zone right now"
    elif echo "$output" | grep -qi "quota"; then
      say "  quota refused: $(echo "$output" | grep -o "Quota '[A-Z_0-9]*' exceeded[^.]*\.[^.]*" | head -1)"
    else echo "$output" | tail -n 6 | sed 's/^/    /'; fi
  done
  say "no zone accepted $MACHINE now (no capacity or no quota). Try later, or GCP_ZONES=\"...\" / GPU=l4 / SPOT=0."
  return 1
}

wait_ssh() {
  say "waiting for SSH and the NVIDIA driver on $NAME (the first boot installs the driver: a few minutes)"
  until remote "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader" 2>/dev/null; do
    case "$(vm_status)" in TERMINATED|STOPPED|STOPPING|SUSPENDED|MISSING) return 1 ;; esac  # preempted meanwhile
    sleep 20
  done
}

ensure_running() {  # the VM running and reachable: a stopped one (Spot preemption) is started, retried while the zone is full
  while true; do
    case "$(vm_status)" in
      RUNNING) wait_ssh && return 0 ;;
      TERMINATED|STOPPED|SUSPENDED)
        say "the VM is stopped (Spot preemption?): starting it again"
        gc compute instances start "$NAME" --zone "$(zone)" \
          || { say "no capacity in $(zone) right now; trying again in ${WATCH_SECONDS}s"; sleep "$WATCH_SECONDS"; } ;;
      MISSING) say "the VM $NAME does not exist (bash gcp_vigor.sh create)"; return 1 ;;
      *) sleep 20 ;;  # PROVISIONING, STAGING, STOPPING
    esac
  done
}

lab_env() {  # ablations_lab_gpu.sh talks to the VM like to the lab: its address changes after every stop / start
  local ip
  ip="$(vm_ip)"; [[ -n "$ip" ]] || { echo "the VM has no external address (is it running?)" >&2; return 1; }
  export LAB_SSH="$REMOTE_USER@$ip"
  ssh-keygen -R "$ip" >/dev/null 2>&1 || true
  ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -i "$LAB_KEY" "$LAB_SSH" true
}

setup() {
  [[ "$(vm_status)" == RUNNING ]] || { gc compute instances start "$NAME" --zone "$(zone)"; }
  wait_ssh
  remote "mkdir -p $WORK ~/.config/rclone"
  say "rclone config (your Drive access) -> VM"
  gc compute scp "$HOME/.config/rclone/rclone.conf" "$NAME:~/.config/rclone/rclone.conf" --zone "$(zone)"
  say "code -> VM ($WORK/vigor_gs.tar.gz)"
  tar -czf - -C "$WORKSPACE" \
    --exclude='vigor_gs_quan_dang/output' --exclude='vigor_gs_quan_dang/output_local_*' --exclude='vigor_gs_quan_dang/report' \
    --exclude='vigor_gs_quan_dang/assets' --exclude='vigor_gs_quan_dang/paper' --exclude='vigor_gs_quan_dang/backup' \
    --exclude='*/.git' --exclude='*/.conda' --exclude='*/.cache' --exclude='*/__pycache__' --exclude='*.pyc' --exclude='*.so' \
    --exclude='*.egg-info' --exclude='*/build' --exclude='*/build.before-*' --exclude='*.pth' --exclude='*.ply' --exclude='*.mp4' \
    vigor_gs_quan_dang | remote "cat > $WORK/vigor_gs.tar.gz.part && mv $WORK/vigor_gs.tar.gz.part $WORK/vigor_gs.tar.gz"
  if remote "test -f $WORK/vigor_gs_datasets.tar.gz" 2>/dev/null; then
    say "scenes already on the VM"
  else
    say "the 3 scenes -> VM (about 4 GB from this computer; your upload speed decides)"
    tar -czf - -C "$LOCAL_DATA" "${SCENE_DIRS[@]}" \
      | remote "cat > $WORK/vigor_gs_datasets.tar.gz.part && mv $WORK/vigor_gs_datasets.tar.gz.part $WORK/vigor_gs_datasets.tar.gz"
  fi
  say "environment on the VM (setup_lab_gpu.sh: rclone, unpack, conda env + CUDA 12.9 toolkit + torch + extensions; ~20-40 min)"
  remote "set -e; mkdir -p /tmp/vigor_setup; tar -xzf $WORK/vigor_gs.tar.gz -C /tmp/vigor_setup vigor_gs_quan_dang/setup_lab_gpu.sh
          VIGOR_WORK=$WORK bash /tmp/vigor_setup/vigor_gs_quan_dang/setup_lab_gpu.sh all"
  lab_env
  say "code for the runs -> $LAB_CODE"
  bash "$SCRIPT_DIR/ablations_lab_gpu.sh" push
  say "setup done. Next: bash gcp_vigor.sh check, then bash gcp_vigor.sh run"
}

job_exit_code() { remote "cat $LAB_OUT/jobs/run.exit 2>/dev/null" 2>/dev/null || true; }

follow_loop() {  # follow_loop <start: 1 = start/resume the job first>
  local start="$1" status code
  while true; do
    status="$(vm_status)"
    case "$status" in
      RUNNING)
        if ! lab_env 2>/dev/null; then sleep 20; continue; fi
        if [[ "$start" == 1 ]]; then bash "$SCRIPT_DIR/ablations_lab_gpu.sh" start; start=0
        elif [[ -z "$(job_exit_code)" ]]; then bash "$SCRIPT_DIR/ablations_lab_gpu.sh" start  # resumes after a preemption (no-op if going)
        fi
        set +e; bash "$SCRIPT_DIR/ablations_lab_gpu.sh" follow-once; code=$?; set -e
        case "$code" in
          255) say "connection lost (Spot preemption or network); checking the VM again in ${WATCH_SECONDS}s"; sleep "$WATCH_SECONDS" ;;
          99) say "no job on the VM: start it with  bash gcp_vigor.sh run"; return 1 ;;
          *) say "the job ended with exit code $code; results and the log are on Drive ($DRIVE_ROOT)."
             [[ "$AUTO_POWEROFF" == 1 ]] && say "the VM powers itself off in about 2 minutes (bash gcp_vigor.sh vm-start to look at it again)"
             return "$code" ;;
        esac ;;
      TERMINATED|STOPPED)
        say "the VM is $status (Spot preemption, or powered off). Starting it again to resume the runs"
        if ! gc compute instances start "$NAME" --zone "$(zone)"; then
          say "no capacity in $(zone) right now; trying again in ${WATCH_SECONDS}s (Ctrl+C to stop; the runs resume whenever it starts)"
          sleep "$WATCH_SECONDS"; continue
        fi
        wait_ssh || true ;;
      MISSING) say "the VM $NAME does not exist (bash gcp_vigor.sh create)"; return 1 ;;
      *) sleep 20 ;;  # PROVISIONING, STAGING, STOPPING, SUSPENDING
    esac
  done
}

setup_done() {  # the environment is built and the run code is on the VM
  remote "test -x $LAB_ENV_REPO/.conda/bin/python && test -f $LAB_CODE/ablations.py && ls $LAB_CODE/submodules/diff-surfel-anych/diff_surfel_anych/_C*.so" >/dev/null 2>&1
}

up() {
  say "VIGOR-GS on Google Cloud: $NAME ($MACHINE, $([[ "$SPOT" == 1 ]] && echo Spot || echo standard)), runs: $ABLATION_ARGS"
  say "results -> $DRIVE_ROOT"
  if [[ ! -f "$ZONE_FILE" ]] || [[ "$(vm_status)" == MISSING ]]; then gpu_check; create; fi
  # Setup survives a Spot preemption: the VM is started again and setup repeated (the scenes and the environment are
  # kept on the disk, so finished parts are skipped). A failure while the VM keeps running is a real error: stop there.
  while true; do
    ensure_running || exit 1
    if setup_done; then say "the VM is set up"; break; fi
    if bash "$SCRIPT_DIR/gcp_vigor.sh" setup; then break; fi
    if [[ "$(vm_status)" == RUNNING ]] && remote true 2>/dev/null; then
      say "setup failed while the VM is running (not a preemption): see the error above"; exit 1
    fi
    say "setup interrupted: the VM is $(vm_status) (Spot preemption). Starting it again; finished setup steps are skipped"
  done
  follow_loop "${RESUME:-0}"  # starts the job if it has not ended yet (first time, after a preemption), or always with
                              # RESUME=1 (after a deliberate stop); then the live log
}

UP_LOG="$STATE_DIR/gcp_vigor_$NAME.up.log"; UP_PID="$STATE_DIR/gcp_vigor_$NAME.up.pid"
detached_running() { [[ -f "$UP_PID" ]] && kill -0 "$(cat "$UP_PID")" 2>/dev/null; }

attach() {
  if detached_running; then
    say "attached to the detached session (Ctrl+C detaches; it keeps going)"; tail -n 200 -F "$UP_LOG"; return
  fi
  # No watcher here (e.g. this computer was turned off): start a new one if the VM still exists. It joins the runs where
  # they are (they never stopped on the VM) and restarts the VM if a Spot preemption stopped it meanwhile. It never
  # creates a VM: without one, only the old log is shown.
  if [[ -f "$ZONE_FILE" ]] && [[ "$(vm_status)" != MISSING ]]; then
    if [[ -f "$UP_LOG" ]] && tail -n 30 "$UP_LOG" | grep -q "the job ended with exit code"; then
      say "the runs have already ended; the last lines of the log:"; tail -n 60 "$UP_LOG"; return
    fi
    say "no watcher on this computer (turned off since?): starting a new one; the runs on the VM were not interrupted by that"
    detach
  else
    [[ -f "$UP_LOG" ]] || { echo "No session and no VM: start with  bash gcp_vigor.sh detach" >&2; return 1; }
    say "no VM exists any more; the last log:"; tail -n 200 "$UP_LOG"
  fi
}

detach() {
  mkdir -p "$STATE_DIR"
  if detached_running; then say "a detached session is already going (pid $(cat "$UP_PID"))"; attach; return; fi
  # No terminal in the background: an SSH key without passphrase must exist, and gcloud must not prompt.
  [[ -f "$LAB_KEY" ]] || ssh-keygen -t rsa -b 3072 -N "" -q -f "$LAB_KEY" -C "$REMOTE_USER"
  printf '\n===== detached session started %s =====\n' "$(date)" >> "$UP_LOG"
  CLOUDSDK_CORE_DISABLE_PROMPTS=1 setsid nohup bash "$SCRIPT_DIR/gcp_vigor.sh" up >> "$UP_LOG" 2>&1 < /dev/null &
  echo $! > "$UP_PID"
  say "detached session started (pid $!, log $UP_LOG). Close this terminal whenever you like."
  attach
}

step="${1:-}"
case "$step" in
  up) up ;;
  detach) detach ;;
  resume) export RESUME=1; detach ;;  # after `stop`: start the VM and the job again in the background (finished runs are skipped)
  attach) attach ;;
  detach-stop) if detached_running; then kill -TERM -- "-$(cat "$UP_PID")" 2>/dev/null || kill -TERM "$(cat "$UP_PID")"; say "detached session ended (the runs on the VM keep going)"; else say "no detached session"; fi ;;
  gpu-check) gpu_check ;;
  request-quota) request_quota ;;
  create) create ;;
  setup) setup ;;
  check) lab_env && bash "$SCRIPT_DIR/ablations_lab_gpu.sh" check ;;
  run) follow_loop 1 ;;
  follow) follow_loop 0 ;;
  status) lab_env && bash "$SCRIPT_DIR/ablations_lab_gpu.sh" status ;;
  stop) lab_env && bash "$SCRIPT_DIR/ablations_lab_gpu.sh" stop ;;
  push) lab_env && bash "$SCRIPT_DIR/ablations_lab_gpu.sh" push ;;
  ssh) gc compute ssh "$NAME" --zone "$(zone)" ;;
  vm-stop) gc compute instances stop "$NAME" --zone "$(zone)" ;;
  vm-start) gc compute instances start "$NAME" --zone "$(zone)" ;;
  delete) gc compute instances delete "$NAME" --zone "$(zone)" && rm -f "$ZONE_FILE" ;;
  *) sed -n '2,41p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
