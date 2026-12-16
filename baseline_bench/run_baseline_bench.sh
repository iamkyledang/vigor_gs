#!/usr/bin/env bash
# Baseline benchmark on the lab GPU: every method scored at its own training resolution, and the FPS of every method
# and scene measured again on this one GPU; then baselines_summary.xlsx and summary.xlsx are rebuilt and uploaded to
# gdrive:DACN_HK261/results/vigor_gs/output/ (the versions there are first copied to previous_summaries/<time>/).
#
#   bash run_baseline_bench.sh setup     # venvs for Deformable 3DGS, SpectroMotion, viet/RT-Splatting code (CUDA builds)
#   bash run_baseline_bench.sh fetch     # baseline runs + renders to re-score + the current spreadsheets, from Drive
#   bash run_baseline_bench.sh metrics   # re-score 13 runs at their training resolution (list below)
#   bash run_baseline_bench.sh fps       # FPS of all 18 runs (6 methods x 3 scenes), one after another, idle GPU only
#   bash run_baseline_bench.sh publish   # renders, gt, metrics.json, fps.json -> Drive results/baselines_summary/<Method>/<Scene>/
#   bash run_baseline_bench.sh report    # rebuild + upload the two spreadsheets
#   bash run_baseline_bench.sh all       # the five steps above, in order
#   bash run_baseline_bench.sh status    # what is done
#
# Runs in the foreground, one step after another; every step's full output is shown in the terminal and also
# saved under $WORK/logs/ (setup_*, metrics_*, fps_*).
# Every step is resumable: finished items (a venv, a run, a metrics or FPS record) are skipped; FORCE=1 redoes them.
# FPS waits for an idle GPU before every run (another program would slow the frames down); BENCH_NO_WAIT=1 skips that.
#
# Which runs are re-scored (training/render size != the size the table used before):
#   VSGD -r 1 (1927x1080):  GLINT, Deformable 3DGS, SpectroMotion, vigor_gs_quan_dang
#   Wayve -r 1 (3271x1224): Deformable 3DGS, SpectroMotion
#   3D-FRONT-T -r 2 (480x270): GLINT
#   Wayve 1635x612: GLINT (trained at ratio 0.5 of 3271x1224 = 1635x612; -r 2 would round to 1636x612): --size 1635x612
# and, at the size they already were scored at, the runs whose only stored scores used the reference of commit 30ad2c4
# (PIL resize) instead of the protocol's (VIGOR-GS loader: cv2 INTER_AREA, mask area > 0.5), which differ whenever the
# reference is downsampled: RT-Splatting and vigor_gs_viet_huynh on VSGD and Wayve (-r 2), vigor_gs_quan_dang on Wayve.
# The 3D-FRONT-T scores of RT-Splatting, Deformable 3DGS, SpectroMotion, viet and quan_dang (native 960x540, both
# references identical) stay as they are.

set -o pipefail
BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LG="${LG:-/user-data/Lighting_GS}"
REPO="${REPO:-$LG/vigor_gs_quan_dang}"
CODE="${CODE:-$LG/baselines_code}"            # Deformable-3D-Gaussians, SpectroMotion, vigor_gs_viet_huynh (uploaded)
GLINT_DIR="${GLINT_DIR:-$LG/GLINT}"
WORK="${WORK:-/user-data/baseline_bench}"
DATASETS="$LG/datasets"                        # the layout Deformable 3DGS / SpectroMotion trained on
VDATA="$LG/vigor_gs_data"                      # the layout VIGOR-GS / RT-Splatting / the evaluator read
DRIVE="${DRIVE:-gdrive:DACN_HK261}"
DRIVE_OUT="$DRIVE/results/vigor_gs/output"
BASE_PY="$REPO/.conda/bin/python"              # Python 3.11, torch 2.9.1+cu128 (sm_120), nvcc 12.9
FORCE="${FORCE:-0}"
mkdir -p "$WORK"/{envs,runs,renders,metrics,fps,logs,report,tmp,torch_extensions}
export TMPDIR="$WORK/tmp" PIP_CACHE_DIR="$WORK/tmp/pip"

# scene id | VSGD-style name | datasets/ path | vigor_gs_data path
SCENES=(
  "vsgd|VSGD 0758|VSGD/0758"
  "wayve|WayveScene101 scene_001|WayveScene101/scene_001"
  "3dfront|3D-FRONT-T scene_1|3D-FRONT-T/scene_1"
)
# Drive folders of the runs (FPS needs their weights)
declare -A RUN_DRIVE=(
  [deformable/vsgd]="results/Deformable-3D-Gaussians/output/vsgd/0758"
  [deformable/wayve]="results/Deformable-3D-Gaussians/output/wayvescene101/scene_001"
  [deformable/3dfront]="results/Deformable-3D-Gaussians/output/3d-front-t/scene_1"
  [spectromotion/vsgd]="results/SpectroMotion/output/vsgd/0758"
  [spectromotion/wayve]="results/SpectroMotion/output/wayvescene101/scene_001"
  [spectromotion/3dfront]="results/SpectroMotion/output/3d-front-t/scene_1"
  [rt/vsgd]="results/RT-Splatting/vsgd"
  [rt/wayve]="results/RT-Splatting/wayve"
  [rt/3dfront]="results/RT-Splatting/3DFRONT"
  [viet/vsgd]="framework_run/vigor_gs_runs/VSGD_0758/full"
  [viet/wayve]="framework_run/vigor_gs_runs/WayveScene101_scene_001_dai/full"
  [viet/3dfront]="framework_run/vigor_gs_runs/3D-FRONT-T_scene_1_dai/full"
)
# GLINT runs on this machine: run folder | ratio it trained at
declare -A GLINT_RUN=(
  [vsgd]="/user-data/glint_results/results/glint/vsgd/0758|1.0"
  [wayve]="/user-data/glint_results_r2/results/glint/wayvescene101/scene_001|0.5"
  [3dfront]="/user-data/glint_results/results/glint/3d-front-t/scene_1|0.5"
)
declare -A GLINT_PREPARED_FALLBACK=(
  [vsgd]="$GLINT_DIR/results/glint/vsgd/0758/_prepared"
  [wayve]="$GLINT_DIR/results/glint/wayvescene101/scene_001/_prepared"
  [3dfront]="$GLINT_DIR/results/glint/3d-front-t/scene_1/_prepared"
)
declare -A QUAN_MODEL=(
  [vsgd]="output/vsgd_0758_r1_v2" [wayve]="output/wayvescene101_scene_001_r2_v2" [3dfront]="output/3dfrontt_scene_1_r1_v2"
)
# Re-scored runs: method/scene | -r | renders | gt | WxH to score at instead of the -r size (optional)
# (drive: = a Drive path, fetched to $WORK/renders)
RESCORE=(
  "glint/wayve|2|/user-data/glint_results_r2/results/glint/wayvescene101/scene_001/eval/fc3e33e387871463/pred|/user-data/glint_results_r2/results/glint/wayvescene101/scene_001/eval/fc3e33e387871463/gt|1635x612"
  "glint/vsgd|1|/user-data/glint_results/results/glint/vsgd/0758/eval/8cd8a52c2acdb9f3/pred|/user-data/glint_results/results/glint/vsgd/0758/eval/8cd8a52c2acdb9f3/gt"
  "glint/3dfront|2|/user-data/glint_results/results/glint/3d-front-t/scene_1/eval/8710347bb4274570/pred|/user-data/glint_results/results/glint/3d-front-t/scene_1/eval/8710347bb4274570/gt"
  "deformable/vsgd|1|drive:results/Deformable-3D-Gaussians/output/vsgd/0758/test/ours_40000/renders|drive:results/Deformable-3D-Gaussians/output/vsgd/0758/test/ours_40000/gt"
  "deformable/wayve|1|drive:results/Deformable-3D-Gaussians/output/wayvescene101/scene_001/test/ours_40000/renders|drive:results/Deformable-3D-Gaussians/output/wayvescene101/scene_001/test/ours_40000/gt"
  "spectromotion/vsgd|1|drive:results/SpectroMotion/output/vsgd/0758/test/ours_40000/renders|drive:results/SpectroMotion/output/vsgd/0758/test/ours_40000/gt"
  "spectromotion/wayve|1|drive:results/SpectroMotion/output/wayvescene101/scene_001/test/ours_40000/renders|drive:results/SpectroMotion/output/wayvescene101/scene_001/test/ours_40000/gt"
  "quan_dang/vsgd|1|$REPO/output/vsgd_0758_r1_v2/test/ours_30000/renders|$REPO/output/vsgd_0758_r1_v2/test/ours_30000/gt"
  "rt/vsgd|2|drive:results/RT-Splatting/vsgd/test/ours_61000/renders|drive:results/RT-Splatting/vsgd/test/ours_61000/gt"
  "rt/wayve|2|drive:results/RT-Splatting/wayve/test/ours_61000/renders|drive:results/RT-Splatting/wayve/test/ours_61000/gt"
  "viet/vsgd|2|drive:framework_run/vigor_gs_runs/VSGD_0758/full/test/ours_30000/renders|drive:framework_run/vigor_gs_runs/VSGD_0758/full/test/ours_30000/gt"
  "viet/wayve|2|drive:framework_run/vigor_gs_runs/WayveScene101_scene_001_dai/full/test/ours_30000/renders|drive:framework_run/vigor_gs_runs/WayveScene101_scene_001_dai/full/test/ours_30000/gt"
  "quan_dang/wayve|2|$REPO/output/wayvescene101_scene_001_r2_v2/test/ours_30000/renders|$REPO/output/wayvescene101_scene_001_r2_v2/test/ours_30000/gt"
)
# Drive layout of results/baselines_summary/
SUMMARY="$DRIVE/results/baselines_summary"
declare -A METHOD_DIR=([glint]="GLINT" [rt]="RT-Splatting" [deformable]="Deformable 3DGS" [spectromotion]="SpectroMotion"
                       [viet]="vigor_gs_viet_huynh" [quan_dang]="vigor_gs_quan_dang")
declare -A SCENE_DIR=([vsgd]="VSGD_0758" [wayve]="WayveScene101_scene_001" [3dfront]="3D-FRONT-T_scene_1")

log() { echo "[$(date '+%H:%M:%S')] $*"; }
scene_field() { local id="$1" n="$2" e; for e in "${SCENES[@]}"; do IFS='|' read -r a b c <<< "$e"; [[ "$a" == "$id" ]] && { [[ $n == 2 ]] && echo "$b" || echo "$c"; }; done; }
local_path() { [[ "$1" == drive:* ]] && echo "$WORK/renders/${1#drive:}" || echo "$1"; }

vigor_toolchain() {  # CUDA toolkit + compilers of the VIGOR-GS env (sm_120 builds)
    # shellcheck disable=SC1091
    source "$REPO/setup_lab_gpu.sh" --activate-only >/dev/null || { echo "cannot activate $REPO/.conda" >&2; return 1; }
    export LIBRARY_PATH="$CUDA_HOME/lib/stubs:$CUDA_HOME/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export TMPDIR="$WORK/tmp" PIP_CACHE_DIR="$WORK/tmp/pip"
}

# ---------------------------------------------------------------- setup
build_env() {  # name | code folder | extension folders (relative to the code folder)
    local name="$1" code="$2"; shift 2
    local env="$WORK/envs/$name" marker="$WORK/envs/$name.ok" ext
    if [[ -f "$marker" && "$FORCE" != 1 ]]; then log "env $name: ready"; return 0; fi
    log "env $name: building (log $WORK/logs/setup_$name.log)"
    (
        vigor_toolchain || exit 1
        [[ -d "$env" ]] || "$BASE_PY" -m venv --system-site-packages "$env" || exit 1
        "$env/bin/python" -m pip install -q --upgrade pip setuptools wheel || exit 1
        "$env/bin/python" -m pip install -q imageio || exit 1
        for ext in "$@"; do
            dir="$code/$ext"
            [[ -f "$dir/setup.py" ]] || { echo "missing $dir/setup.py"; exit 1; }
            # third_party/glm is empty in a few copies: the same glm as the sibling rasterizer
            if [[ -d "$dir/third_party" && -z "$(ls -A "$dir/third_party/glm" 2>/dev/null)" ]]; then
                glm="$(ls -d "$code"/submodules/*/third_party/glm 2>/dev/null | while read -r g; do [[ -n "$(ls -A "$g")" ]] && echo "$g" && break; done)"
                [[ -n "$glm" ]] && { rm -rf "$dir/third_party/glm"; cp -r "$glm" "$dir/third_party/glm"; echo "copied glm from $glm"; }
            fi
            # GCC 13+: <cstdint> is no longer pulled in transitively
            [[ -f "$dir/cuda_rasterizer/rasterizer_impl.h" ]] && ! grep -q cstdint "$dir/cuda_rasterizer/rasterizer_impl.h" \
                && sed -i '1i #include <cstdint>' "$dir/cuda_rasterizer/rasterizer_impl.h"
            # CUDA 12.9 headers no longer pull in <cfloat>: simple_knn.cu uses FLT_MAX
            [[ -f "$dir/simple_knn.cu" ]] && ! grep -q cfloat "$dir/simple_knn.cu" && sed -i '1i #include <cfloat>' "$dir/simple_knn.cu"
            rm -rf "$dir/build" "$dir"/*.egg-info
            echo "== pip install $dir"
            "$env/bin/python" -m pip install --no-build-isolation "$dir" || { echo "pip install $dir failed"; exit 1; }
        done
    ) 2>&1 | tee "$WORK/logs/setup_$name.log" || { log "env $name: FAILED (see $WORK/logs/setup_$name.log)"; return 1; }
    touch "$marker"; log "env $name: built"
}

import_check() {  # env | code folder | python statement
    local env="$1" code="$2" stmt="$3"
    ( vigor_toolchain && cd "$code" && PYTHONPATH="$code:$BENCH" "$env/bin/python" -c "$stmt" ) 2>&1 | tee "$WORK/logs/check_$(basename "$env").log" \
        && log "imports $(basename "$env"): ok" || { log "imports $(basename "$env"): FAILED"; return 1; }
}

cmd_setup() {
    local failed=0
    [[ -x "$BASE_PY" ]] || { echo "missing $BASE_PY" >&2; return 1; }
    for d in Deformable-3D-Gaussians SpectroMotion vigor_gs_viet_huynh; do
        [[ -d "$CODE/$d" ]] || { echo "missing $CODE/$d: upload the baseline code first" >&2; return 1; }
    done
    build_env deformable "$CODE/Deformable-3D-Gaussians" submodules/depth-diff-gaussian-rasterization submodules/simple-knn || failed=1
    build_env spectromotion "$CODE/SpectroMotion" submodules/depth-diff-gaussian-rasterization submodules/simple-knn nvdiffrast || failed=1
    build_env viet "$CODE/vigor_gs_viet_huynh" submodules/diff-gaussian-rasterization submodules/diff-surfel-anych submodules/simple-knn "../SpectroMotion/nvdiffrast" || failed=1
    import_check "$WORK/envs/deformable" "$CODE/Deformable-3D-Gaussians" "import fps_deformable, arguments, gaussian_renderer, scene; print('ok')" || failed=1
    import_check "$WORK/envs/spectromotion" "$CODE/SpectroMotion" "import fps_spectromotion, arguments, gaussian_renderer, scene, nvdiffrast.torch; print('ok')" || failed=1
    import_check "$WORK/envs/viet" "$CODE/vigor_gs_viet_huynh" "import fps_viet, arguments, gaussian_renderer, gaussian_renderer.vigor, scene, utils.vigor_utils, nvdiffrast.torch; print('ok')" || failed=1
    ( source "$GLINT_DIR/setup_lab_gpu.sh" --activate-only >/dev/null && cd "$GLINT_DIR" \
      && PYTHONPATH="$GLINT_DIR:$BENCH${PYTHONPATH:+:$PYTHONPATH}" python -c "import fps_glint, glint.transport, glint.optix_backend; print('ok')" ) \
      2>&1 | tee "$WORK/logs/check_glint.log" && log "imports glint: ok" || { log "imports glint: FAILED"; failed=1; }
    ( vigor_toolchain && "$BASE_PY" -c "import scipy, torchvision, matplotlib, PIL; print('ok')" ) 2>&1 | tee "$WORK/logs/check_evaluator.log" \
      && log "evaluator deps: ok" || { log "evaluator deps: FAILED"; failed=1; }
    return $failed
}

# ---------------------------------------------------------------- fetch
cmd_fetch() {
    local key failed=0 entry id r renders gt
    for key in "${!RUN_DRIVE[@]}"; do
        local dst="$WORK/runs/$key"
        if [[ -f "$dst/.fetched" && "$FORCE" != 1 ]]; then continue; fi
        log "fetch run $key"
        # only what a render needs (weights, configs); training checkpoints / renders / logs stay on Drive
        rclone copy "$DRIVE/${RUN_DRIVE[$key]}" "$dst" --transfers 8 --exclude "/test/**" --exclude "/train/**" \
            --exclude "/checkpoints/**" --exclude "/train_visualizations/**" --exclude "/eval/**" --exclude "/traj/**" \
            --exclude "events.out.*" --exclude "*.mp4" --exclude "*.partial" && touch "$dst/.fetched" \
            || { log "fetch $key FAILED"; failed=1; }
    done
    for entry in "${RESCORE[@]}"; do
        IFS='|' read -r id r renders gt _ <<< "$entry"
        for p in "$renders" "$gt"; do
            [[ "$p" == drive:* ]] || continue
            local dst; dst="$(local_path "$p")"
            if [[ -f "$dst/.fetched" && "$FORCE" != 1 ]]; then continue; fi
            log "fetch renders ${p#drive:}"
            rclone copy "$DRIVE/${p#drive:}" "$dst" --transfers 8 && touch "$dst/.fetched" || { log "fetch ${p#drive:} FAILED"; failed=1; }
        done
    done
    mkdir -p "$WORK/report/current"
    rclone copy "$DRIVE_OUT" "$WORK/report/current" --include "/baselines_summary.xlsx" --include "/summary.xlsx" || failed=1
    log "current spreadsheets: $(ls "$WORK/report/current" | tr '\n' ' ')"
    return $failed
}

# ---------------------------------------------------------------- metrics
cmd_metrics() {
    local entry id r renders gt size failed=0
    for entry in "${RESCORE[@]}"; do
        IFS='|' read -r id r renders gt size <<< "$entry"
        local method="${id%/*}" scene="${id#*/}" out="$WORK/metrics/${id//\//__}.json"
        if [[ -f "$out" && "$FORCE" != 1 ]]; then log "metrics $id: done"; continue; fi
        log "metrics $id at ${size:-"-r $r"}"
        ( vigor_toolchain && cd "$BENCH/evaluator" && "$BASE_PY" eval_masked_baselines.py --scene_dir "$VDATA/$(scene_field "$scene" 3)" \
              -r "$r" ${size:+--size "$size"} --renders "$(local_path "$renders")" --gt "$(local_path "$gt")" --out "$out" --label "$id" ) \
            2>&1 | tee "$WORK/logs/metrics_${id//\//__}.log" \
            && log "metrics $id: $(python3 -c "import json;m=json.load(open('$out'))['mean'];print('PSNR %.3f PSNR-M %.3f SSIM %.4f LPIPS %.4f'%(m['PSNR'],m['PSNR in-mask'],m['SSIM'],m['LPIPS']))")" \
            || { log "metrics $id FAILED (see $WORK/logs/metrics_${id//\//__}.log)"; rm -f "$out"; failed=1; }
    done
    return $failed
}

# ---------------------------------------------------------------- fps
fps_one() {  # method scene
    local method="$1" scene="$2" out="$WORK/fps/${1}__${2}.json" logf="$WORK/logs/fps_${1}__${2}.log"
    local label="$method / $scene"
    if [[ -f "$out" && "$FORCE" != 1 ]]; then log "fps $label: done ($(python3 -c "import json;print('%.3f'%json.load(open('$out'))['fps'])"))"; return 0; fi
    log "fps $label"
    case "$method" in
        deformable|spectromotion)
            local code="$CODE/$([[ $method == deformable ]] && echo Deformable-3D-Gaussians || echo SpectroMotion)"
            ( vigor_toolchain && export TORCH_EXTENSIONS_DIR="$WORK/torch_extensions/$method" && cd "$code" \
              && PYTHONPATH="$code:$BENCH" "$WORK/envs/$method/bin/python" "$BENCH/fps_$method.py" --model "$WORK/runs/$method/$scene" \
                   --source "$DATASETS/$(scene_field "$scene" 3)" --out "$out" --label "$label" ) ;;
        rt|viet)
            local code="$CODE/vigor_gs_viet_huynh"
            ( vigor_toolchain && export TORCH_EXTENSIONS_DIR="$WORK/torch_extensions/viet" && cd "$code" \
              && PYTHONPATH="$code:$BENCH" "$WORK/envs/viet/bin/python" "$BENCH/fps_viet.py" --kind "$([[ $method == rt ]] && echo rt || echo vigor)" \
                   --model "$WORK/runs/$method/$scene" --source "$VDATA/$(scene_field "$scene" 3)" --out "$out" --label "$label" ) ;;
        glint)
            local run ratio prepared
            IFS='|' read -r run ratio <<< "${GLINT_RUN[$scene]}"
            prepared="$run/_prepared"; [[ -f "$prepared/config.yaml" ]] || prepared="${GLINT_PREPARED_FALLBACK[$scene]}"
            ( source "$GLINT_DIR/setup_lab_gpu.sh" --activate-only >/dev/null && cd "$GLINT_DIR" \
              && PYTHONPATH="$GLINT_DIR:$BENCH${PYTHONPATH:+:$PYTHONPATH}" python "$BENCH/fps_glint.py" --prepared "$prepared" \
                   --checkpoint "$run/checkpoints/latest.pt" --ratio "$ratio" --out "$out" --label "$label" ) ;;
        quan_dang)
            local model="$REPO/${QUAN_MODEL[$scene]}"
            ( vigor_toolchain && cd "$REPO" && BENCH_LABEL="$label" "$BASE_PY" "$BENCH/fps_common.py" wait \
              && "$BASE_PY" measure_fps_main.py "$model" --force \
              && "$BASE_PY" - "$model" "$out" <<'PY'
import json, sys
from pathlib import Path
model, out = Path(sys.argv[1]), Path(sys.argv[2])
record = json.loads(sorted(model.glob('fps_*.json'), key=lambda p: p.stat().st_mtime)[-1].read_text())
record.update(label=f'quan_dang / {out.stem.split("__")[1]}', method='vigor_gs_quan_dang')
out.write_text(json.dumps(record, indent=2))
PY
            ) ;;
    esac 2>&1 | tee "$logf"
    if [[ -f "$out" ]]; then log "fps $label: $(python3 -c "import json;r=json.load(open('$out'));print('%.3f FPS at %dx%d'%(r['fps'],*r['size']))")"
    else log "fps $label FAILED (see $logf)"; return 1; fi
}

cmd_fps() {
    local failed=0 s m
    for s in vsgd wayve 3dfront; do
        for m in glint rt deformable spectromotion viet quan_dang; do
            fps_one "$m" "$s" || failed=1
        done
    done
    return $failed
}

# ---------------------------------------------------------------- publish
cmd_publish() {  # re-scored runs: renders, gt, metrics.json; every run: fps.json
    local entry id r renders gt size failed=0 m s
    for entry in "${RESCORE[@]}"; do
        IFS='|' read -r id r renders gt size <<< "$entry"
        m="${id%/*}"; s="${id#*/}"
        local dst="$SUMMARY/${METHOD_DIR[$m]}/${SCENE_DIR[$s]}" metrics="$WORK/metrics/${id//\//__}.json"
        [[ -f "$metrics" ]] || { log "publish $id: no metrics yet (run: bash $0 metrics)"; failed=1; continue; }
        log "publish $id -> $dst"
        for pair in "renders|$renders" "gt|$gt"; do
            local name="${pair%%|*}" src="${pair#*|}"
            [[ "$src" == drive:* ]] && src="$DRIVE/${src#drive:}"
            rclone copy "$src" "$dst/$name" --transfers 8 || { log "publish $id $name FAILED"; failed=1; }
        done
        rclone copyto "$metrics" "$dst/metrics.json" || { log "publish $id metrics FAILED"; failed=1; }
    done
    for m in glint rt deformable spectromotion viet quan_dang; do
        for s in vsgd wayve 3dfront; do
            local f="$WORK/fps/${m}__${s}.json"
            [[ -f "$f" ]] || { log "publish fps $m/$s: not measured yet"; failed=1; continue; }
            rclone copyto "$f" "$SUMMARY/${METHOD_DIR[$m]}/${SCENE_DIR[$s]}/fps.json" || failed=1
        done
    done
    log "published to $SUMMARY"
    return $failed
}

# ---------------------------------------------------------------- report
cmd_report() {
    local current="$WORK/report/current/baselines_summary.xlsx" stamp out="$WORK/report/new"
    # no baselines_summary.xlsx on Drive (e.g. it was deleted there): start from the copy shipped with these scripts
    [[ -f "$current" ]] || { current="$BENCH/base/baselines_summary.xlsx"; log "no baselines_summary.xlsx on Drive: using $current"; }
    [[ -f "$current" ]] || { echo "missing $current: run fetch first" >&2; return 1; }
    rm -rf "$out"; mkdir -p "$out"
    PYTHONPATH="$BENCH/vendor" python3 "$BENCH/build_summaries.py" --current "$current" --metrics "$WORK/metrics" \
        --fps "$WORK/fps" --out "$out" || return 1
    stamp="$(date -u +%Y%m%d_%H%M%S)"
    log "previous spreadsheets -> $DRIVE_OUT/previous_summaries/$stamp/"
    for f in baselines_summary.xlsx summary.xlsx; do
        rclone copyto "$DRIVE_OUT/$f" "$DRIVE_OUT/previous_summaries/$stamp/$f" 2>/dev/null || true
    done
    rclone copy "$out" "$DRIVE_OUT" --include "/baselines_summary.xlsx" --include "/summary.xlsx" || return 1
    rclone check "$out" "$DRIVE_OUT" --one-way --include "/baselines_summary.xlsx" --include "/summary.xlsx" --download \
        && log "uploaded and verified: $DRIVE_OUT/{baselines_summary.xlsx,summary.xlsx}"
    rclone copy "$out" "$SUMMARY" --include "/baselines_summary.xlsx" --include "/summary.xlsx" && log "also copied to $SUMMARY/"
}

cmd_status() {
    echo "envs:    $(cd "$WORK/envs" && ls -1 *.ok 2>/dev/null | tr '\n' ' ')"
    echo "metrics: $(ls "$WORK/metrics" 2>/dev/null | wc -l) / ${#RESCORE[@]} re-scored runs"
    echo "fps:     $(ls "$WORK/fps" 2>/dev/null | wc -l) / 18"
    for f in "$WORK"/fps/*.json; do [[ -f "$f" ]] && python3 -c "import json;r=json.load(open('$f'));print('   %-28s %8.3f FPS  %dx%d  %s'%(r.get('label'),r['fps'],*r['size'],r['measured']))"; done
    return 0
}

case "${1:-}" in
    setup) cmd_setup ;;
    fetch) cmd_fetch ;;
    metrics) cmd_metrics ;;
    fps) cmd_fps ;;
    publish) cmd_publish ;;
    report) cmd_report ;;
    status) cmd_status ;;
    all) cmd_setup; s=$?   # a failed venv only loses that method's FPS; the others still run
         cmd_fetch || { log "fetch failed: stopping (rerun: bash $0 all)"; exit 1; }
         cmd_metrics; m=$?; cmd_fps; f=$?; cmd_publish; p=$?; cmd_report; r=$?
         ok() { [[ $1 == 0 ]] && echo ok || echo "with failures"; }
         log "done: setup $(ok $s), metrics $(ok $m), fps $(ok $f), publish $(ok $p), report $(ok $r)"
         cmd_status ;;
    *) sed -n '2,32p' "$0"; exit 1 ;;
esac
