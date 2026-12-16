# 2026-11-24 10:00–11:00 — Modal runner, presence-reset fix, masked SSIM/LPIPS and FPS

## Why

- The lab GPU expired. VSGD stopped at Phase II iteration 23 400 and 3D-FRONT-T at Phase I-a iteration 3 700. Both need to resume from the checkpoints on Drive.
- WayveScene101 stopped before Phase II. The glass patches extracted at the end of Phase I-a (15k) were rejected: coverage 0.49. Test PSNR fell from 24.2 at 10k to 10.5 at 15k, while the training loss stayed normal.
  - Cause: iteration 15 000 is a multiple of `presence_reset_interval` (3000) and lies below `densify_until_iter` (20 000).
  - At that iteration the presence reset clamped every Gaussian to 0.01 right before the test evaluation, the checkpoint and the glass extraction, so `extract_glass.py` rejected the patches and stopped the chain.
  - 3D-FRONT-T would have hit the same reset at 15k.
- The report needs SSIM and LPIPS on the glass region and the render speed next to PSNR-M.

## Files

| File | Before → after |
|---|---|
| `train_interface.py` | Reset on every multiple of the interval → no reset on the last iteration of a run (`iteration != opt.iterations`). Inside a run the schedule is unchanged. |
| `metrics.py` | `PSNR, SSIM, LPIPS, PSNR in-mask, PSNR out-of-mask` → `PSNR, SSIM, LPIPS, PSNR-M, SSIM-M, LPIPS-M, PSNR out-of-mask` per view, plus `FPS` per method in `results.json`. `COLUMNS` is new. |
| `render.py` | `render_stats.json`: the mean time includes the first frame → the first frame (CUDA warm-up) is excluded and stored separately as `first_frame_ms`. `gpu` is new. |
| `run_ablations.py` | `summary.csv` uses `metrics.COLUMNS`. The delta column `PSNR in-mask - full` is now `PSNR-M - full`. |
| `tests/test_render_metrics.py` | New keys. Checks `SSIM-M`, the absent `LPIPS-M` / `FPS` without LPIPS / render stats, and `FPS` after a real render. |
| `docs/implementation_details.md` §9, `docs/ablations.md` | Metric names and definitions. |
| `modal_app.py` (new) | Modal port of `setup_lab_gpu.sh run`. Details below. |
| Drive `vigor_gs/output/wayvescene101_scene_001_r2_v2` | Deleted (moved to the Drive trash). It held the reset 15k checkpoint, so Wayve restarts from scratch. |

## Metric definitions

- **PSNR-M:** unchanged, the former "PSNR in-mask". It is computed over the glass pixels.
- **SSIM-M and LPIPS-M:** computed on the rendered and ground-truth images multiplied by the glass mask, the convention of `SpectroMotion/eval_vsgd_masked.py`. Views without glass are left out of their means.
- **FPS:** taken from `render_stats.json` and depends on the GPU, which the file records.

## `modal_app.py`

- Uses the same scenes, model folders, `train.py` command and Drive layout as `setup_lab_gpu.sh`.
- Recreates the lab paths (`/user-data/Lighting_GS/...`), because every saved `config.json` refers to them.
- The scenes run one after another (VSGD → WayveScene101 → 3D-FRONT-T), each in its own container, on an L4 (24 GB) by default.
- Drive sync:
  - At start it pulls the scene's folder from `gdrive:DACN_HK261/results/vigor_gs/output/<model>`.
  - Every 10 minutes and on exit it commits the Volume, pushes the folder and the logs back to Drive, and verifies the copy.
- The `vigor-gs-rclone` secret holds the `[gdrive]` rclone section.

## Tests

- `tests/test_render_metrics.py`, `tests/test_fields.py -k "metrics or presence or video"`: 4 passed.
- `tests/test_interface.py`: 5 passed. The tests disable the presence reset, so they do not exercise the new condition itself.

## Resume check against Drive (local replay of `train.py`'s skip/resume decisions)

- **VSGD:** Phase I-b is done (30 000) and so is the sweep; the glass source is `phase_i_iteration_30000`, so there is no re-extraction. Phase II resumes at 23 001 of 30 000, then the joint stage (9000), render and metrics run.
- **3D-FRONT-T:** Phase I-a resumes at 3001 and runs to 15 000; glass extraction, the sweep, Phase I-b, Phase II, the joint stage, render and metrics follow.
- **WayveScene101:** starts from scratch.

## How to turn off

- Presence reset: restore `if reset and iteration % reset == 0:` in `train_interface.py`.
- Metrics: the new keys are additive. Old `results.json` files keep `PSNR in-mask`, and `run_ablations.summarize` reads missing keys as empty.
