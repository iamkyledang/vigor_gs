# Step 0: recipe alignment, metrics, local tools

- **When:** 2026-11-23, 01:08–02:00 (UTC+7). These times are the files' last modification times; this entry was written afterwards, on 2026-11-23 at 12:50.
- **Plan step:** Step 0 of `docs/improvement_plan.md`.
- **Why:**
  - Deformable 3DGS and RT-Splatting train with D-SSIM, a loss in sRGB, a larger deformation network and time noise; VIGOR-GS did not. Part of the gap to them outside the glass came from that recipe, not from the framework.
  - The metrics were also reduced to the five columns used to compare against the baselines.

## Training recipe (defaults changed; all can be set back with flags)

| Setting | Before | After | Files |
|---|---|---|---|
| D-SSIM weight (Phase I, Phase II) | 0 | 0.2 (`--lambda_dssim 0` restores) | `arguments/__init__.py` |
| Space of the image losses | linear RGB | sRGB (`--loss_space linear` restores); blending stays linear | `utils/color_utils.py` (`linear2srgb_loss`), `utils/losses.py` (`in_loss_space`), `scene/cameras.py` (`clean_srgb`), `train_interface.py`, `train_reflection.py` |
| Deformation network | 4 × 128, no skip | 8 × 256, skip connection at layer 4, 10 / 6 frequencies (`--deform_depth/--deform_width/--no_deform_skip`). Checkpoints without a skip still load | `scene/deformation.py`, `arguments/__init__.py` |
| Time noise | none | 0.1 frame interval, decaying linearly to 0 at iteration 20k (`--time_noise 0`) | `scene/deformation.py` (`time_noise_offset`), `gaussian_renderer/{interface,reflection,composition}.py`, both training scripts |
| Phase I warm-up | — | 3000 iterations | `arguments/__init__.py` |
| Gaussian caps | 500k / 250k | 1M interface / 500k reflection | `arguments/__init__.py` |
| Boolean flags that default to True | could not be turned off | each gets `--no_<name>` | `arguments/__init__.py` |

## Metrics

- `metrics.py` now reports only PSNR, SSIM, LPIPS, PSNR in-mask and PSNR out-of-mask.
  - LPIPS takes input in [0,1], the RT-Splatting convention.
  - In-mask uses `mask & valid`; out-of-mask uses `~mask & valid`.
  - The FPS and timing columns were removed.
- `run_ablations.py`: `summary.csv` uses these columns, with the deltas `PSNR − full` and `PSNR in-mask − full`. The main suite is unchanged.

## New files

- **`diagnose_glass.py`:** reports patch coverage and spill, PSNR on covered vs uncovered glass, the α distribution, and the gain from the reflection, and writes `glass_diagnosis.json`.
- **`setup_local.sh`:** builds the `.conda` environment on the laptop (Python 3.10, torch 2.0.1 + CUDA 11.8, gcc-11, caches on the passport drive). `source setup_local.sh --env` activates it.
- **`local_run.py`:** runs the full models (VSGD → Wayve → 3D-FRONT), then each scene's five ablations, all at `-r 2`.
  - Iterations: 10k / 6k / 11k, with the training schedule scaled to the shorter runs.
  - Caps sized for the 6 GB GPU.
  - Skips finished runs, resumes interrupted ones, and records state in `output/local/status.json`.
- **`docs/improvement_plan.md`:** Steps 0–4.

## Documentation edited in this step (before the changelog existed)

- **`docs/implementation_details.md`:** updated for the new defaults (about 37 lines).
- **`docs/ablations.md`:** metric names only ("Glass PSNR" → "PSNR in-mask"; transmission metrics removed).

From now on these two files are not edited; changes are recorded here.

## Tests

- New: `tests/test_losses.py` (3 tests) and `tests/test_local_run.py` (3 tests).
- Extended: `tests/test_fields.py` (skip-connection identity at start; time-noise decay).
- Updated: `tests/test_render_metrics.py`, for the new metric set.
- All passed.

## Measured effect (local runs, `-r 2`, shortened schedule; `output/local/`)

| Scene / variant | PSNR | PSNR in-mask | PSNR out-of-mask | Note |
|---|---|---|---|---|
| VSGD 0758 `full` (10k) | 31.19 | 28.89 | 36.99 | 199 min; glass coverage 0.61 |
| VSGD 0758 `no_separation` (10k) | 32.76 | 30.73 | 37.18 | the direct fit of the original images is better on the glass |
| 3D-FRONT scene_1 `full` (11k) | 30.45 | 29.58 | 31.59 | 162 min; coverage 0.90, spill 0.36 |
| Wayve scene_001 `full` (6k) | — | — | — | Phase II refused: glass coverage 0.27 (RANSAC found one facade; `max_patches = 4` counted pieces of it) |
| VSGD `no_factorization` | — | — | — | crashed on the 32M tile budget of the ray kernel |

These runs use different resolution and iterations from the lab results, so they are a baseline for the next steps (R1), not a comparison with the earlier R0 numbers.
