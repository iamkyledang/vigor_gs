# Step 4: separating Phase I and II by parallax (plane sweep), without reflection-removal images or freezing

- **When:** 2026-11-23, 16:50–17:10 (UTC+7).
- **Plan step:** Step 4 of `docs/improvement_plan.md`.
- **Approved decisions (2026-11-23):**

| Topic | Decision |
|---|---|
| Transmission depth | **Approach A**, the plane sweep (explainable) |
| Phase I-a | trains on the **original images**; no GenSIRR / DAI clean images |
| Phase I-b loss | confidence blend `c·\|B − I\| + (1 − c)·\|B − T̃\|` inside the glass |
| Sweep cost | 1 − NCC (7×7) of high-pass luminance against the stack's 20th-percentile composite; 8 neighbours (±2, ±4, ±6, ±8); 64 inverse-depth hypotheses from the glass plane to far |
| Confidence | `c = exp(−(r/σ)²)`, `r` = \|I − median of the warped neighbours\| at the chosen depth; σ = 90th percentile of the same residual outside the glass |
| Static transmission | penalty `λ·mean\|Δμ\| / extent` for Gaussians behind a glass support |
| Joint stage | 30% of the Phase II iterations; B's gradient on the glass scaled by `1 − w(1 − s)`, `s` ramping 0.1 → 1 |

## Pipeline (`train.py`, with `--separation sweep`, the new default)

1. **Phase I-a:** `sweep_at` = 0.5 × the Phase I iterations, on the original images, glass prior on.
2. **Glass extraction** (Step 3).
3. **`sweep.py`:** the plane sweep for every training view; writes `<model>/sweep/`.
4. **Phase I-b:** the rest of Phase I (resumed), with the confidence blend and the static penalty.
5. **Glass extraction again**, from the final Phase I (`glass_geometry.json` source `phase_i_iteration_<N>`).
6. **Phase II** (Steps 2 and 3).
7. **`train_joint.py`:** the joint stage; writes `<model>/joint/`, which `render.py` prefers.
8. **Render and metrics.**

Every step is skipped when done, so an interrupted run resumes. Models whose config has no `separation` (before Step 4) keep the old chain: clean images, frozen Phase I.

## What is computed

- **Plane sweep** (`utils/parallax.py`):
  - For each glass pixel u (`first_hit` with the soft-gating weight > 0), distances along the ray run from the glass hit to `sweep_far` × extent, uniform in inverse depth.
  - The neighbours are warped through the 3D point at each distance.
  - At the best depth (lowest cost): `T̃` = 20th percentile of the warped colours and the view itself (a min-composite: the additive reflection removed); `r` = \|I − median of the warped neighbours\|; `c = exp(−(r/σ)²)`.
  - σ = 90th percentile of `r` outside the glass, computed with Phase I-a's depth, where no reflection exists.
  - Pixels with fewer than 3 valid warped samples get c = 1 and T̃ = I.
  - Quantiles are computed in row chunks to bound memory.
- **`sweep.py`** writes:
  - `<model>/sweep/<image>.pt`: crop box, plus float16 depth, c, T̃ (linear) and the region;
  - `summary.json`: per-view and mean confidence, low-confidence share, σ, and the Phase I iteration it came from;
  - `preview/<image>.png`: image | T̃ | c.
- **Phase I-b** (`train_interface.py`):
  - **When it applies:** with `separation sweep`, once a sweep made at or before the resumed iteration exists.
  - **Image term:** `weighted_l1` = `c·|B − I| + (1 − c)·|B − T̃|`.
  - **D-SSIM:** against `c·I + (1 − c)·T̃`.
  - **Static term:** `λ_static · mean‖Δμ‖ / extent` over Gaussians behind a glass support (`utils/glass_geometry.behind_glass`: on the far side of a plane by more than 1% of the extent, with their orthogonal projection inside the support's band).
- **Joint stage** (`train_joint.py`):
  - **What trains:** the interface field and deformation, the reflection field and deformation, and the blend modules, from their Phase I and Phase II checkpoints at their final learning rates; no densification.
  - **Composite:** `(1 − α) B_g + α R` with `B_g = B.detach() + s (B − B.detach())`, `s = 1 − w(1 − s_glass)`.
  - **Losses:** those of Phase II plus the static penalty.
  - **Fixed parts:** first-hit geometry, occluders and the glass map come from the cached Phase II direct pass (the glass is fixed).
  - **Memory:** the previous frame of the motion loss is rendered without gradients.

## Files

| File | Change |
|---|---|
| `utils/parallax.py` | **new**: high-pass, projection and warping, NCC cost, plane sweep, min-composite target, confidence (`sweep_view`) |
| `sweep.py` | **new**: Step 4a command (`--sweep_*` options) |
| `train_joint.py` | **new**: Step 4b joint stage (`gate`, `joint_iterations`, `joint_done`) |
| `train_interface.py` | `fits_original`, `sweep_maps`, the Phase I-b losses, the static penalty; `Scene` is loaded without clean images in sweep mode |
| `train.py` | the Step 4 chain above; `--sweep_args`, `--joint_args` |
| `render.py`, `utils/model_io.py` | load the joint-stage checkpoints when they exist (`load_interface(..., joint=True)`) |
| `utils/losses.py` | `weighted_l1` |
| `utils/glass_geometry.py` | `behind_glass` |
| `arguments/__init__.py` | `ModelParams.separation = 'sweep'` (an architecture setting; legacy meaning 'clean'); `sweep_at` 0.5, `lambda_static` 1.0; `SweepParams` (`sweep_hypotheses` 64, `sweep_far` 20, `sweep_offsets` '2,4,6,8', `sweep_percentile` 0.2, `sweep_window` 7); `joint_fraction` 0.3, `joint_gate` 0.1 |
| `tests/test_parallax.py` | **new**, 2 tests on a synthetic two-layer scene |
| `tests/test_separation.py` | **new**, 5 tests: blend, sweep maps, behind_glass, the gate, legacy architecture |
| `tests/test_pipeline.py` | the end-to-end chain test also asserts the sweep and joint outputs, the Phase I-a iteration (30 of 60) and the joint steps (18) |

## Measured on the synthetic two-layer scene (`tests/test_parallax.py`)

The setup is a transmission 1 unit behind the glass and an additive reflection texture on a virtual plane 3 units behind it, seen by 9 cameras translating along x.

| Measure | Value |
|---|---|
| Transmission depth (median relative error) | < 5%: the transmission, not the reflection |
| Min-composite target vs the observed image, error to the true transmission | mean −33%, spread −21% |
| Mean confidence on glass: reflection strength 0 / 0.2 / 0.4 | 0.999 / 0.842 / 0.625 |

**Limitation.** A min-composite of 9 frames removes only the part of an additive reflection that moves differently from the transmission. A uniform veil, and part of a smooth reflection texture, remain in T̃; there the confidence blend and Phase II's reflection field have to take over.

## Not measured yet

No real scene has been trained with the Step 4 chain yet.

## Not done yet

- The ablation suite (`run_ablations.py`, `local_run.py`) has not been adapted to the new chain. Variants that copy Phase I from `full` copy only `interface/` and therefore recompute the sweep. To be discussed together with `ablations.md`.
