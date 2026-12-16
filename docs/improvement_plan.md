# VIGOR-GS: improvement plan (Nov 2026)

Four changes, applied in order, each evaluated on its own before the next one starts. Expected gains below are **estimates** derived from the measurements in Section 1. They are not results.


## Status (2026-11-23)

| Step | Status | Record |
|---|---|---|
| 0: recipe | done; local runs measured | `docs/changelog/2026-11-23_0108_step0_recipe_alignment.md` |
| 2: virtual camera (mirrored, gsplat) | done; checked on VSGD; the default renderer, confirmed by the user | `docs/changelog/2026-11-23_1220_step2_mirrored_raster_reflection.md` |
| 3: multi-plane supports, soft gating, new α | done; extraction checked on the three scenes | `docs/changelog/2026-11-23_1330_step3_multiplane_soft_gating.md` |
| 1: hybrid interface | done; synthetic tests only | `docs/changelog/2026-11-23_1640_step1_hybrid_interface.md` |
| 4: parallax separation (plane sweep, Approach A) | done; synthetic tests only | `docs/changelog/2026-11-23_1650_step4_parallax_separation.md` |

- **Order:** implemented 2 → 3 → 1 → 4.
- **Step 4 design differences from Section 6 below:** the transmission depth comes from Approach A (the plane sweep); there is no Step 4a feasibility gate.
- **Next:** the full configuration on the lab GPU (`docs/changelog/2026-11-23_1800_lab_server_v2_run.md`), then the ablations.

## 1. Starting point

All numbers come from the same protocol: `eval_masked_baselines.py` (branch `d_masked_baseline_eval`), the same reference images from `colmap/`, and the same test split. VSGD is scored at 964×540, Wayve at 1636×612, 3D-FRONT at 960×540. The VIGOR-GS VSGD run is trained and rendered at `-r 1` (1927×1080) and downsampled for scoring, because the RT-Splatting and `viet_huynh` VSGD runs exist only at `-r 2`.

| Scene | Method | PSNR in glass | PSNR outside glass | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| VSGD 0758 | RT-Splatting | **33.27** | 37.28 | **34.77** | .945 | **.167** |
| | Deformable 3DGS | 32.28 | **38.68** | 34.30 | .946 | .181 |
| | VIGOR-GS (`quan_dang`) | 28.11 | 37.18 | 30.50 | .922 | .224 |
| Wayve 001 | Deformable 3DGS | **27.27** | **26.95** | **26.80** | .905 | **.122** |
| | RT-Splatting | 24.76 | 23.52 | 23.58 | .869 | .149 |
| | VIGOR-GS (`quan_dang`) | 25.30 | 24.11 | 24.19 | .846 | .196 |
| 3D-FRONT 1 | Deformable 3DGS | **28.82** | **32.54** | **30.95** | .865 | **.220** |
| | RT-Splatting | 28.55 | 31.61 | 30.22 | .858 | .230 |
| | VIGOR-GS (`quan_dang`) | 26.50 | 30.09 | 28.48 | .818 | .273 |

The target is the best row of each scene: **RT-Splatting on VSGD, Deformable 3DGS on Wayve and 3D-FRONT**.

Diagnostics measured on the current renders (`test/ours_30000/{patches,alpha,direct}`):

| | VSGD | Wayve | 3D-FRONT |
|---|---|---|---|
| Share of the glass mask covered by patches | 54% (7–93% per view) | 64% | 78% |
| Covered glass, direct → composite (dB) | 25.3 → 30.8 | 25.5 → 28.2 | 22.8 → 27.2 |
| Uncovered glass (α = 0, stays at direct) | 27.5 | 23.6 | 24.0 |
| Share of glass error from uncovered pixels | 63% | 79% | 50% |
| Mean α on covered glass (Schlick alone ≈ 0.04) | 0.34 | 0.22 | 0.24 |
| Patch pixels outside the mask: composite vs direct | +0.3 dB | +1.4 dB | +2.3 dB |
| Clean images (Phase I target) | GenSIRR, 512 px short side | DAI, mean change in glass 3.5/255 | DAI, mean change in glass 10.1/255 |

Where the gap is:
- **VSGD:** the whole gap is inside the glass. Outside it, VIGOR-GS matches RT.
- **Wayve:** the interface field outside the glass is the main gap (glass is only 29% of the pixels).
- **3D-FRONT:** both regions.

## 2. Step 0 (prerequisite): align the training recipe

This step is not one of the four changes. Without it, any gain from Step 1 is mixed up with the recipe differences already known from `viet_huynh`, RT-Splatting and Deformable 3DGS.

| Setting | Now | Change to |
|---|---|---|
| `lambda_dssim`, both phases | 0 | 0.2 |
| Deformation MLP | 4×128, 6/6 frequencies | 8×256, 10/6 frequencies; warm-up 3000; time noise (as `viet_huynh`) |
| `max_interface_points` | 500k (full by iteration 3k) | 1.5M (Wayve), 1M (others), or occupancy-based pruning as RT |
| `max_reflection_points` | 250k (full by iteration 3–5k) | 500k; check that densification still runs after 5k |

Resolution stays as in `SCENE_RESOLUTIONS`: `-r 1` for VSGD and 3D-FRONT-T, `-r 2` for WayveScene101. At `-r 1` on VSGD, the GenSIRR clean images (made at 512 px short side) are upsampled about 2× inside the glass. Step 4 removes this dependence.

**Expected:** +0.3 to 1.0 dB outside the glass on Wayve and 3D-FRONT; better SSIM and LPIPS everywhere.

## 3. Step 1: hybrid interface field (3DGS appearance + 2DGS glass layer)

**Why.** Deformable 3DGS beats VIGOR-GS by 2.45 dB outside the glass on 3D-FRONT, a static scene, so deformation can't be the reason. 2D surfels are known to give lower novel-view PSNR than 3D Gaussians. But the glass pipeline needs surfaces: the occupancy × opacity glass layer, the surface pass, `L_surf`, RANSAC on surface depth, and the occlusion test.

**Design.**
- `InterfaceField` holds two primitive sets that share one deformation network:
  - **G_I^3D**: 3D ellipsoids for appearance (the opaque scene and the transmission), opacity `p·o` as now;
  - **G_I^2D**: 2D disks for the glass layer and surfaces, with occupancy and opacity.
- **Direct pass:** both sets in one depth-sorted compositing pass. With two rasterizers, composite their RGBA outputs by per-pixel depth. A first version can accept the sort error at boundaries.
- **Surface pass, glass map, patch extraction:** G_I^2D only, so `utils/patch_extraction.py` and `first_hit` stay unchanged.
- **Assignment:** initialise every SfM point as 3D. Promote a Gaussian to 2D when its smallest scale falls below a fraction of the others (it has become flat), or when it sits inside the glass mask with low opacity. Disks never turn back into ellipsoids.
- A simpler alternative: flattened 3DGS (a planar / PGSR-style scale-min regulariser near the glass), one primitive type.

**Files:** `scene/gaussian_model.py` (a new `HybridInterfaceField`, or two `InterfaceField` instances), `gaussian_renderer/interface.py` (joint direct pass), `submodules/` (3DGS rasterizer; `viet_huynh` already vendors `diff-gaussian-rasterization`), `train_interface.py` (densification for two sets).

**Expected:** +0.5 to 1.5 dB outside the glass on 3D-FRONT and Wayve; about 0 to +0.5 on VSGD.

**Risks:**
- Glass extraction gets worse if the glass layer is under-populated. Watch patch `coverage` and `precision`.
- 3D Gaussians can stack semi-transparent layers, which makes it easier for the interface field to absorb reflections. Step 4's constraints address this.

**Go / no-go:** keep it if PSNR outside the glass improves on 3D-FRONT and patch coverage does not drop by more than 5 points.

## 4. Step 2: virtual camera on the reflection side, in front of G_R

**Design.**
- For each patch, place a pinhole camera at `c_v` on the glass (Eq. 9b), looking along the reflected direction toward G_R.
- Render G_R with a standard 3DGS rasterizer (near plane at ε), one render per visible patch, and select per pixel by patch ID.
- This replaces the custom ray kernel (`render_reflected_rays`, `tile_candidates`): it removes the tile-budget errors and gives screen-space densification gradients.
- `--pinhole_virtual_camera` already gives the same geometry in the current renderer, so this step can be evaluated before any rasterizer work.

**Expected:**
- **Speed:** large gain in FPS and Phase II time (currently 10 FPS on VSGD).
- **Accuracy:** neutral for distant reflections; a loss for reflections near the glass. A pinhole on the glass does not reproduce the true reflected rays of a planar patch: those meet, extended backward, at the mirrored camera centre behind the glass (`mirrored_center`). The unit test already measures more than 2 px displacement against exact rays.

**Go / no-go:**
1. First run `--pinhole_virtual_camera` against `exact` on all three scenes (Phase II only, Phase I copied).
2. If glass PSNR on test views drops by more than 0.2 dB, keep the per-patch rasterizer but place the camera at the **mirrored centre** `mirror_k(c)`, with the near plane at the glass. For a planar patch that is exact, and it keeps the speed and densification benefits.

## 5. Step 3: soft gating

**Why.** It has the largest measured upside. Uncovered glass causes 50–79% of the glass error, and adding reflections even just outside the mask helps.

**Design.**
- **Support of α:** `w(u) = max(hit_k(u), g(u))`, where `hit_k` is the patch hit and `g` is the interface field's glass map (surface pass, trained with the mask BCE as now). Inside the training mask, use `max(w, M_t)` during training only; never use test masks.
- **Uncovered glass pixels** (w > 0 but no patch hit) use the plane of the nearest patch, extended beyond its convex hull. Equivalently, intersect all patch planes and take the nearest hit within a dilated hull.
- **α:** `α = w(u) · σ(logit F_k(θ) + h)`, with a learnable reflectance scale per patch (`F0_k`, initialised at 0.04). This replaces `clip(F + h)`, which already averages 0.22–0.34 in practice.
- Raise `max_patches` from 4 to 8 or more (Wayve has many shop windows).

**Files:** `gaussian_renderer/composition.py` (`reflection_weight`), `utils/glass_geometry.py` (`first_hit` with a nearest-plane fallback), `utils/patch_extraction.py` (`max_patches`, hull dilation).

**Expected (upper bound, if uncovered pixels end up like covered ones):**
- in glass: +1.6 (VSGD), +4.7 (Wayve), +2.0 dB (3D-FRONT);
- full image: about +1.4, +0.7 and +0.7 dB.

Realistic: about half of that, because uncovered pixels include mask borders and coarse mask regions (shutters, fences on Wayve).

**Go / no-go:** keep it if PSNR in glass improves on all three scenes and PSNR outside the glass does not drop by more than 0.1 dB.

## 6. Step 4: separating Phase I and Phase II by motion on the glass

**Assumption.** The transmission behind the glass is static.

**Correction to the plain form "moving pixels on the glass = reflection".** Reflections of a static world are also static in 3D: they form a rigid virtual scene behind the glass. The cue is therefore **parallax**: glass content whose motion does not match the transmission's depth under the known COLMAP poses. Two limits follow:
- Far content can't be separated. For distant points both layers move by the same rotation homography `K R_ij K⁻¹`, because the mirror leaves relative rotations unchanged.
- Reflections are additive, so no glass pixel is pure transmission. Separation must be a soft weight, not a hard cut.

**4a. Feasibility check (before any rewrite):**
1. Render transmission depth from the current Phase I.
2. Warp about ±10 neighbouring training frames into each test view.
3. Inside the glass, compute the per-pixel low-percentile composite (Szeliski et al. 2000 min-composite).
4. Compare it against the original image and against the GenSIRR / DAI clean images.

If it removes visible reflection structure, continue. If it matches the original, the reflections on that scene are too far away for motion to separate them.

**4b. Design:**
- **Static transmission.** Gaussians seen through the glass get zero deformation (masked deformation output or an `|Δμ|` penalty). Keep the deformation MLP for the rest of the scene: Wayve has moving traffic outside the glass, and the static RT-Splatting lost about 3 dB to Deformable 3DGS there.
- **Phase I is trained on the original images.** Inside the glass, each pixel is weighted by a parallax-consistency confidence `c(u)` (robust, RobustNeRF / SpotLessSplats style), or the self-made min-composite target is used. GenSIRR / DAI images become optional: a decaying low-pass prior, kept as an ablation.
- **Constraints so the interface field can't absorb rigid reflections:**
  - 2DGS depth-distortion loss (one surface per ray) in the glass region;
  - SH degree 0–1 for glass-region Gaussians;
  - an exclusion loss between ∇B and ∇(αR).
- **No freezing.** Phase II trains G_R on the residual. A joint stage then follows, with a per-pixel gradient gate on B inside the glass:
  ```python
  s = 1 - w * (1 - s_glass)            # s_glass ramps 0.1 -> 1 during the joint stage
  B_g = B.detach() + s * (B - B.detach())
  I_hat = (1 - alpha) * B_g + alpha * R
  ```
- **The prior on α** (Step 3) stops G_R from absorbing the transmission: doing so would need α ≈ 1.

**Files:** `train_interface.py` (confidence weights, depth-distortion loss, glass-region SH limit), a new `utils/parallax.py` (warping, confidence, min-composite), `train_reflection.py` (a joint stage with the gate; Phase I no longer frozen), `scene/deformation.py` (zero deformation behind the glass).

**Expected:**
- The only step aimed at the remaining VSGD gap: about 3 dB in glass after Step 3, which comes from the frozen, GenSIRR-trained direct image.
- The PSNR floor becomes roughly the direct fit of the original images (34.44 on VSGD in `viet_huynh`), with G_R as extra capacity on top.
- Small effect on Wayve, where DAI barely changes the glass.
- Removes the dependence on single-image reflection removal; this is the main methodological contribution.

**Risks:**
- Separation quality can no longer be read from PSNR alone, because one field can explain everything.
- Too little parallax on scenes whose reflections are far away (see 4a).

## 7. Evaluation protocol

**Run ladder.** Each row adds one step. Phase-II-only steps copy Phase I from the previous row.

| Run | Contents |
|---|---|
| R0 | current `quan_dang` runs (no re-run needed) |
| R1 | R0 + Step 0 |
| R2 | R1 + Step 1 |
| R3 | R2 + Step 2 (also its `exact` / mirrored-camera control) |
| R4 | R3 + Step 3 |
| R5 | R4 + Step 4 |

**Scenes and resolutions (training):** VSGD 0758 `-r 1`, 3D-FRONT scene_1 `-r 1`, Wayve scene_001 `-r 2`. Iterations unchanged within the ladder.

**Scoring resolution:**
- 3D-FRONT and Wayve: scored at the training resolution, the same as the baselines.
- VSGD: two scores per run:
  - downsampled to 964×540 (`eval_masked_baselines.py -r 2`), for comparison with RT-Splatting, Deformable 3DGS and `viet_huynh`, which exist only at that size;
  - native 1927×1080 (`metrics.py`), for comparisons within the ladder.
- A full-resolution comparison against RT on VSGD needs RT re-trained at `-r 1`.

**Metrics** (all from `eval_masked_baselines.py`, so they are comparable with the baselines):
- PSNR in glass, PSNR outside glass, PSNR, SSIM, LPIPS.
- For each step, a per-view win count against the previous rung and against the best baseline.

**Diagnostics per run:**
- patch coverage and precision;
- PSNR on covered and uncovered glass pixels;
- mean α and its distribution on glass;
- share of glass residual explained by αR;
- Gaussian counts over training;
- FPS and training time.

**Layer separation** (needed for Step 4):
- side-by-side B / αR renders;
- Transmission PSNR against GT layers, if 3D-FRONT-T provides them.

**Noise:** two seeds for R0 and for any step whose effect is below 0.3 dB.

## 8. Projected outcome

Rough estimates, assuming each step lands near its realistic value:

| | VSGD | Wayve | 3D-FRONT |
|---|---|---|---|
| R0 | 30.5 | 24.2 | 28.5 |
| After Steps 0–3 | ~32 | ~25.5–26.5 | ~30–31 |
| Target | 34.77 (RT) | 26.80 (Deformable 3DGS) | 30.95 (Deformable 3DGS) |

Wayve and 3D-FRONT become reachable with Steps 0–3. VSGD needs Step 4 to work.
