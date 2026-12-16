# Step 1: hybrid interface field (3D Gaussians + flattened glass layer, gsplat)

- **When:** 2026-11-23, 16:40–17:10 (UTC+7).
- **Plan step:** Step 1 of `docs/improvement_plan.md`. It was implemented after Steps 2 and 3, as agreed; Step 4 followed directly.
- **Approved decisions (2026-11-23):**
  - one gsplat 3DGS pass, with the glass layer made of flattened Gaussians (H2; gsplat approved with Step 2);
  - promotion rule "flat and on the glass map";
  - normals from the shortest axis, with the surface loss weighted by flatness.

## Why

- **The gap outside the glass.** Deformable 3DGS beats VIGOR-GS by 2.45 dB outside the glass on 3D-FRONT, a static scene, so deformation is not the cause. 2D disks give lower novel-view PSNR than 3D Gaussians.
- **What the glass pipeline still needs:** surfaces for the glass layer, the surface pass, `L_surf`, RANSAC on surface depth, and the occlusion test.
- **The hybrid** keeps 3D ellipsoids for appearance and disks for the glass layer.

## What is computed

- **The field.** `HybridInterfaceField` (`scene/gaussian_model.py`) holds 3D Gaussians with occupancy p and opacity o, rendered with p·o as before. It has one extra per-Gaussian value, `flat` (never optimised; it is carried through pruning, cloning, splitting and checkpoints like any parameter).
- **Promotion (`promote_flat`), every `flat_interval` = 500 Phase I iterations.** It runs from `surface_from_iter` while densifying. A Gaussian is promoted when both hold:
  - its smallest scale is below `flat_ratio` = 0.1 × its middle scale;
  - it contributes to the glass map in at least one of `flat_views` = 4 sampled training views: present (p > 0.5) and transparent (o < 0.5), with its projected centre inside the glass mask and its depth within 5% of the surface-pass depth there (`train_interface.glass_layer_candidates`).
- **What promotion does.** The axes are permuted cyclically (a proper rotation, so the covariance is unchanged) so that the smallest becomes the third. The third scale is then held at 10⁻³ × the smaller in-plane scale (`effective_scales`, applied after the deformation network). A disk never turns back.
- **Normals.** Each Gaussian's normal is its shortest axis, flipped toward the camera; per Gaussian, flatness = 1 − s_min / s_mid.
- **Rendering** (`gaussian_renderer/interface_hybrid.py`; `render_interface` dispatches on the field type):
  - Direct pass: one depth-sorted gsplat pass (classic, eps2d 0.3) with channels RGB (SH toward the camera), world normal and flatness, plus expected depth (`RGB+ED`).
  - Surface pass: occupancy p alone, carrying o; `glass_map = surface_alpha − Σ w o`, as for disks.
  - The returned dictionary is the same as the disk renderer's, plus `flatness` and `screen_scale`; glass extraction, Phase II and `render.py` are unchanged.
- **Surface loss.** `L_surf` is multiplied per pixel by the rendered flatness (`utils/losses.surface_loss(..., weight)`).
- **Densification.** gsplat screen gradients (pixels) are scaled by [W/2, H/2] into the NDC units of the 3DGS threshold.

## Files

| File | Change |
|---|---|
| `scene/gaussian_model.py` | `rotation_to_quaternion`; `HybridInterfaceField`; `interface_field(model_args)` builds the field and its deformation scale dimension (3 for hybrid, 2 for disks) |
| `gaussian_renderer/interface_hybrid.py` | **new**: the gsplat renderer of the hybrid field |
| `gaussian_renderer/interface.py` | dispatches to it for `HybridInterfaceField` |
| `train_interface.py`, `utils/model_io.py` | build the field with `interface_field`. Promotion in the Phase I loop. Densification statistics from gsplat screen gradients. The surface loss is flatness-weighted. The deformation network's learning rate decays over `position_lr_max_steps` (one decay across Phase I-a and I-b, Step 4) |
| `utils/losses.py` | `surface_loss(..., weight)` |
| `arguments/__init__.py` | `ModelParams.interface_primitive = 'hybrid'` (`'surfel'` = 2D disks); `flat_interval`, `flat_views`, `flat_ratio`. `ARCHITECTURE` / `LEGACY_DEFAULTS` / `saved_architecture`: a model's architecture settings are read from its saved config, with the old meaning for settings it predates (`interface_primitive` → surfel, `separation` → clean, `deform_skip` → False) |
| `tests/test_hybrid_interface.py` | **new**, 4 tests: quaternion round trip; promotion keeps the ellipsoid and moves the thin axis last; the renderer's p·o / p / glass map / depth / normal / flatness on a disk; old configs build disks |

## Backward compatibility (fixed at 17:00)

Before this change, `train_interface` rewrote `config.json` with the current defaults on every run, including resumes. Resuming an interrupted Phase I trained with older code would therefore have switched it to the new defaults (already a latent problem for `deform_skip` since Step 0), and the checkpoint would not load. On resume, the architecture settings now always come from the saved config (`saved_architecture`). Models trained before Step 1 load as 2D disks everywhere.

## Tests

- Full suite: 87 passed (2026-11-23 17:05).
- The slow end-to-end tests now train Phase I with the hybrid field and run extraction, Phase II, the joint stage, render and metrics on it.

## Not measured yet

No scene has been trained with the hybrid field yet. A local check run is the next step (see the Step 4 entry for the commands).
