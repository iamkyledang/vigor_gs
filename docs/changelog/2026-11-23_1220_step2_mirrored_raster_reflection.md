# Step 2: exact reflection render by mirrored rasterization (virtual camera on the reflection side)

- **When:** 2026-11-23, from 12:20 (UTC+7). Code and tests 12:20–12:50; VSGD check run started 12:50.
- **Plan step:** Step 2 of `docs/improvement_plan.md`, in the agreed order 2 → 3 → 1 → 4.
- **Approved decisions (2026-11-23):**
  - gsplat in the existing `.conda`;
  - classic rasterization; AbsGS and antialiasing not used;
  - densification: first the 3DGS screen-space threshold, replaced at 13:05 by the 3D-gradient rule (see Revision);
  - soft cut of G_R at the glass;
  - the old ray kernel kept as an option (`--reflection_renderer rays`) and for the pinhole ablation.

## Revision 13:05: densification stays on 3D gradients

- **What happened.** In the first check run, densification used screen-space gradients with the 3DGS threshold 0.0002. G_R **never densified**: 20,000 points fell to 11,000 by iteration 1200. The ray-kernel run had 92,000 by iteration 1000.
- **Cause.** G_R receives gradient only through α (0.04–0.3), and only on glass pixels, so its screen-space gradients are 5–20× weaker than in plain 3DGS.
- **Response.** The run was stopped and its partial output deleted.
- **Approved decision (13:05).** Keep the 3D-gradient rule of the ray run for both renderers: ‖∂L/∂μ‖ × scene extent, threshold 0.00002. The check then changes only the renderer.
- **Code changes.**
  - `screen_grad_threshold` was removed.
  - `train_reflection.py` densifies as before Step 2.
  - The raster renderer retains the gradient of the deformed means.
- **Kept for later.** `screen_gradient_norms` stays in place for a later screen-space densification experiment, with α-normalised, calibrated or AbsGS variants.

## Why

- **Speed and tile budget.** The custom reflected-ray kernel took 0.76 s/iteration in Phase II on VSGD (7571 s for 10k iterations). It also needs a tile budget, which crashed `no_factorization` at 32M entries.
- **Densification.** The kernel's densification relies on 3D position gradients, because there is no screen space.
- **Geometry.** For planar glass, the exact reflected rays all pass through the mirrored camera centre `c' = M c`. The pinhole at `c_v` on the glass (Eq. 9b) does not reproduce them.

## What is computed (`gaussian_renderer/reflection_raster.py`, new)

For each distinct glass plane `n^T x + d = 0` visible in the view (patches on the same plane share one render), with `M = I − 2nn^T`:

```
mu'    = mu − 2 (n^T mu + d) n                     the field mirrored into the glass
Sigma' = M Sigma M
o'     = o · Phi(s (n^T mu + d) / sqrt(n^T Sigma n))   s = side of the plane the camera is on (this view)
color  = SH(mu − M c)                              direction the reflected ray arrives from, original frame
R_t    = gsplat.rasterization(mu', Sigma', o', color; real camera), cropped to the plane's pixels
```

- **Same rays as the exact kernel.** The real camera's view of the mirrored field is the same set of rays as the exact reflected rays `x_t(u) + s r_t(u)`. This is the "virtual camera on the reflection side, in front of G_R", in exact form.
- **The soft cut.** `Phi` is the share of each Gaussian on the camera side of the glass, so anything behind the glass is never reflected.
- **Unchanged:** α, the first-hit rule and the occlusion test.
- **Rasterizer settings:** classic 3DGS rasterization (eps2d 0.3 px², near plane `znear`), unpacked.
- **`unreflected` mode** (ablation `--ablate_virtual_camera`): no mirror; the part of G_R on the far side of the glass is seen straight through it.
- **`pinhole` mode** (ablation `--pinhole_virtual_camera`): always rendered by the old ray kernel, which already renders a true pinhole at `c_v`.

## Files

| File | Change |
|---|---|
| `gaussian_renderer/reflection_raster.py` | **new**: `plane_groups`, `render_reflection_raster`, `screen_gradient_norms` |
| `gaussian_renderer/composition.py` | new `reflection_renderer(params)`. `render_composite` calls the raster renderer or the ray kernel. Virtual-camera poses are still computed for `render.py`'s `virtual_cameras.json` |
| `arguments/__init__.py` | `ReflectionParams.reflection_renderer = 'raster'` (new; `'rays'` restores the kernel). The comment on `densify_grad_threshold` now says it applies to both renderers |
| `train_reflection.py` | prints which renderer is used. Densification is unchanged (3D gradients; see Revision 13:05) |
| `setup_local.sh` | installs gsplat (see `2026-11-23_1155_env_gsplat.md`) |
| `tests/test_reflection_raster.py` | **new**, 7 tests (below) |

**Backward compatibility.** A `reflection/config.json` written before this change has no `reflection_renderer`. Such models keep rendering with the ray kernel, so every existing result in `output/` renders exactly as it was trained. `--max_tile_entries` is ignored by the raster renderer.

## Tests (all passed, full suite, 2026-11-23 12:48; again after the revision at 13:10)

1. Coplanar patches (either normal orientation) share one render.
2. Old configs keep `rays`; pinhole always uses `rays`; unknown names are rejected.
3. A Gaussian in front of the glass appears within 1 px of its mirror image. One behind the glass is invisible in the reflection but visible in `unreflected` mode.
4. **Raster equals the exact ray kernel** on two planes at different angles, for both `exact` and `unreflected`:
   - relative difference < 3% at realistic Gaussian sizes, with the 0.3 px² dilation;
   - also < 3% for about 1 px Gaussians without the dilation.

   Measured: 0.3–2.0%. With the dilation and about 1 px Gaussians the difference is 22–29%. That is the standard 3DGS dilation, not a geometry error.
5. Gradients reach position, scale, rotation, opacity and colour, and the screen-space statistics are filled.

## Check run (VSGD 0758, Phase I copied from `output/local/vsgd/full`, same schedule and caps)

- **Folder:** `output/step2_check/vsgd_raster/`.
- **Command:** `output/step2_check/vsgd_raster/run.sh`.
- **Compared with:** the ray-kernel run `output/local/vsgd/full`.

Finished 2026-11-23 14:20. Rendering and metrics are the same as for the ray run: `metrics.py` and `diagnose_glass.py`.

| | rays (`output/local/vsgd/full`) | raster (`output/step2_check/vsgd_raster`) |
|---|---|---|
| PSNR / PSNR in-mask / PSNR out-of-mask | 31.19 / 28.89 / 36.99 | 31.11 / 28.80 / 36.99 |
| SSIM / LPIPS | 0.929 / 0.223 | 0.929 / 0.224 |
| PSNR on covered glass (`diagnose_glass.py`) | 31.14 | 30.78 |
| Mean α on glass | 0.290 | 0.285 |
| Phase II time, 10k iterations | 7571 s | 7073 s * |
| First 1000 iterations (before G_R fills up) | 689 s | 382 s |
| Peak VRAM | 3514 MB | 2866 MB |
| G_R points at the end | 99,510 | 99,517 |
| Render FPS (test) | 3.67 | 2.69 * |

\* The GPU was shared with test runs and glass extraction during parts of the raster run, so these timings are not clean.

**Reading:**

- **Accuracy.** Raster is 0.09 dB lower on the glass mask and 0.36 dB lower on covered glass, from a single seed. The expected sources are the 3DGS 0.3 px² dilation (classic mode) and EWA splatting versus exact closest-approach evaluation.
- **Speed.** At about 100k G_R points the renderer is no longer the bottleneck: both take about 750 s per 1000 iterations. The cost is the 8×256 deformation network (two frames per step) and re-rendering the frozen Phase I, whose cache of 24 views is smaller than the training set.
- **What raster does give:** no tile budget (the crash of `no_factorization`), 18% less memory, and 1.8× speed while G_R is small.

**Status:** whether raster stays the default is to be decided with the user. The ray kernel stays selectable with `--reflection_renderer rays`.
