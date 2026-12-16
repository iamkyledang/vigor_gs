# Step 3: multi-plane glass with voted supports, soft gating, new α

- **When:** 2026-11-23, 13:30–16:40 (UTC+7). Extraction rules settled at 16:35; Phase II check runs started at 16:38.
- **Plan step:** Step 3 of `docs/improvement_plan.md`, in the agreed order 2 → 3 → 1 → 4.

## Approved decisions (2026-11-23)

| Topic | Decision |
|---|---|
| Support representation | a voted grid per plane in plane coordinates (non-convex, holes allowed), instead of convex hulls of sample fragments |
| Glass that is not a fixed plane (e.g. Wayve car windows) | out of scope. Masked pixels that fail a multi-view mask-consistency test are left out of plane fitting and of the coverage check, and get α = 0 |
| Soft gating | `w = max(support hit, g)` with `g` the Phase I glass map, only within a band around each support (5% of its size) |
| α | `α = w · σ(logit F_k(θ) + h_ψ)`, with a learnable F0 per plane initialised at the two-surface pane value 2F/(1+F) ≈ 0.077 |
| Planes | at most 8 planes; a plane is accepted if it adds ≥ 2% of the static glass pixels; planes < 3° and < 1% of the extent apart are merged |
| Frame ring | Phase I depth on a ring 2–6 px outside the mask also enters the plane fit |
| Revision, 14:20: vote rule | a masked pixel votes "glass" only where Phase I's glass surface lies on the plane; a surface in front means unseen, a surface behind means not glass |
| Revision, 14:20: ring use | ring points set only the plane offset (median); the normal comes from the glass samples alone |
| Revision, 16:05: support ownership | supports are **exclusive**: pixels owned by an accepted plane vote not glass for later candidates, so each glass pixel belongs to one plane. Without this, overlapping supports plus Eq. (9)'s nearest-plane rule cut panes into wedges |
| Revision, 16:20: self-consistency gate tried | per-plane tolerance from the plane's own inliers plus a ≥ 50% consistency gate. **Worse** (coverage VSGD 0.94 → 0.68, Wayve 0.88 → 0.75); kept as an option, off by default |
| Final, 16:35: default rule ("v5") | exclusive supports; glass surface on the plane within a fixed 10× RANSAC threshold; no consistency gate |
| Framework document | `framework.tex` and the framework `.md` docs are to be updated (dated notes) once the step is validated; `ablations.md` stays untouched |

## Files (so far)

| File | Change |
|---|---|
| `utils/glass_support.py` | **new.** Grid support of a plane: axes, cell lookup, packed-bit JSON encoding, dilation and closing, band, `support_record`, `grid_patch` (pads the grid so the band fits, without growing on reload) |
| `utils/glass_geometry.py` | patches are polygons (known geometry, old files) or grids. `validate_patches` / `patches_to_records` handle both. `first_hit(..., glass_map)`: support hits first, then band hits with weight `g`; new outputs `weight` and `band`. `on_patches` uses the band of a grid |
| `utils/patch_extraction.py` | **rewritten.** View maps; static glass (multi-view mask consistency); glass and ring samples; RANSAC with ring points (`fit_plane_with_ring`: normal from glass, offset median); plane merging; exclusive support voting with the surface rule (`_plane_rays`, `vote_support`); `depth_tolerance`; optional `support_consistency`; gain-based acceptance; quality measured on static glass |
| `extract_glass.py` | uses the new extraction; quality and extraction info (samples, static share, rejected candidates) in `glass_geometry.json`. Previews also show band hits (orange) and excluded non-static glass (magenta). A failed extraction is written with `accepted: false` |
| `gaussian_renderer/composition.py` | `alpha_form` ('sigmoid' / 'clip'), `PlaneReflectance` (learnable F0 per plane), `pane_f0`, `schlick_f0`. `build_blend` returns `(optical, constant, reflectance)`. `reflection_weight` uses `w`. `render_composite` passes the glass map to `first_hit` |
| `utils/model_io.py` | `DirectPass` also renders the Phase I glass map when the glass has grid supports |
| `train_reflection.py`, `render.py` | the learnable F0 module is trained, checkpointed and loaded; the glass map reaches `first_hit` |
| `arguments/__init__.py` | `GlassParams`: `max_patches` 4 → 8 (planes now), `support_views` 36, `static_vote`, `frame_ring`, `ring_inner/outer`, `support_vote`, `support_min_views`, `support_band`, `plane_min_gain`, `plane_merge_angle/offset`, `vote_spread` (0 = fixed), `vote_max` (10), `plane_min_consistency` (0 = off). `ReflectionParams`: `alpha_form` = 'sigmoid', `learn_f0` = True |
| `tests/test_glass_support.py` | **new**, 11 tests. `tests/test_glass_geometry.py`: the convex-hull fitting test was removed, since that code is gone |

**Backward compatibility.**

- Glass files with polygons still load and behave as before: weight 1, no band.
- Reflection configs from before Step 3 have no `alpha_form` / `learn_f0` and keep the clip form with the fixed F0.

## Extraction results on the local Phase I models (`output/step3_check/`, `-r 2`)

| Scene | Before (convex hulls, cap 4 pieces) | Voted supports, opaque-only vote (13:58) | + surface vote + ring offset-only (14:20) |
|---|---|---|---|
| VSGD 0758 | 1 plane in 4 pieces; coverage 0.579, precision 0.976 | 1 plane; 0.989 / 0.880 (spill below the window, plane tilted ~12° by floor ring points) | 8 planes; 0.815 / 0.993 (the one window split into parallel copies and spurious tilted planes) |
| 3D-FRONT 1 | 4 planes; 0.886 / 0.668 | 5 planes; 0.961 / 0.581 (box planes spill sideways: the other faces' masked pixels voted for them) | 6 planes; 0.905 / 0.683 |
| Wayve 001 | 1 plane in 4 pieces; 0.275 / 0.902, **rejected** | out of memory (the GPU was shared with the Step 2 run) | 5 planes; **0.836 / 0.890, accepted** |

## Variants tried (`output/step3_variants/`, 2026-11-23 15:00–16:35)

Each cell gives coverage / precision, then the number of planes.

| Variant | VSGD | 3D-FRONT | Wayve | Result |
|---|---|---|---|---|
| base: surface vote 3×, gain on hits | 0.815 / 0.993, 8 | 0.905 / 0.683, 6 | 0.836 / 0.890, 5 | VSGD window shattered into a patchwork of 8 planes |
| v1: gain counts on-plane pixels only | 0.831 / 0.993, 8 | 0.921 / 0.685, 7 | 0.843 / 0.883, 6 | still a patchwork |
| v2: v1 + merge offset 3% | 0.833 / 0.995, 8 | 0.936 / 0.681, 8 | 0.841 / 0.870, 7 | still a patchwork |
| v3: v1 + tolerance 6× | 0.942 / 0.981, 8 | 0.966 / 0.669, 6 | 0.892 / 0.859, 5 | best coverage, still a patchwork |
| v4: tolerance 3× in front, 10× behind | 0.938 / 0.974, 8 | 0.976 / 0.654, 7 | 0.900 / 0.849, 6 | still a patchwork, on 3D-FRONT too |
| **v5: exclusive supports, tolerance 10× → default** | **0.937 / 0.983, 6** | **0.837 / 0.668, 5** | **0.882 / 0.908, 4** | Wayve clean (one facade plane); VSGD mostly one plane (a strip near the floor split off); 3D-FRONT still has a diagonal plane |
| v6: v5 + inlier tolerance + consistency ≥ 0.5 | 0.684 / 0.997, 8 | 0.757 / 0.702, 7 | 0.749 / 0.924, 5 | worse; the diagonal plane passed (consistency 0.93) |

**Finding.** On 3D-FRONT, the diagonal plane (normal ≈ (0.13, 0.7, 0.7)) is in Phase I's own glass geometry: Phase I placed the transparent glass layer of the box as a slanted sheet, which the image loss allows because the depth of glass is unobservable. No extraction rule can recover the true faces from that. It has to be addressed where the glass layer is learned: Step 1 (flat glass-layer disks) or Step 4 (depth).

**Diagnostic tool.** `plane_map.py` (session scratchpad, not in the repo) colours each glass pixel by the plane it hits; the images were used for the readings above.

## Phase II check runs (Step 2 + Step 3 together), started 16:38

- **Folders:** `output/step3_check/{vsgd,3dfront,wayve}`.
- **Inputs:** Phase I linked from `output/local/<scene>/full`; glass from the default extraction above.
- **Settings:** the raster renderer, `alpha_form` sigmoid, learnable F0 per plane, soft gating. Same caps and schedules as the local baseline runs.
- **Script:** `output/step3_check/run_all.sh`. Results will be added here.
- **Observed:** Phase II starts at about 1.4 it/s, against 2.7 it/s in the Step 2 check. The soft gate needs the Phase I glass map, so every uncached frame now costs a second Phase I render pass. Re-rendering the frozen Phase I is the main Phase II cost and a candidate for a later speed-up.
