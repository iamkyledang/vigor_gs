# Framework Revision 2 and documentation; gsplat confirmed as the default renderer

- **When:** 2026-11-23, 18:10–18:35 (UTC+7).

## Decision

**gsplat (`reflection_renderer raster`) is the default reflection renderer** (user, 2026-11-23). It already was the default for new models since Step 2; this confirms it. The custom reflected-ray kernel stays available with `--reflection_renderer rays`, and it is still used by the pinhole ablation and by models trained before Step 2. No code change.

## `docs/framework.tex` / `framework.pdf`: Revision 2

- **Structure kept.** The equations are rewritten in place (the Revision 1 source is in git, commit 2c38d7c).
- **Revision note** at the top (R1–R7).
- **Section 6 "Revision history"** lists the Revision 1 and Revision 2 forms of every changed equation.

What changed, by section:

| Section | Revision 2 content |
|---|---|
| 1 | The hybrid interface field (flag `f_i`, promotion, shortest-axis normals, flatness). No reflection-removed images. Voted, exclusive supports. Static transmission. |
| 2, Phase I | New training-flow figure. Eq. 2 is a 3DGS pass. Eq. 3 (I-a), 3a (flatness-weighted), 3b–3c (plane sweep, target, confidence), 3d (I-b blend), 3e (static penalty). |
| 2, Phase II | Eq. 5: the mirrored virtual camera and the mirrored field with the soft near plane. Eq. 8 with the reflectance logits. Eq. 8b: the joint-stage gate. |
| 3 | Plane extraction; Eq. 9 with the soft-gating weight `w`; Eq. 10 learnable `F0_k` with the two-surface pane value; Eq. 11 sigmoid form. The old Eq. 9b pinhole is kept only as an ablation. |
| 4, Scope | Inference with the joint-stage parameters. New assumptions and limits: parallax needed; a uniform veil stays in `T̃`; non-planar or moving glass is outside the model. |
| 5 | Provenance with new sources: gsplat, PGSR, Collins (plane sweep), Szeliski et al. (layer separation by low-percentile composites). |
| 6 | Revision history; implementation status. |

The interface renderer's symbol changed from `R_2D` to `R_I`.

**PDF build.** `framework.pdf` was rebuilt locally with `mathptmx` + `amssymb` in place of `newtxtext,newtxmath`, which are not installed on the laptop; it is the same Times look. `framework.tex` itself still uses `newtx` and compiles unchanged wherever it is installed. The build had 0 LaTeX errors, 5 pages.

## Markdown docs

| File | Change |
|---|---|
| `docs/implementation_details.md` | **Added** "Revision 2 (2026-11-23)": R.1 equation-to-code map, R.2 defaults of new models, R.3 which older sections are superseded. The older sections are kept; ten of them got a one-line dated note pointing to R. |
| `README.md` | Revision 2 description, the gsplat requirement, the new steps (`sweep.py`, `train_joint.py`) and the chain in `train.py`; clean images only for Revision 1 models; test count 87 |
| `docs/improvement_plan.md` | **Added** "Status (2026-11-23)" with a table of Steps 0–4 and their changelog entries |
| `docs/ablations.md` | not touched (the ablations will be discussed later) |

## Revision, 18:50: Eq. 5 reworded to match the code (user request)

**Before.** Eq. 5 called the virtual camera "the mirror image of the real camera" (`c^v = M_k c_t`, behind the glass).

**What the code does** (`gaussian_renderer/reflection_raster.py`):
- the camera is never moved: the virtual camera is the real camera `C_t`, on the same side of the glass as `G_R`;
- `V_dyn` mirrors `G_R` across the active plane at render time (`M_k G_R`), and the real camera renders that copy through the glass.

**Now** Eq. 5 reads `C^v_t = V_dyn(C_t, Π_k) = C_t`, `R_t = R_3D(M_k G_R(t), C^v_t)`.

- The mirrored-camera view is mentioned once, as an equivalent description that gives the same image; the implementation never forms that camera.
- The same wording was changed in the R5 revision note, the Sec. 3 "Virtual camera" paragraph, the provenance table and the revision-history row.
- `implementation_details.md`: row R.1 "Eq. 5, 9b" and the note under 7.1 were changed to match.

The math and the code are unchanged. `framework.pdf` was rebuilt: 0 errors, 5 pages.
