# Change log of `vigor_gs_quan_dang`

Each change set has its own file, `YYYY-MM-DD_HHMM_<topic>.md` (local time, UTC+7). Each file records:

- when the change was made;
- why it was made;
- every file it touched, before → after;
- new options and how to turn the change off;
- tests run;
- measured effect.

This folder is the record of what changed and when.

- **`framework.tex` and the `.md` docs that describe the framework:** updated with dated notes once each step is validated (user decision, 2026-11-23).
- **`ablations.md`:** not touched until the ablations are discussed.

The steps follow `docs/improvement_plan.md`. The agreed order of implementation is **Step 2 → Step 3 → Step 1 → Step 4**.

| Date / time | Entry | Plan step | Status |
|---|---|---|---|
| 2026-11-23 01:08–02:00 | [Recipe alignment, metrics, local tools](2026-11-23_0108_step0_recipe_alignment.md) | Step 0 | done; local runs measured |
| 2026-11-23 11:55–12:50 | [gsplat added to the local environment](2026-11-23_1155_env_gsplat.md) | Step 2 (setup) | done |
| 2026-11-23 12:20–14:20 | [Exact reflection render by mirrored rasterization](2026-11-23_1220_step2_mirrored_raster_reflection.md) | Step 2 | done; gsplat confirmed as the default (18:10) |
| 2026-11-23 13:30–16:40 | [Multi-plane glass, voted supports, soft gating, new α](2026-11-23_1330_step3_multiplane_soft_gating.md) | Step 3 | done; extraction checked; the Phase II check runs were stopped at 17:15 (user) |
| 2026-11-23 16:40–17:10 | [Hybrid interface field (3D Gaussians + flattened glass layer)](2026-11-23_1640_step1_hybrid_interface.md) | Step 1 | implemented, tests pass; no real-scene run yet |
| 2026-11-23 16:50–17:10 | [Parallax separation: plane sweep, Phase I-b, joint stage](2026-11-23_1650_step4_parallax_separation.md) | Step 4 | implemented, tests pass; no real-scene run yet |
| 2026-11-23 17:40–18:00 | [Lab server: the Steps 0–4 full run (v2)](2026-11-23_1800_lab_server_v2_run.md) | run setup | ready |
| 2026-11-23 18:10–18:35 | [Framework Revision 2, docs; gsplat confirmed as default](2026-11-23_1830_framework_revision2_docs.md) | docs | done |
| 2026-11-24 10:00–11:00 | [Modal runner, presence-reset fix, SSIM-M / LPIPS-M / FPS](2026-11-24_1030_modal_resume_metrics.md) | run setup, metrics | done; tests pass; resume checked against Drive |
