"""
H4 - rendering the reflection field by mirroring it across each glass plane and rasterizing it with gsplat (the
repository default, Step 2) gives the same images as the custom per-pixel reflected-ray kernel (diff-surfel-anych
vigor_ray_forward/backward), with less memory and no tile budget. Only the renderer of G_R changes: the interface
field, the reflection Gaussians, the densification statistic (3D position gradients), alpha and first_hit are the same.

    source setup_local.sh --env
    .conda/bin/python H4.py --dry_run                               # plan, commands, time estimate; nothing runs
    mkdir -p output/hypotheses && nohup .conda/bin/python H4.py > output/hypotheses/H4.log 2>&1 &
    .conda/bin/python H4.py --report                                # the report again, from the finished runs

What runs (VSGD 0758, WayveScene101 scene_001, then 3D-FRONT-T scene_1; all -r 2; shared folder output/hypotheses/shared, see
hypothesis_common.py):
    full        raster reflection renderer (default)                     \  same Phase I, sweep and glass planes;
    full_rays   --reflection_renderer rays (also H2's control)           /  Phase II 5k iterations, no joint stage
    render test: each of the two trained models is rendered again with both renderers (test views, no video), in
                 copies of its folder under <scene>/render_test/<model>__<renderer>/; back to back, nothing else on the GPU.
The training comparison includes what each renderer does to training; the render test isolates the renderer alone.

Predictions:
    trained   full - full_rays        PSNR-M equal within 0.3 (predicted mean -0.3 .. +0.1); PSNR out-of-mask within 0.1
    render    same model, raster vs rays: PSNR between the two renders on the glass 35-45 dB; PSNR-M equal within 0.3
    cost      Phase II peak VRAM: raster / rays 0.75-0.85
              Phase II time: raster / rays 0.9-1.1 overall; 0.4-0.75 over the first fifth (while G_R is small)
              render FPS (render test): raster / rays 1.0-1.5
              the ray kernel may exceed the 64M tile budget (an error) on Wayve; raster has no budget
              (observed 2026-11-25: the budget, then GPU memory, at 100k reflection Gaussians; Wayve now uses 60k
              for both renderers, hypothesis_common.SCENE_CAPS)
    3D-FRONT-T gets the same predictions (TRAINED covers every scene of hypothesis_common.SCENES).
Reasoning: for planar glass the mirrored camera reproduces the reflected rays exactly; the remaining differences are
3DGS's 0.3 px^2 screen-space dilation and EWA splatting vs the kernel's exact 3D closest approach (unit test: 0.3-2 %).

Time (estimate, not measured): `full` Phase I with the sweep about 51 min (VSGD) / 60 min (Wayve); Phase II about
0.55 / 0.65 s/it (raster) and 0.60 / 0.75 s/it (rays) for 5k iterations, plus about 10 min of scoring each; render
test about 15 min per scene. Run first: about 6.5 h (range 4.8-8.4 h) for VSGD and Wayve, plus about 2.1 h for
3D-FRONT-T at 480 x 270. After H2 and H3 (`full` and `full_rays` exist): only the render tests, about 0.6 h.
"""

import traceback

import hypothesis_common as hc

KEY = 'H4'
ROOT, SCHEDULE, VARIANTS = hc.SHARED_ROOT, hc.SHARED_SCHEDULE, hc.SHARED_VARIANTS
NAMES = ('full', 'full_rays')
RENDERERS = ('raster', 'rays')
TRAINED = hc.Comparison('full', 'full_rays', {
    scene: {'PSNR-M': hc.Prediction('equal', -0.3, 0.1, margin=0.3), 'PSNR out-of-mask': hc.Prediction('equal', -0.1, 0.1, margin=0.1)}
    for scene in hc.SCENES
})
AGREEMENT_DB = (35.0, 45.0)
RATIOS = {  # raster / rays
    'peak VRAM (Phase II)': (0.75, 0.85),
    'Phase II time': (0.9, 1.1),
    'Phase II s/it, first fifth': (0.4, 0.75),
    'render FPS (render test)': (1.0, 1.5),
}


def clone_name(model, renderer):
    return f'render_test/{model}__{renderer}'


def run_render_tests(scenes, status):
    import torch

    failures = []
    method = f'ours_{SCHEDULE["phase2"]}'
    for scene in scenes:
        for model in NAMES:
            if not hc.finished(ROOT / scene / model, method):
                print(f'[hypotheses] render test of {scene}/{model} skipped: the model is not finished', flush=True)
                failures.append(f'{scene}/render_test/{model}')
                continue
            for renderer in RENDERERS:
                key = f'render_test/{model}__{renderer}'
                try:
                    hc.render_test(ROOT, scene, model, renderer, SCHEDULE)
                    status.set(scene, key, state='done')
                except KeyboardInterrupt:
                    raise
                except (Exception, SystemExit) as error:  # e.g. the tile budget of the ray kernel
                    traceback.print_exc()
                    status.set(scene, key, state='failed', error=f'{type(error).__name__}: {error}')
                    failures.append(f'{scene}/{key}')
                finally:
                    torch.cuda.empty_cache()
    return failures


def ratio_row(scene, label, raster, rays):
    value = raster / rays if raster is not None and rays not in (None, 0) else None
    low, high = RATIOS[label]
    verdict = 'missing' if value is None else ('confirmed' if low <= value <= high else 'refuted')
    return {'scene': scene, 'quantity': label, 'raster': raster, 'rays': rays, 'ratio': value, 'predicted': [low, high], 'verdict': verdict}


def report(scenes):
    method = f'ours_{SCHEDULE["phase2"]}'
    rows = hc.compare(ROOT, scenes, TRAINED, method)
    render_rows, agreements, ratios = [], {}, []
    for scene in scenes:
        for model in NAMES:
            same_model = hc.Comparison(clone_name(model, 'raster'), clone_name(model, 'rays'), {
                scene: {'PSNR-M': hc.Prediction('equal', -0.3, 0.3, margin=0.3)}})
            render_rows += hc.compare(ROOT, [scene], same_model, method)
            x, y = ROOT / scene / clone_name(model, 'raster') / 'test' / method, ROOT / scene / clone_name(model, 'rays') / 'test' / method
            if (x / 'renders').is_dir() and (y / 'renders').is_dir():
                agreement = hc.agreement(x, y)
                glass = agreement['psnr_glass']
                agreement['verdict'] = 'missing' if glass is None else ('confirmed' if AGREEMENT_DB[0] <= glass <= AGREEMENT_DB[1] else
                                                                        ('better than predicted' if glass > AGREEMENT_DB[1] else 'refuted'))
                agreements[f'{scene}/{model}'] = agreement
        cost = {name: hc.phase_cost(ROOT / scene / name, 'reflection') or {} for name in NAMES}
        ratios.append(ratio_row(scene, 'peak VRAM (Phase II)', cost['full'].get('peak_vram_mb'), cost['full_rays'].get('peak_vram_mb')))
        ratios.append(ratio_row(scene, 'Phase II time', cost['full'].get('seconds'), cost['full_rays'].get('seconds')))
        ratios.append(ratio_row(scene, 'Phase II s/it, first fifth', cost['full'].get('seconds_per_iteration_first_fifth'),
                                cost['full_rays'].get('seconds_per_iteration_first_fifth')))
        fps = {r: (hc.result(ROOT / scene / clone_name('full', r), method) or {}).get('FPS') for r in RENDERERS}
        ratios.append(ratio_row(scene, 'render FPS (render test)', fps['raster'], fps['rays']))
    status = hc.Status(ROOT / 'status.json').data
    failures = [f'{scene}/{name}: {entry.get("error")}' for scene in scenes for name, entry in status.get(scene, {}).items()
                if entry.get('state') == 'failed' and ('rays' in name)]
    agreement_lines = ['| Model | Views | PSNR between renders (all) | (glass) | Verdict (35-45 dB on glass) |', '|---|---|---|---|---|']
    for key, a in agreements.items():
        agreement_lines.append(f'| {key} | {a["views"]} | {hc._fmt(a["psnr_all"], 2)} | {hc._fmt(a["psnr_glass"], 2)} | **{a["verdict"]}** |')
    ratio_lines = ['| Scene | Quantity | Raster | Rays | Raster / rays | Predicted | Verdict |', '|---|---|---|---|---|---|---|']
    for r in ratios:
        ratio_lines.append(f'| {r["scene"]} | {r["quantity"]} | {hc._fmt(r["raster"], 2)} | {hc._fmt(r["rays"], 2)} | {hc._fmt(r["ratio"], 2)} '
                           f'| {r["predicted"][0]:.2f} .. {r["predicted"][1]:.2f} | **{r["verdict"]}** |')
    sections = [
        '## Trained models: full (raster) vs full_rays\n\n' + hc.comparison_table(rows) + '\n\n' + hc.VERDICT_RULE,
        '## Render test: one trained model, both renderers\n\n' + hc.comparison_table(render_rows) + '\n\n' + '\n'.join(agreement_lines),
        '## Cost (Phase II from training.jsonl; FPS from the render test of `full`; the GPU also drives the desktop)\n\n' + '\n'.join(ratio_lines),
        '## Ray-kernel failures (e.g. the tile budget)\n\n' + ('\n'.join(f'- {f}' for f in failures) if failures else 'None.'),
        '## Means\n\n' + hc.means_table(ROOT, scenes, list(NAMES) + [clone_name(m, r) for m in NAMES for r in RENDERERS], method),
    ]
    hc.write_report(KEY, 'H4: mirrored rasterization vs the custom ray kernel', sections,
                    {'comparisons': rows, 'render_test': render_rows, 'agreement': agreements, 'ratios': ratios, 'failures': failures})


if __name__ == '__main__':
    hc.main(KEY, 'H4: gsplat mirrored rasterization vs the custom reflected-ray kernel for G_R', ROOT, SCHEDULE, VARIANTS, NAMES, report,
            render_tests=len(NAMES) * len(RENDERERS), extra_runs=run_render_tests)
