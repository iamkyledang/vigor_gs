"""
H1 - the hybrid interface (3D Gaussians rendered by gsplat, with a flattened glass layer; the repository default,
Step 1) represents the scene around and behind the glass better than 2D surfels (2DGS, diff-surfel-anych), without
hurting the glass planes extracted from it.

    source setup_local.sh --env
    .conda/bin/python H1.py --dry_run                               # plan, commands, time estimate; nothing runs
    mkdir -p output/hypotheses && nohup .conda/bin/python H1.py > output/hypotheses/H1.log 2>&1 &
    .conda/bin/python H1.py --report                                # the report again, from the finished runs

What runs (VSGD 0758, WayveScene101 scene_001, then 3D-FRONT-T scene_1; all -r 2; hypothesis_common.py has the
shared settings; `--scenes` picks a subset):
    hybrid   --interface_primitive hybrid   Phase I only
    surfel   --interface_primitive surfel   Phase I only
Phase I is the repository's Step 4 chain: Phase I-a (12k), glass planes, plane sweep, Phase I-b (to 24k). Then the
glass planes are extracted from the final Phase I too, and the direct image B of the test views is rendered and scored
(test/direct_24000). Only the primitive differs; same schedule, caps, seed and data.

Why Phase I only: H1 is a claim about the interface field. Outside the glass the composite equals B, so B's
out-of-mask metrics are the ones H1 predicts; inside the glass B is (by design) not the original image, so PSNR-M of B
is reported but not judged. Stopping after Phase I lets both primitives train 24k iterations within the budget.

Predictions (A = hybrid, B = surfel; A - B on the same test views):
    PSNR out-of-mask   VSGD -0.2 .. +0.3 (equal within 0.3)   Wayve +0.5 .. +1.2 (hybrid better)
                       3D-FRONT-T -0.2 .. +0.3 (equal within 0.3; a synthetic room, like VSGD indoors)
    SSIM / LPIPS out of the glass are not split by metrics.py; full-image SSIM / LPIPS are shown, not judged.
    Glass planes (final Phase I): coverage and precision within 3 points (VSGD) / 5 points (Wayve, 3D-FRONT-T: the
    glass box's planes vary run to run, Step 3 checks) of surfel.
Risk: 3D Gaussians can stack semi-transparent layers on the glass and absorb reflections, which would show as lower
glass coverage or precision.

Time (estimate, not measured): Phase I about 0.20 s/it (VSGD) and 0.22 s/it (Wayve) on this laptop, plus about 25 min
of glass extraction, plane sweep and scoring per run. 2 variants x 2 scenes x about 1.7-1.9 h = about 7.5 h
(range 5.7-9.8 h), plus about 1.25 h per variant on 3D-FRONT-T (0.14 s/it at 480 x 270): about 10 h in all.
`--dry_run` prints the estimate of what is left.
"""

import json
from pathlib import Path

import hypothesis_common as hc

KEY = 'H1'
ROOT = hc.OUTPUT / 'h1'
SCHEDULE = {'phase1': 24000, 'phase2': None}
VARIANTS = {
    'hybrid': hc.Variant('hybrid', model=('--interface_primitive', 'hybrid'), phase1_only=True),
    'surfel': hc.Variant('surfel', model=('--interface_primitive', 'surfel'), phase1_only=True),
}
NAMES = ('hybrid', 'surfel')
COMPARISON = hc.Comparison('hybrid', 'surfel', {
    'vsgd': {'PSNR out-of-mask': hc.Prediction('equal', -0.2, 0.3, margin=0.3)},
    'wayve': {'PSNR out-of-mask': hc.Prediction('better', 0.5, 1.2)},
    '3dfront': {'PSNR out-of-mask': hc.Prediction('equal', -0.2, 0.3, margin=0.3)},
})
GLASS_TOLERANCE = {'vsgd': 0.03, 'wayve': 0.05, '3dfront': 0.05}  # coverage / precision: hybrid may be at most this much below surfel


def report(scenes):
    method = f'direct_{SCHEDULE["phase1"]}'
    rows = hc.compare(ROOT, scenes, COMPARISON, method)
    glass_lines = ['| Scene | Variant | Phase I-a planes | coverage | precision | Final planes | coverage | precision | Verdict (final) |',
                   '|---|---|---|---|---|---|---|---|---|']
    glass = {}
    for scene in scenes:
        quality = {}
        for name in NAMES:
            path = ROOT / scene / name / 'h1_glass_quality.json'
            quality[name] = json.loads(path.read_text()) if path.exists() else {}
        glass[scene] = quality
        final_h, final_s = quality['hybrid'].get('final') or {}, quality['surfel'].get('final') or {}
        tolerance = GLASS_TOLERANCE[scene]
        if all(final_h.get(k) is not None and final_s.get(k) is not None for k in ('coverage', 'precision')):
            ok = all(final_h[k] >= final_s[k] - tolerance for k in ('coverage', 'precision'))
            glass_verdict = 'confirmed' if ok else 'refuted'
        else:
            glass_verdict = 'missing'
        for name in NAMES:
            first, final = quality[name].get('phase_ia') or {}, quality[name].get('final') or {}
            glass_lines.append(f'| {scene} | {name} | {hc._fmt(first.get("planes"))} | {hc._fmt(first.get("coverage"))} | {hc._fmt(first.get("precision"))} '
                               f'| {hc._fmt(final.get("planes"))} | {hc._fmt(final.get("coverage"))} | {hc._fmt(final.get("precision"))} '
                               f'| {"**" + glass_verdict + "**" if name == "hybrid" else ""} |')
    cost_lines = ['| Scene | Variant | Phase I time (h) | Peak VRAM (MB) | Gaussians at the end |', '|---|---|---|---|---|']
    costs = {}
    for scene in scenes:
        for name in NAMES:
            cost = hc.phase_cost(ROOT / scene / name, 'interface')
            costs[f'{scene}/{name}'] = cost
            cost = cost or {}
            cost_lines.append(f'| {scene} | {name} | {hc._fmt(cost["seconds"] / 3600 if cost.get("seconds") else None, 2)} '
                              f'| {hc._fmt(cost.get("peak_vram_mb"), 0)} | {hc._fmt(cost.get("points"))} |')
    sections = [
        '## Prediction check (direct image B after Phase I, test views)\n\n' + hc.comparison_table(rows) + '\n\n' + hc.VERDICT_RULE,
        f'## Glass planes (prediction: hybrid coverage and precision at most {GLASS_TOLERANCE} below surfel)\n\n' + '\n'.join(glass_lines),
        '## Means (B after Phase I; PSNR-M of B is not a prediction: inside the glass B is meant to differ from the image)\n\n'
        + hc.means_table(ROOT, scenes, NAMES, method),
        '## Cost (Phase I, from training.jsonl)\n\n' + '\n'.join(cost_lines),
    ]
    hc.write_report(KEY, 'H1: hybrid vs surfel interface', sections, {'comparisons': rows, 'glass': glass, 'cost': costs})


if __name__ == '__main__':
    hc.main(KEY, 'H1: hybrid (3DGS) vs surfel (2DGS) interface field, Phase I only', ROOT, SCHEDULE, VARIANTS, NAMES, report)
