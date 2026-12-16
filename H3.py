"""
H3 - several glass planes (each with its voted support) and soft gating at the support edges reconstruct the glass
better than one plane with hard edges; the gain comes from the glass pixels the extra planes cover.

    source setup_local.sh --env
    .conda/bin/python H3.py --dry_run                               # plan, commands, time estimate; nothing runs
    mkdir -p output/hypotheses && nohup .conda/bin/python H3.py > output/hypotheses/H3.log 2>&1 &
    .conda/bin/python H3.py --report                                # the report again, from the finished runs
    .conda/bin/python H3.py --scenes 3dfront --only single_patch --no_glass_check   # keep the one plane even when it
                                                                    # fails the coverage/precision check (single_patch only)

What runs (VSGD 0758, WayveScene101 scene_001, then 3D-FRONT-T scene_1; all -r 2; shared folder output/hypotheses/shared, see
hypothesis_common.py). All use the raster reflection renderer (the default):
    full           the repository defaults: up to 8 planes, soft gating
    single_patch   --max_patches 1: the glass planes are extracted again from the same Phase I, keeping one plane
    hard_gating    the planes of `full`, first_hit without the soft-gating band (applied in-process; see
                   hypothesis_common.gating)
The two ablations copy the Phase I and plane sweep of `full` (Phase I 10k); each trains Phase II for 5k iterations
(no joint stage), renders the test views with components and scores them (test/ours_5000). Note: the Phase I-b of
`full` was trained with the multi-plane sweep, so single_patch isolates the planes used by the reflection model.

Predictions (A - B on the same test views):
    full - single_patch   PSNR-M  VSGD +0.5 .. +1.0   Wayve +1.5 .. +3.0   3D-FRONT-T +1.0 .. +3.0 (a glass box: one
                          plane covers one face; 5-6 planes covered 0.84-0.90 in the Step 3 checks)
                          PSNR out-of-mask equal within 0.15
                          over 70 % of the glass error reduction lies on pixels only `full`'s planes cover
    full - hard_gating    PSNR-M  VSGD +0.1 .. +0.4   Wayve +0.2 .. +0.5   3D-FRONT-T +0.1 .. +0.4
                          (low confidence; the band is narrow)
Reasoning: plane coverage of the glass rose from 54-78 % (one plane) to 83-97 % (multi-plane) in the Step 3
checks; pixels outside every support get alpha = 0, so the reflection can only be explained where a plane covers.

Time (estimate, not measured): `full` Phase I with the sweep about 51 min (VSGD) / 60 min (Wayve); each Phase II
(raster) about 0.55 s/it (VSGD) / 0.65 s/it (Wayve) for 5k iterations plus about 10 min of scoring, +4 min for
single_patch's extraction. Run first: about 7.9 h (range 5.9-10.2 h) for VSGD and Wayve, plus about 2.6 h for
3D-FRONT-T at 480 x 270; after H2 (the `full` Phase I exists): about 8.2 h in all.
"""

import dataclasses
import json
import sys

import hypothesis_common as hc

KEY = 'H3'
ROOT, SCHEDULE, VARIANTS = hc.SHARED_ROOT, hc.SHARED_SCHEDULE, hc.SHARED_VARIANTS
NAMES = ('full', 'single_patch', 'hard_gating')
OUT_OF_MASK = hc.Prediction('equal', -0.15, 0.15, margin=0.15)
COMPARISONS = (
    hc.Comparison('full', 'single_patch', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.5, 1.0), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 1.5, 3.0), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 1.0, 3.0), 'PSNR out-of-mask': OUT_OF_MASK},
    }),
    hc.Comparison('full', 'hard_gating', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.1, 0.4)},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.2, 0.5)},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.1, 0.4)},
    }),
)
GAIN_SHARE = 0.7  # predicted minimum share of the full - single_patch gain on pixels only full's planes cover


def report(scenes):
    method = f'ours_{SCHEDULE["phase2"]}'
    rows = [row for comparison in COMPARISONS for row in hc.compare(ROOT, scenes, comparison, method)]
    region_lines = ['| Scene | Region (glass pixels) | Pixel share | PSNR full | PSNR single_patch | Share of the gain |', '|---|---|---|---|---|---|']
    regions, region_verdicts = {}, {}
    for scene in scenes:
        a, b = ROOT / scene / 'full' / 'test' / method, ROOT / scene / 'single_patch' / 'test' / method
        if not ((a / 'patches').is_dir() and (b / 'patches').is_dir()):
            continue
        split = hc.region_split(a, b)
        regions[scene] = split
        labels = {'new': 'covered by full only', 'both': 'covered by both', 'neither': 'covered by neither', 'b_only': 'covered by single_patch only'}
        for region, label in labels.items():
            r = split['regions'][region]
            region_lines.append(f'| {scene} | {label} | {hc._fmt(r["pixel_share"])} | {hc._fmt(r["psnr_a"], 2)} | {hc._fmt(r["psnr_b"], 2)} | {hc._fmt(r["share_of_gain"])} |')
        share = split['regions']['new']['share_of_gain']
        region_verdicts[scene] = 'missing' if share is None else ('confirmed' if share >= GAIN_SHARE else 'refuted')
    verdict_lines = [f'- {scene}: share of the gain on pixels only `full` covers ≥ {GAIN_SHARE:.0%}: **{v}**' for scene, v in region_verdicts.items()]
    diagnosis_lines = ['| Scene | Variant | Coverage | Spill | PSNR covered glass | PSNR uncovered glass | Uncovered share of the glass error |', '|---|---|---|---|---|---|---|']
    diagnosis = {}
    for scene in scenes:
        for name in NAMES:
            path = ROOT / scene / name / 'glass_diagnosis.json'
            values = json.loads(path.read_text()) if path.exists() else {}
            diagnosis[f'{scene}/{name}'] = values
            diagnosis_lines.append(f'| {scene} | {name} | ' + ' | '.join(hc._fmt(values.get(k)) for k in
                                   ('coverage', 'spill', 'covered_psnr', 'uncovered_psnr', 'uncovered_share')) + ' |')
    sections = [
        '## Prediction check (Phase II models, test views)\n\n' + hc.comparison_table(rows) + '\n\n' + hc.VERDICT_RULE,
        '## Where the full − single_patch gain comes from (pooled over the test views)\n\n' + '\n'.join(region_lines)
        + ('\n\n' + '\n'.join(verdict_lines) if verdict_lines else ''),
        '## Glass diagnosis (diagnose_glass.py)\n\n' + '\n'.join(diagnosis_lines),
        '## Means\n\n' + hc.means_table(ROOT, scenes, NAMES, method),
    ]
    hc.write_report(KEY, 'H3: multi-plane glass with soft gating', sections,
                    {'comparisons': rows, 'regions': regions, 'region_verdicts': region_verdicts, 'diagnosis': diagnosis})


if __name__ == '__main__':
    # --no_glass_check: single_patch keeps its one plane even below --plane_min_coverage / --plane_min_precision
    # (3D-FRONT-T: one plane covers 44 % of the glass, so the check rejects it); the report should state its coverage.
    argv = sys.argv[1:]
    if '--no_glass_check' in argv:
        argv = [a for a in argv if a != '--no_glass_check']
        spec = VARIANTS['single_patch']
        VARIANTS['single_patch'] = dataclasses.replace(spec, glass=tuple(spec.glass or ()) + ('--plane_min_coverage', '0', '--plane_min_precision', '0'))
    hc.main(KEY, 'H3: multi-plane + soft gating vs one plane / hard gating (raster renderer)', ROOT, SCHEDULE, VARIANTS, NAMES, report, argv=argv)
