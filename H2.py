"""
H2 - the virtual camera on the real camera's side (the mirrored camera, Eq. 9b) is the correct model of the reflected
rays: a pinhole placed on the glass is wrong for nearby reflected objects, and no virtual camera at all is worse.

    source setup_local.sh --env
    .conda/bin/python H2.py --dry_run                               # plan, commands, time estimate; nothing runs
    mkdir -p output/hypotheses && nohup .conda/bin/python H2.py > output/hypotheses/H2.log 2>&1 &
    .conda/bin/python H2.py --report                                # the report again, from the finished runs

What runs (VSGD 0758, WayveScene101 scene_001, then 3D-FRONT-T scene_1; all -r 2; shared folder output/hypotheses/shared, see
hypothesis_common.py). All three use the ray kernel, so the renderer is the same and only the ray model differs:
    full_rays                --reflection_renderer rays              exact reflected rays (= the mirrored camera)
    pinhole_rays             --pinhole_virtual_camera                rays start at the Eq. (9b) pose on the glass
    no_virtual_camera_rays   --ablate_virtual_camera --reflection_renderer rays   G_R seen along the unreflected rays
Each copies the Phase I, plane sweep and glass planes of `full` (Phase I 10k, trained first if missing), then trains
Phase II for 5k iterations (no joint stage), renders the test views with components and scores them (test/ours_5000).
`full` itself (raster) is not needed here; H3 and H4 train it.

Predictions (A - B on the same test views):
    full_rays - pinhole_rays             PSNR-M  VSGD +0.2 .. +0.6   Wayve +0.1 .. +0.3   3D-FRONT-T +0.2 .. +0.6
    full_rays - no_virtual_camera_rays   PSNR-M  VSGD +0.8 .. +2.0   Wayve +0.5 .. +1.5   3D-FRONT-T +1.5 .. +3.0
                                         (3D-FRONT-T as ablations.py's no_virtual_camera)
    both                                 PSNR out-of-mask equal within 0.1 (the reflection acts on the glass only)
    order of the PSNR-M means            full_rays >= pinhole_rays > no_virtual_camera_rays, on both scenes
Reasoning: a pinhole on the glass has the right directions but wrong ray origins, which matters only when the reflected
objects are near the glass compared with the camera's distance (indoor VSGD and 3D-FRONT-T more than Wayve's distant
street).

Time (estimate, not measured): `full` Phase I with the sweep about 51 min (VSGD) / 60 min (Wayve); each Phase II with
the ray kernel about 0.60 s/it (VSGD) / 0.75 s/it (Wayve) for 5k iterations plus about 10 min of scoring. Run first:
about 8.4 h (range 6.3-10.9 h) for VSGD and Wayve, plus about 2.7 h for 3D-FRONT-T at 480 x 270 (its `full` Phase I
about 35 min, Phase II about 0.45 s/it); without the `full` Phase I (after H3 or H4): about 8.6 h in all.
"""

import hypothesis_common as hc

KEY = 'H2'
ROOT, SCHEDULE, VARIANTS = hc.SHARED_ROOT, hc.SHARED_SCHEDULE, hc.SHARED_VARIANTS
NAMES = ('full_rays', 'pinhole_rays', 'no_virtual_camera_rays')
OUT_OF_MASK = hc.Prediction('equal', -0.1, 0.1, margin=0.1)
COMPARISONS = (
    hc.Comparison('full_rays', 'pinhole_rays', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.2, 0.6), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.1, 0.3), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.2, 0.6), 'PSNR out-of-mask': OUT_OF_MASK},
    }),
    hc.Comparison('full_rays', 'no_virtual_camera_rays', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.8, 2.0), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.5, 1.5), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 1.5, 3.0), 'PSNR out-of-mask': OUT_OF_MASK},
    }),
    hc.Comparison('pinhole_rays', 'no_virtual_camera_rays', {  # the second half of the predicted order
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.2, 1.8)},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.2, 1.4)},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.9, 2.8)},
    }),
)


def report(scenes):
    method = f'ours_{SCHEDULE["phase2"]}'
    rows = [row for comparison in COMPARISONS for row in hc.compare(ROOT, scenes, comparison, method)]
    order_lines = ['| Scene | full_rays | pinhole_rays | no_virtual_camera_rays | Predicted order holds |', '|---|---|---|---|---|']
    order = {}
    for scene in scenes:
        values = [(hc.result(ROOT / scene / name, method) or {}).get('PSNR-M') for name in NAMES]
        holds = None if None in values else bool(values[0] >= values[1] > values[2])
        order[scene] = {'PSNR-M': dict(zip(NAMES, values)), 'holds': holds}
        order_lines.append(f'| {scene} | ' + ' | '.join(hc._fmt(v) for v in values) + f' | {"—" if holds is None else ("**yes**" if holds else "**no**")} |')
    sections = [
        '## Prediction check (Phase II models, test views)\n\n' + hc.comparison_table(rows) + '\n\n' + hc.VERDICT_RULE,
        '## Predicted order of the PSNR-M means: full_rays ≥ pinhole_rays > no_virtual_camera_rays\n\n' + '\n'.join(order_lines),
        '## Means\n\n' + hc.means_table(ROOT, scenes, NAMES, method),
    ]
    hc.write_report(KEY, 'H2: the mirrored virtual camera', sections, {'comparisons': rows, 'order': order})


if __name__ == '__main__':
    hc.main(KEY, 'H2: mirrored virtual camera vs pinhole on the glass vs no virtual camera (ray kernel for all)', ROOT, SCHEDULE,
            VARIANTS, NAMES, report)
