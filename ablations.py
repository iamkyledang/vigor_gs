"""
The VIGOR-GS ablation suite: four ablations against `full` on VSGD 0758, WayveScene101 scene_001 and 3D-FRONT-T
scene_1. No repository file is changed; `full` is the repository default (hypothesis_common.py has the shared runner).

    A1 no_factorization     --ablate_factorization    the interface without occupancy x opacity (Sec. 1, Eq. 2);
                                                       its own Phase I; judged first on the glass planes it yields
    A2 no_reflection_field  train_no_reflection_field.py   no dedicated reflection field: R is the frozen interface
                                                       field mirrored across the glass; only alpha trains (the A2
                                                       "separate fields" / A3 "dedicated reflection field" rows merged)
    A3 no_virtual_camera    --ablate_virtual_camera   G_R seen along the unreflected camera rays (Eq. 5, 9)
    A4 fixed_f0             --no_learn_f0             the fixed two-surface Schlick F0 instead of a learned F0 per
                                                       glass plane (Step 3)

A2-A4 copy the Phase I, plane sweep and glass planes of `full`.

Joint stage (profiles kaggle_t4 and smoke): every variant continues after Phase II with the joint stage of the method
(train_joint.py; for no_reflection_field the joint stage of train_no_reflection_field.py: G_I and alpha together, R
re-rendered from the current G_I), 0.3 x the Phase II iterations, and is scored as test/joint_<phase2>/; its Phase II
renders and scores (test/ours_<phase2>/) stay. Two more ablations:
    A5 no_joint             `full` without the joint stage: a copy of the scored Phase II model of `full` (no training)
    A6 no_separation        --ignore_clean_images     one field fits the original images (reflections included) for the
                                                       whole Phase I: no plane sweep, no glass planes, no Phase II, no
                                                       joint stage; its own Phase I; the direct image is scored
                                                       (test/direct_<phase1>). The flag's name is historical: no variant
                                                       here reads reflection-removed images (separation 'sweep': `full`
                                                       also fits the original images); what it removes is the plane
                                                       sweep of Phase I-b and everything after Phase I
Two candidates for the next model (2026-11-29; joint profiles only), not ablations of `full`:
    R1 residual_lambda0     --separation residual --ablate_virtual_camera --lambda_sep 0
                                                       Phase I of no_separation reused (one field on the original
                                                       images), its own glass planes, Phase II with a per-plane alpha
                                                       gate (s_k from 0.5), joint stage without separation pressure
    R2 residual_ramp        as R1 with --lambda_sep 1  the same Phase II (copied from R1); the joint stage pulls B toward
                                                       the plane-sweep transmission with a weight ramped 0 -> 1 (and the
                                                       static penalty with it)
    Decision rule (fixed before the runs): keep the one with the best mean PSNR-M over the three scenes, if its PSNR
    out-of-mask is at most 0.1 dB below the reference (no_virtual_camera: same virtual-camera setting).
The laptop profile (shared with H2-H4) keeps the old protocol: every variant stops after Phase II, no A5 / A6.

Profiles:
    lab_main   the residual candidates only (residual_lambda0, residual_ramp; the main experiment's model as the
               external reference `full`) at the main-experiment configuration on the lab RTX PRO 6000: Phase I 30k /
               Phase II 30k / joint 9k, caps 1M / 500k, -r 1/2/1; each run trained from scratch (about 110 h for all six).
    laptop     (default) this RTX 3060 Laptop: the folder, schedule and `full` of H2-H4 (output/hypotheses/shared,
               Phase I 10k / Phase II 5k); all three scenes at -r 2 (hypothesis_common.SCENES); caps 250k / 100k Gaussians.
    kaggle_t4  ablations_kaggle_t4.py on Kaggle (2 x T4 16 GB): VSGD -r 1, Wayve -r 2, 3D-FRONT-T -r 1; Phase I 16k /
               Phase II 4k; caps 500k / 200k Gaussians; checkpoints every 500 iterations; no comparison videos.

    source setup_local.sh --env
    python ablations.py --dry_run                 # plan, commands, time estimate; nothing runs
    python ablations.py                           # all scenes, all variants, then output/hypotheses/ablations_report.md
    python ablations.py --scenes vsgd --only full,fixed_f0
    python ablations.py --report                  # the report again, from the finished runs

Predictions (A = full, B = the ablation; A - B on the same test views of each scene):
    no_virtual_camera     PSNR-M  VSGD +0.8 .. +2.0   Wayve +0.5 .. +1.5   3D-FRONT-T +1.5 .. +3.0
    fixed_f0              PSNR-M  +0.2 .. +0.8 on every scene; the mean alpha on the glass moves
    no_reflection_field   PSNR-M  VSGD +1.0 .. +3.0   Wayve +1.0 .. +3.0   3D-FRONT-T +0.5 .. +2.0; alpha on the glass
                          falls (alpha turns down a reflection the scene field cannot explain); smallest on the indoor
                          3D-FRONT-T, whose reflected room is partly seen in the training views
    the three above       PSNR out-of-mask equal within 0.1 (they change the reflection only)
    no_joint              PSNR-M +0.2 .. +0.8 (the joint stage repairs the direct image B on the glass); PSNR
                          out-of-mask better by at least 0 (off the glass B trains freely)
    no_separation         PSNR-M +0.3 .. +1.5 (one field cannot hold the transmission and a reflection that moves with
                          the camera); PSNR out-of-mask better by at least 0 (full's interface trains longer: the joint stage)
    no_factorization      the glass planes lose at least 10 points of coverage or precision, or are rejected;
                          PSNR-M +1.0 .. +3.0 if it trains at all
    residual_ramp - no_virtual_camera   PSNR-M VSGD +0.3 .. +1.5, Wayve / 3D-FRONT-T +0.0 .. +0.5; out-of-mask equal
    residual_* - no_separation          PSNR-M at least 0 (it starts from the single field)
    residual_ramp - residual_lambda0    PSNR-M VSGD equal within 0.3, Wayve +0.0 .. +0.7, 3D-FRONT-T +0.2 .. +1.4

Time on the laptop (estimate; `--dry_run` prints what is left): `full` is shared with H3/H4, so this depends on what
already exists. On Kaggle (2 x T4): about 37 GPU-hours, about 20 h of session time; see ablations_kaggle_t4.py.
"""

import dataclasses
import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import hypothesis_common as hc

KEY = 'ablations'
NAMES = ('full', 'no_virtual_camera', 'fixed_f0', 'no_reflection_field', 'no_factorization')
ALL_SCENES = ('vsgd', 'wayve', '3dfront')
VARIANTS = {
    **hc.SHARED_VARIANTS,
    'no_virtual_camera': hc.Variant('full', reflection=('--ablate_virtual_camera',)),
    'fixed_f0': hc.Variant('full', reflection=('--no_learn_f0',)),
    'no_reflection_field': hc.Variant('full', alpha_only=True),
    'no_factorization': hc.Variant('no_factorization', model=('--ablate_factorization',)),
}
# Profiles with 'joint': every variant above plus the joint stage, A5 no_joint (full's Phase II model, copied) and
# A6 no_separation (Phase I on the original images only, scored on its direct image; last: it trains its own Phase I).
# hc.SHARED_VARIANTS itself is not changed (H2-H4 keep their Phase II protocol).
JOINT_NAMES = ('full', 'no_joint', 'no_virtual_camera', 'fixed_f0', 'no_reflection_field', 'no_factorization', 'no_separation',
               'residual_lambda0', 'residual_ramp')
# R1 / R2 (2026-11-29), the residual design: the Phase I of no_separation reused as the residual Phase I (renamed:
# ignore_clean_images False, separation 'residual'), its own glass planes, Phase II with the per-plane alpha gate and
# without the virtual camera, then the joint stage with lambda_sep 0 (R1) or ramped 0 -> 1 (R2). R2 copies R1's
# Phase I, glass planes and Phase II: only its joint stage differs.
RESIDUAL = ('--separation', 'residual')
RESIDUAL_PHASE1 = (('ignore_clean_images', False), ('separation', 'residual'))
JOINT_VARIANTS = {**VARIANTS, **{name: dataclasses.replace(VARIANTS[name], joint=True) for name in NAMES},
                  'no_joint': hc.Variant('full', results_of='full'),
                  'no_separation': hc.Variant('no_separation', model=('--ignore_clean_images',), phase1_only=True),
                  'residual_lambda0': hc.Variant('no_separation', model=RESIDUAL, glass=(), reflection=('--ablate_virtual_camera', '--lambda_sep', '0'),
                                                 joint=True, phase1_config=RESIDUAL_PHASE1),
                  'residual_ramp': hc.Variant('residual_lambda0', model=RESIDUAL, reflection=('--ablate_virtual_camera', '--lambda_sep', '1'),
                                              joint=True, share_phase2=True)}

# Profile lab_main (2026-11-29): the residual candidates at the main experiment's configuration, every run trained
# from scratch (its own Phase I, Phase II and joint stage; nothing copied between runs). The reference `full` is the
# main experiment's model (output/<scene>_v2, scored as test/ours_30000 = its joint-stage state); only its JSON
# results are copied into the folder, it is never trained here.
MAIN_NAMES = ('full', 'residual_lambda0', 'residual_ramp')
MAIN_VARIANTS = {
    'full': hc.Variant('full', joint=True, external=True, method='ours_30000'),
    'residual_lambda0': hc.Variant('residual_lambda0', model=RESIDUAL, reflection=('--ablate_virtual_camera', '--lambda_sep', '0'), joint=True),
    'residual_ramp': hc.Variant('residual_ramp', model=RESIDUAL, reflection=('--ablate_virtual_camera', '--lambda_sep', '1'), joint=True),
}

PROFILES = {
    'laptop': {'schedule': hc.SHARED_SCHEDULE},
    'kaggle_t4': {
        'schedule': {'phase1': 16000, 'phase2': 4000},
        'resolutions': {'vsgd': 1, 'wayve': 2, '3dfront': 1},
        'caps': ('--max_interface_points', '500000', '--max_reflection_points', '200000', '--reflection_init_points', '30000',
                 '--max_tile_entries', '64000000'),
        # Host-RAM cache of the frozen Phase I renders (8 channels x 4 bytes per pixel): VSGD -r 1 66 MB per view,
        # Wayve -r 2 32 MB, 3D-FRONT-T 17 MB. Two workers share about 29 GB of RAM.
        'scene_caps': {'vsgd': ('--cache_views', '80'), 'wayve': ('--cache_views', '100'), '3dfront': ('--cache_views', '140')},
        'checkpoint_interval': 500,
        'video': False,
        'joint': True,  # the joint stage for every variant, and the no_joint ablation
        # Seconds per iteration / fixed minutes on one T4 (estimates: the L4 Phase II of VSGD -r 1 measured 2.19 s/it at
        # 500k reflection Gaussians; a T4 is about 1.5x slower than an L4; smaller caps and a larger cache here).
        'time_model': {
            # Phase I measured on the Kaggle T4s (interface/training.jsonl of full, 16k iterations: 3.64 / 3.32 / 3.20 h).
            'phase1': {'vsgd': 0.82, 'wayve': 0.75, '3dfront': 0.72},
            'raster': {'vsgd': 2.0, 'wayve': 1.3, '3dfront': 0.9},
            'rays': {'vsgd': 2.3, 'wayve': 1.5, '3dfront': 1.0},
            'alpha_only': {'vsgd': 0.12, 'wayve': 0.08, '3dfront': 0.05},
            'phase1_steps_min': {'vsgd': 40, 'wayve': 35, '3dfront': 20},
            'evaluate_min': {'vsgd': 15, 'wayve': 15, '3dfront': 8},
            'alpha_only_min': {'vsgd': 15, 'wayve': 15, '3dfront': 8},
            'extract_min': 6,
            'direct_eval_min': {'vsgd': 8, 'wayve': 8, '3dfront': 4},
            'render_test_min': {'vsgd': 6, 'wayve': 6, '3dfront': 3},
            # Joint stage (estimates): Phase II s/it x joint_factor (the interface trains too); no_reflection_field:
            # the interface pass with gradients plus the mirrored G_I, re-rendered every step.
            'joint_factor': 1.4,
            'alpha_joint': {'vsgd': 0.6, 'wayve': 0.55, '3dfront': 0.45},
        },
    },
    # The main experiment's configuration on the lab RTX PRO 6000 (setup_lab_gpu.sh: train.py with the repository
    # defaults, -r 1 / 2 / 1, --checkpoint_interval 1000, --max_tile_entries 2e9, 3D-FRONT-T without the glass
    # thresholds): Phase I 30k, Phase II 30k, joint stage 9k, caps 1M / 500k Gaussians, 50k reflection seeds, 32
    # cached views. The residual candidates only (MAIN_VARIANTS), each trained from scratch.
    'lab_main': {
        'schedule': {'phase1': 30000, 'phase2': 30000},
        'resolutions': {'vsgd': 1, 'wayve': 2, '3dfront': 1},
        'caps': ('--max_tile_entries', '2000000000'),
        'scene_caps': {'vsgd': (), 'wayve': (), '3dfront': ('--plane_min_coverage', '0', '--plane_min_precision', '0')},
        'checkpoint_interval': 1000,
        'video': True,
        'joint': True,
        'variants': 'main',
        # Seconds per iteration on the lab PRO 6000, measured from the main runs' training.jsonl (all sessions: Phase I
        # 1.1 / 6.1 / 3.0 h, Phase II 8.4 / 17.7 / 5.7 h, joint 6.5 / 2.7 / 1.35 h). Joint stage: Phase II s/it x joint_factor.
        'time_model': {
            'phase1': {'vsgd': 0.134, 'wayve': 0.74, '3dfront': 0.36},
            'raster': {'vsgd': 1.0, 'wayve': 2.13, '3dfront': 0.68},
            'rays': {'vsgd': 1.2, 'wayve': 2.5, '3dfront': 0.8},
            'alpha_only': {'vsgd': 0.1, 'wayve': 0.1, '3dfront': 0.05},
            'phase1_steps_min': {'vsgd': 15, 'wayve': 15, '3dfront': 10},
            'evaluate_min': {'vsgd': 15, 'wayve': 15, '3dfront': 8},
            'alpha_only_min': {'vsgd': 15, 'wayve': 15, '3dfront': 8},
            'extract_min': 5,
            'direct_eval_min': {'vsgd': 6, 'wayve': 6, '3dfront': 3},
            'render_test_min': {'vsgd': 6, 'wayve': 6, '3dfront': 3},
            'joint_factor': {'vsgd': 2.6, 'wayve': 0.5, '3dfront': 0.8},
            'alpha_joint': {'vsgd': 0.6, 'wayve': 0.55, '3dfront': 0.45},
        },
    },
    # The code paths of lab_main at the smoke test's tiny schedule (its numbers mean nothing).
    'smoke_main': {
        'schedule': {'phase1': 600, 'phase2': 150},
        'resolutions': {'vsgd': 4, 'wayve': 8, '3dfront': 2},
        'caps': ('--max_interface_points', '60000', '--max_reflection_points', '20000', '--reflection_init_points', '5000',
                 '--max_tile_entries', '64000000', '--plane_min_coverage', '0', '--plane_min_precision', '0'),
        'scene_caps': {'vsgd': ('--cache_views', '20'), 'wayve': ('--cache_views', '20'), '3dfront': ('--cache_views', '20')},
        'checkpoint_interval': 100,
        'video': False,
        'joint': True,
        'variants': 'main',
        'time_model': None,
    },
    # Tests of the code paths only (ablations_kaggle_t4.py with VIGOR_LOCAL_TEST=1): tiny schedule and caps, low
    # resolution, every glass plane set accepted. Its numbers mean nothing.
    'smoke': {
        'schedule': {'phase1': 1200, 'phase2': 150},
        'resolutions': {'vsgd': 4, 'wayve': 8, '3dfront': 2},
        'caps': ('--max_interface_points', '60000', '--max_reflection_points', '20000', '--reflection_init_points', '5000',
                 '--max_tile_entries', '64000000', '--plane_min_coverage', '0', '--plane_min_precision', '0'),
        'scene_caps': {'vsgd': ('--cache_views', '20'), 'wayve': ('--cache_views', '20'), '3dfront': ('--cache_views', '20')},
        'checkpoint_interval': 100,
        'video': False,
        'joint': True,
        'time_model': None,  # the laptop's
    },
}
SCENE_FOLDERS = {'vsgd': ('VSGD', '0758'), 'wayve': ('WayveScene101', 'scene_001'), '3dfront': ('3D-FRONT-T', 'scene_1')}

OUT_OF_MASK = hc.Prediction('equal', -0.1, 0.1, margin=0.1)
COMPARISONS = (
    hc.Comparison('full', 'no_virtual_camera', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.8, 2.0), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.5, 1.5), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 1.5, 3.0), 'PSNR out-of-mask': OUT_OF_MASK},
    }),
    hc.Comparison('full', 'fixed_f0', {
        scene: {'PSNR-M': hc.Prediction('better', 0.2, 0.8), 'PSNR out-of-mask': OUT_OF_MASK} for scene in ALL_SCENES
    }),
    hc.Comparison('full', 'no_reflection_field', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 1.0, 3.0), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 1.0, 3.0), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.5, 2.0), 'PSNR out-of-mask': OUT_OF_MASK},
    }),
    hc.Comparison('full', 'no_factorization', {scene: {'PSNR-M': hc.Prediction('better', 1.0, 3.0)} for scene in ALL_SCENES}),
    # A5 (joint profiles only): full with its joint stage vs full's Phase II model.
    hc.Comparison('full', 'no_joint', {scene: {'PSNR-M': hc.Prediction('better', 0.2, 0.8),
                                               'PSNR out-of-mask': hc.Prediction('better', 0.0, float('inf'))} for scene in ALL_SCENES}),
    # A6 (joint profiles only): full with its joint stage vs one field on the original images (test/direct_<phase1>).
    hc.Comparison('full', 'no_separation', {scene: {'PSNR-M': hc.Prediction('better', 0.3, 1.5),
                                                    'PSNR out-of-mask': hc.Prediction('better', 0.0, float('inf'))} for scene in ALL_SCENES}),
    # R1 / R2 (residual design; predictions fixed 2026-11-29, before the runs). The reference with the same virtual
    # camera setting is no_virtual_camera.
    hc.Comparison('residual_ramp', 'no_virtual_camera', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.3, 1.5), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.0, 0.5), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.0, 0.5), 'PSNR out-of-mask': OUT_OF_MASK},
    }),
    # lab_main: against the main experiment's model (virtual camera on; the only reference at that configuration).
    *(hc.Comparison(candidate, 'full', {
        'vsgd': {'PSNR-M': hc.Prediction('better', 0.0, 1.5), 'PSNR out-of-mask': OUT_OF_MASK},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.0, 0.5), 'PSNR out-of-mask': OUT_OF_MASK},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.0, 0.5), 'PSNR out-of-mask': OUT_OF_MASK},
    }) for candidate in ('residual_ramp', 'residual_lambda0')),
    # Starting from the single field, the residual model should never end below it.
    hc.Comparison('residual_ramp', 'no_separation', {scene: {'PSNR-M': hc.Prediction('better', 0.0, 1.5)} for scene in ALL_SCENES}),
    hc.Comparison('residual_lambda0', 'no_separation', {scene: {'PSNR-M': hc.Prediction('better', 0.0, 1.0)} for scene in ALL_SCENES}),
    # The separation pressure helps where reflections are strong (3D-FRONT-T, Wayve) and costs little on VSGD.
    hc.Comparison('residual_ramp', 'residual_lambda0', {
        'vsgd': {'PSNR-M': hc.Prediction('equal', -0.3, 0.3, margin=0.3)},
        'wayve': {'PSNR-M': hc.Prediction('better', 0.0, 0.7)},
        '3dfront': {'PSNR-M': hc.Prediction('better', 0.2, 1.4)},
    }),
)
GLASS_DROP = 0.10  # no_factorization: predicted loss of coverage or precision of the final glass planes

STATE = {'profile': 'laptop', 'root': hc.SHARED_ROOT}


def apply_profile(profile, root=None, data=None):
    """Set hypothesis_common's scenes, caps, schedule and folders for `profile`. Returns (root, schedule)."""
    settings = PROFILES[profile]
    if profile == 'laptop':
        root = Path(root) if root else hc.SHARED_ROOT
        if data:
            hc.SCENES = {s: (Path(data) / a / b, hc.SCENES[s][1]) for s, (a, b) in SCENE_FOLDERS.items()}
    else:
        if not root:
            raise SystemExit(f'--root is required with --profile {profile}')
        root = Path(root)
        data = Path(data) if data else hc.REPO.parent / 'vigor_gs_data'
        hc.SCENES = {s: (data / a / b, settings['resolutions'][s]) for s, (a, b) in SCENE_FOLDERS.items()}
        hc.CAPS = settings['caps']
        hc.SCENE_CAPS = settings['scene_caps']
        hc.CHECKPOINT_INTERVAL = settings['checkpoint_interval']
        hc.RENDER_VIDEO = settings['video']
        hc.TIME_MODEL = settings['time_model'] or hc.TIME_MODEL
        hc.OUTPUT = root.parent  # reports and locks next to the runs: <output>/runs, <output>/ablations_report.md
    global NAMES, VARIANTS
    if settings.get('variants') == 'main':
        NAMES, VARIANTS = MAIN_NAMES, MAIN_VARIANTS
    elif settings.get('joint'):
        NAMES, VARIANTS = JOINT_NAMES, JOINT_VARIANTS
    STATE.update(profile=profile, root=root, schedule=settings['schedule'], joint=bool(settings.get('joint')))
    return root, settings['schedule']


def method_of(scene, name='full'):
    """The test folder / results.json key that scores variant `name` (test/joint_<phase2> after a joint stage)."""
    return hc.method_name(VARIANTS[name], hc.scene_schedule(STATE['schedule'], scene))


def diagnosis_file(scene, name):
    method = method_of(scene, name)
    return STATE['root'] / scene / name / (f'glass_diagnosis_{method}.json' if method.startswith('joint_') else 'glass_diagnosis.json')


def report(scenes):
    root = STATE['root']
    rows = [row for comparison in COMPARISONS if comparison.a in NAMES and comparison.b in NAMES for scene in scenes
            for row in hc.compare(root, [scene], comparison, method_of(scene, comparison.a), method_of(scene, comparison.b))]

    glass_lines = ['| Scene | Variant | Planes | Coverage | Precision | Accepted | Verdict |', '|---|---|---|---|---|---|---|']
    glass = {}
    for scene in scenes:
        if 'no_factorization' not in NAMES:  # lab_main: no glass-plane prediction to check
            break
        records = {name: hc.glass_summary(hc.read_glass(root / scene / name)) or {} for name in ('full', 'no_factorization')}
        glass[scene] = records
        full, ablated = records['full'], records['no_factorization']
        if ablated.get('accepted') is False:
            decision = 'confirmed (planes rejected)'
        elif all(full.get(k) is not None and ablated.get(k) is not None for k in ('coverage', 'precision')):
            dropped = any(full[k] - ablated[k] >= GLASS_DROP for k in ('coverage', 'precision'))
            decision = 'confirmed' if dropped else 'refuted'
        else:
            decision = 'missing'
        for name, values in records.items():
            glass_lines.append(f'| {scene} | {name} | {hc._fmt(values.get("planes"))} | {hc._fmt(values.get("coverage"))} | {hc._fmt(values.get("precision"))} '
                               f'| {hc._fmt(values.get("accepted"))} | {"**" + decision + "**" if name == "no_factorization" else ""} |')

    alpha_lines = ['| Scene | Variant | Mean alpha on covered glass | Share above 0.3 | Coverage | Uncovered share of the glass error |', '|---|---|---|---|---|---|']
    alphas = {}
    for scene in scenes:
        for name in NAMES:
            if VARIANTS[name].phase1_only:  # no_separation: no glass planes, no alpha
                continue
            path = diagnosis_file(scene, name)
            values = json.loads(path.read_text()) if path.exists() else {}
            alphas[f'{scene}/{name}'] = values
            alpha_lines.append(f'| {scene} | {name} | {hc._fmt(values.get("alpha_mean"))} | {hc._fmt(values.get("alpha_above_0.3"))} '
                               f'| {hc._fmt(values.get("coverage"))} | {hc._fmt(values.get("uncovered_share"))} |')
    alpha_verdicts = []
    for scene in scenes:
        full, none = alphas.get(f'{scene}/full', {}).get('alpha_mean'), alphas.get(f'{scene}/no_reflection_field', {}).get('alpha_mean')
        if full is not None and none is not None:
            alpha_verdicts.append(f'- {scene}: mean alpha of no_reflection_field below full: **{"confirmed" if none < full else "refuted"}** '
                                  f'({none:.3f} vs {full:.3f})')

    cost_lines = ['| Scene | Variant | Phase I (h) | Phase II / alpha (h) | Joint (h) | Peak VRAM (MB) | Reflection Gaussians |',
                  '|---|---|---|---|---|---|---|']
    costs = {}
    for scene in scenes:
        for name in NAMES:
            model = root / scene / name
            spec = VARIANTS[name]
            first = hc.phase_cost(model, 'interface') if spec.source == name else None
            second = hc.phase_cost(model, 'alpha_only' if spec.alpha_only else 'reflection')
            joint = hc.phase_cost(model, 'joint') if spec.joint else None
            costs[f'{scene}/{name}'] = {'phase1': first, 'phase2': second, 'joint': joint}
            first, second, joint = first or {}, second or {}, joint or {}
            peak = max([v for v in (first.get('peak_vram_mb'), second.get('peak_vram_mb'), joint.get('peak_vram_mb')) if v is not None], default=None)
            hours = lambda cost: hc._fmt(cost['seconds'] / 3600 if cost.get('seconds') else None, 2)  # noqa: E731
            cost_lines.append(f'| {scene} | {name} | {hours(first)} | {hours(second)} | {hours(joint) if spec.joint else "—"} | {hc._fmt(peak, 0)} '
                              f'| {hc._fmt(second.get("points"))} |')
    status = hc.Status(root / 'status.json').data
    failures = [f'{scene}/{name}: {entry.get("error")}' for scene in scenes for name, entry in status.get(scene, {}).items()
                if entry.get('state') == 'failed' and name in NAMES]
    schedule = STATE['schedule']
    settings = '; '.join(f'{s} -r {hc.SCENES[s][1]}: Phase I {hc.scene_schedule(schedule, s)["phase1"]}, Phase II '
                         f'{hc.scene_schedule(schedule, s)["phase2"]}' for s in scenes)
    protocol = (f'joint stage of {hc.JOINT_FRACTION:g} x the Phase II iterations after Phase II for every variant (scored as '
                'test/joint_<Phase II>); no_joint is the Phase II model of full' if STATE.get('joint') else 'no joint stage')
    sections = [
        f'Profile `{STATE["profile"]}` ({settings}; {protocol}). A = full, B = the ablation.',
        '## Prediction check (test views)\n\n' + hc.comparison_table(rows) + '\n\n' + hc.VERDICT_RULE,
        f'## no_factorization: glass planes of the final Phase I (prediction: coverage or precision at least {GLASS_DROP:.2f} lower, '
        'or rejected)\n\n' + '\n'.join(glass_lines),
        '## Alpha on the glass (diagnose_glass.py)\n\n' + '\n'.join(alpha_lines) + ('\n\n' + '\n'.join(alpha_verdicts) if alpha_verdicts else ''),
        '## Means\n\n' + means_table(root, scenes),
        '## Cost (training.jsonl)\n\n' + '\n'.join(cost_lines),
        '## Failed runs\n\n' + ('\n'.join(f'- {f}' for f in failures) or 'None.'),
    ]
    hc.write_report(KEY, 'VIGOR-GS ablations', sections, {'profile': STATE['profile'], 'comparisons': rows, 'glass': glass,
                                                          'alpha': alphas, 'cost': costs, 'failures': failures})


def means_table(root, scenes, columns=('PSNR', 'SSIM', 'LPIPS', 'PSNR-M', 'SSIM-M', 'LPIPS-M', 'PSNR out-of-mask', 'FPS')):
    """hc.means_table with each variant's own test folder (joint_<phase2> or ours_<phase2>)."""
    lines = ['| Scene | Variant | Folder | ' + ' | '.join(columns) + ' |', '|' + '---|' * (len(columns) + 3)]
    for scene in scenes:
        for name in NAMES:
            method = method_of(scene, name)
            values = hc.result(root / scene / name, method) or {}
            lines.append(f'| {scene} | {name} | {method} | ' + ' | '.join(hc._fmt(values.get(c)) for c in columns) + ' |')
    return '\n'.join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--profile', choices=sorted(PROFILES), default='laptop')
    parser.add_argument('--root', default=None, help='folder of the runs (kaggle_t4: required)')
    parser.add_argument('--data', default=None, help='folder holding VSGD/0758, WayveScene101/scene_001, 3D-FRONT-T/scene_1')
    own, rest = parser.parse_known_args(argv)
    root, schedule = apply_profile(own.profile, own.root, own.data)
    hc.main(KEY, f'VIGOR-GS ablations ({own.profile})', root, schedule, VARIANTS, NAMES, report, argv=rest, default_scenes=ALL_SCENES)


if __name__ == '__main__':
    main()
