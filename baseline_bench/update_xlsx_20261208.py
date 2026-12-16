"""
Update baselines_summary.xlsx (2026-12-08) from the published Drive folders baselines_summary/<Method>/<Scene>/
(metrics.json, fps.json), first scene of each dataset:

    python update_xlsx_20261208.py --current baselines_summary.xlsx --tree <copy of the metrics.json / fps.json tree> --out new.xlsx

  - every row of a method with a folder takes its values and FPS from that folder; for the rows already in the sheet the
    values must agree with the folder at the shown precision (consistency check), except the rows filled here:
    GLINT / WayveScene101 (was "-" while retraining) and the FPS cells of the 2026-12 reruns (were empty);
  - new rows: 4DGS, TR-Gaussians, EnvGS (after SpectroMotion);
  - vigor_gs_quan_dang v2 rows (no folder) stay as they are;
  - notes and the Protocol sheet are updated; bold (best per scene and column) is recomputed.
Starts from the current sheet, as update_reruns_xlsx.py does (rows added by hand and FPS hover notes stay).
"""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import openpyxl  # noqa: E402
from openpyxl.styles import Alignment, Font  # noqa: E402

from update_reruns_xlsx import FORMATS, HEADERS, KEYS, read_sheet, same, write_sheet  # noqa: E402

SCENES = {'VSGD': 'VSGD_0758', 'WayveScene101': 'WayveScene101_scene_001', '3D-FRONT-T': '3D-FRONT-T_scene_1'}
ORDER = ['GLINT', 'RT-Splatting', 'Deformable 3DGS', 'SpectroMotion', '4DGS', 'TR-Gaussians', 'EnvGS']
NEW = {'4DGS', 'TR-Gaussians', 'EnvGS'}
FOLDER = {'vigor_gs_quan_dang': 'vigor_gs_quan_dang', **{m: m for m in ORDER}}
RATIO_METHODS = {'GLINT', 'EnvGS'}  # resolution given as a ratio (int(W * 0.5) = 1635 on WayveScene101)
DRIVE = 'DACN_HK261/results/baselines_summary'
BACKUP = '20261208_before_fps_new_baselines'
SCENE_FLAGS = {  # per-scene settings of the lab runs (user decisions 2026-12-07)
    ('4DGS', 'WayveScene101_scene_001'): '; --no_ds (the paper config diverged to NaN on this scene)',
    ('TR-Gaussians', '3D-FRONT-T_scene_1'): '; --skip_complete_mask_filter (the complete-mask filter removed every glass point)',
}
SOURCES = {
    '4DGS': ('{d}/4DGS/_runs/{s} (finetest_render at iteration 14000; renders scored: {d}/4DGS/{s}/renders)',
             '4DGaussians (hustvl, CVPR 2024), the paper\'s monocular real-scene config arguments/hypernerf/default.py '
             '(3k coarse + 14k fine iterations), lab GPU 2026-12-07'),
    'TR-Gaussians': ('{d}/TR-Gaussians/_runs/{s} (test/ours_30000)',
                     'TR-Gaussians (TVCG 2026), the paper\'s RTR single-glass setting (scripts/run_rtr.sh), 30k, lab GPU '
                     '2026-12-07'),
    'EnvGS': ('{d}/EnvGS/_runs/{s} (trained_model/latest.pt, configs/)',
              'EnvGS (zju3dv, CVPR 2025), the authors\' configs/exps/envgs/envgs/envgs_audi.yaml (60k, StableNormal normals, '
              'OptiX), lab GPU 2026-12-08'),
}


def fps_comment(r):
    passes = ', '.join(f'{v:.2f}' for v in r['fps_per_pass'])
    before = r.get('gpu_before') or {}
    util = f'; GPU utilization before: {before["utilization_percent"]:.0f} %' if 'utilization_percent' in before else ''
    return (f'Mean of {r["timed_passes"]} timed passes ({passes}) after {r["warmup_passes"]} warm-up pass, '
            f'{r["size"][0]}x{r["size"][1]}, {r["frames"]} test views, {r["gpu"]}; measured {r["measured"]}{util}')


def resolution(method, record):
    w, h = record['eval_size']
    if method in RATIO_METHODS and int(record['resolution']) == 2:
        return f'{w}x{h} (ratio 0.5)'
    return f'{w}x{h} (-r {int(record["resolution"])})'


def main():
    cli = ArgumentParser()
    cli.add_argument('--current', required=True)
    cli.add_argument('--tree', required=True, type=Path)
    cli.add_argument('--out', required=True)
    cli.add_argument('--v2-fps', type=Path, default=None,
                     help='folder with <Scene>.json: fps_vigor_v2.py records of the vigor_gs_quan_dang v2 rows')
    cli.add_argument('--backup', default=BACKUP, help='previous_summaries/<name> that holds the sheet before this one')
    opts = cli.parse_args()
    v2 = {}
    if opts.v2_fps:
        v2 = {s: json.loads((opts.v2_fps / f'{s}.json').read_text()) for s in SCENES.values() if (opts.v2_fps / f'{s}.json').is_file()}

    wb = openpyxl.load_workbook(opts.current)
    sections, notes = read_sheet(wb['Baselines'])
    problems, report = [], []

    def load(method, scene, name):
        p = opts.tree / FOLDER[method] / scene / name
        return json.loads(p.read_text()) if p.is_file() else None

    new_sections = []
    for title, rows in sections:
        scene = next(v for k, v in SCENES.items() if title.startswith(k))
        by_name = {row['name']: row for row in rows}
        out_rows = []
        names = [n for n in ORDER if n in by_name or n in NEW] + [row['name'] for row in rows if row['name'] not in ORDER]
        for name in names:
            row = by_name.get(name)
            if name not in FOLDER:  # e.g. vigor_gs_quan_dang v2: kept as is, except its FPS when measured here
                if name == 'vigor_gs_quan_dang v2' and scene in v2:
                    r = v2[scene]
                    if not str(row['resolution']).startswith(f'{r["size"][0]}x{r["size"][1]} '):
                        problems.append(f'{name} / {scene}: FPS measured at {r["size"]}, sheet resolution {row["resolution"]}')
                    old = row['values'][3]
                    row = {**row, 'values': row['values'][:3] + [r['fps']] + row['values'][4:], 'author': 'bench_20261208',
                           'comment': fps_comment(r) + '; the joint-stage composite scored as test/joint_30000 '
                                      '(measure_fps_main.py\'s frames, fps_vigor_v2.py)'}
                    report.append(f'v2 fps {name:<16} {scene:<24} {r["fps"]:.2f} (was {"empty" if old is None else f"{old:.2f}"})')
                out_rows.append(row)
                continue
            metrics, fps = load(name, scene, 'metrics.json'), load(name, scene, 'fps.json')
            if metrics is None:
                problems.append(f'{name} / {scene}: no metrics.json in the tree')
                if row:
                    out_rows.append(row)
                continue
            if fps is not None and tuple(fps['size']) != tuple(metrics['eval_size']):
                problems.append(f'{name} / {scene}: FPS measured at {fps["size"]}, scored at {metrics["eval_size"]}')
            values = [metrics['mean'][k] if k else (fps['fps'] if fps else None) for k in KEYS]
            res = resolution(name, metrics)
            new = {'name': name, 'resolution': res, 'values': values, 'author': 'bench_20261208',
                   'comment': fps_comment(fps) if fps else None}
            if row is None:
                report.append(f'new    {name:<16} {scene:<24} {res:<20} PSNR {values[1]:.2f} PSNR-M {values[5]:.2f} '
                              f'SSIM {values[0]:.4f} LPIPS {values[2]:.4f} FPS {values[3] if values[3] is None else round(values[3], 2)}')
            elif row['values'][0] == '-':
                report.append(f'filled {name:<16} {scene:<24} {res:<20} PSNR {values[1]:.2f} PSNR-M {values[5]:.2f} '
                              f'SSIM {values[0]:.4f} LPIPS {values[2]:.4f} FPS {values[3] if values[3] is None else round(values[3], 2)}')
            else:
                if str(row['resolution']) != res:
                    problems.append(f'{name} / {scene}: sheet resolution {row["resolution"]}, folder {res}')
                diffs = [f'{HEADERS[j]} {row["values"][j]} vs {values[j]}' for j in range(7)
                         if (KEYS[j] or row['values'][j] is not None) and not same(row['values'][j], values[j], FORMATS[j])]
                if row['values'][3] is None and values[3] is not None:
                    diffs = [d for d in diffs if not d.startswith('FPS')]
                    report.append(f'fps    {name:<16} {scene:<24} {values[3]:.2f} (was empty)')
                if diffs:
                    problems.append(f'{name} / {scene} differs from its folder: ' + '; '.join(diffs))
                if row['values'][3] is not None and fps is None:  # keep the sheet's FPS and its note
                    new['values'][3], new['comment'], new['author'] = row['values'][3], row['comment'], row['author']
                if row['values'][3] is not None and fps is not None:
                    new['comment'], new['author'] = row['comment'], row['author']
            if fps is None and new['comment'] is None:
                problems.append(f'{name} / {scene}: no FPS')
            out_rows.append(new)
        new_sections.append((title, out_rows))
    if problems:
        print('NOT WRITTEN:\n  ' + '\n  '.join(problems))
        return 1

    drop = ('Reruns (2026-12-06)', 'GLINT / WayveScene101: "-"', '4DGS, TR-Gaussians, EnvGS:', 'FPS measured on 2026-12-08')
    notes = [n for n in notes if not n.startswith(drop)]
    if len(v2) == len(SCENES):
        notes = [n.replace('FPS: one render pass of the run (hover the cells); 3D-FRONT-T left empty because it was rendered '
                           'on an NVIDIA L4.', 'FPS: measured on the lab GPU on 2026-12-08 with the same protocol as the other '
                           'rows (1 warm-up + 3 timed passes of the joint-stage composite, measure_fps_main.py\'s frames).')
                 for n in notes]
    notes += [
        'Reruns (2026-12-06), so that every method runs at the same per-dataset resolution (VSGD -r 1, WayveScene101 -r 2, '
        '3D-FRONT-T -r 1), each with its own code, defaults and iteration count: GLINT / VSGD (-r 1, spatial_scale 6.810), '
        'GLINT / WayveScene101 (ratio 0.5, spatial_scale 30.898, finished 2026-12-07), RT-Splatting / VSGD (-r 1), '
        'Deformable 3DGS and SpectroMotion / WayveScene101 (-r 2), GLINT / 3D-FRONT-T (-r 1). Scored on the lab GPU with the '
        'same evaluator and reference as the other rows; their FPS measured on 2026-12-08 with the same protocol.',
        '4DGS, TR-Gaussians, EnvGS: added 2026-12-08, trained on the lab GPU at the same per-dataset resolution, each with '
        'its authors\' settings (see Protocol), scored with the same evaluator. EnvGS / WayveScene101 renders at ratio 0.5 '
        '(1635x612, like GLINT).',
        'FPS measured on 2026-12-08 (the 2026-12 reruns, the three new methods' + (' and vigor_gs_quan_dang v2' if v2 else '')
        + ') on the same GPU slice as the rows of '
        '2026-11-29: a control measurement of Deformable 3DGS / VSGD on 2026-12-08 gave 35.22 FPS vs 34.79 (+1.2 %).',
    ]
    out_wb = openpyxl.Workbook()
    write_sheet(out_wb.active, new_sections, notes)
    out_wb.active.title = 'Baselines'

    proto_old, proto = wb['Protocol'], out_wb.create_sheet('Protocol')
    sources = {f'GLINT / WayveScene101_scene_001': (
        f'{DRIVE}/reruns/runs/GLINT/WayveScene101_scene_001_r2_scale30.9/wayvescene101/scene_001 (eval/0103347c4525c035/pred, '
        'step 60000); trained: GLINT ratio 0.5, spatial_scale 30.898 (the scene\'s 3DGS camera extent), 60k, lab GPU')}
    for m, (src, how) in SOURCES.items():
        for s in SCENES.values():
            sources[f'{m} / {s}'] = src.format(d=DRIVE, s=s) + f'; trained: {how}' + SCENE_FLAGS.get((m, s), '')
    rows = [[proto_old.cell(r, 1).value, proto_old.cell(r, 2).value] for r in range(1, proto_old.max_row + 1)]
    out = []
    for key, text in rows:
        if key and ' / ' in str(key) and str(key).split(' / ')[0] in NEW:
            continue  # re-inserted after SpectroMotion below (a sheet written by this script already has them)
        if key in sources:
            text = sources.pop(key)
        if key == 'fps' and v2 and 'vigor_gs_quan_dang v2' not in text:
            text = text.replace('4DGS, TR-Gaussians, EnvGS):', '4DGS, TR-Gaussians, EnvGS, vigor_gs_quan_dang v2):')
        if key == 'fps_code' and v2 and 'fps_vigor_v2' not in text:
            text = text.rstrip('.') + ('; vigor_gs_quan_dang v2: the joint-stage composite of measure_fps_main.py '
                                       '(fps_vigor_v2.py, run with the code the v2 runs were trained with).')
        if key == 'fps' and 'bench_20261208.sh' not in text:
            text = text.replace('measured by run_baseline_bench.sh:', 'measured by run_baseline_bench.sh (2026-11-29) and '
                                'bench_20261208.sh (2026-12-08: the 2026-12 reruns, 4DGS, TR-Gaussians, EnvGS):')
        if key == 'fps_code' and 'EnvGS' not in text:
            text = text.rstrip('.') + ('; 4DGS: render with the deformation field (fps_4dgs.py, render.py\'s per-view call, --no_ds on '
                     'WayveScene101 as trained); TR-Gaussians: render_2_gs with the glass Gaussians and reflection plane '
                     '(fps_trgs.py, evaluate.py\'s per-view call, max_mirror 1); EnvGS: the EasyVolcap model forward of '
                     'evc-test (fps_envgs.py: Gaussians, environment Gaussians, OptiX ray tracing, composition).')
        if key == 'previous' and '2026-12-08: GLINT' not in text:
            text += (' 2026-12-08: GLINT / WayveScene101 filled in (was "-" while retraining), FPS of the reruns measured, '
                     f'4DGS / TR-Gaussians / EnvGS added; the sheet before is in previous_summaries/{BACKUP}/.')
        if key == 'previous' and v2 and 'v2 FPS' not in text:
            text += (' 2026-12-08: vigor_gs_quan_dang v2 FPS measured with the protocol (was one render pass; 3D-FRONT-T '
                     f'was empty, rendered on an L4); the sheet before is in previous_summaries/{opts.backup}/.')
        out.append([key, text])
        if key == 'SpectroMotion / 3D-FRONT-T_scene_1':  # new methods' sources after the baselines already listed
            for k in [k for k in list(sources) if k.split(' / ')[0] in NEW]:
                out.append([k, sources.pop(k)])
    for k, v in sources.items():
        out.append([k, v])
    for key, text in out:
        proto.append([key, text])
        if key:
            proto.cell(proto.max_row, 1).font = Font(bold=True)
    for r in range(1, proto.max_row + 1):
        proto.cell(r, 1).alignment = Alignment(vertical='top')
        proto.cell(r, 2).alignment = Alignment(wrap_text=True, vertical='top')
    proto.column_dimensions['A'].width = 18
    proto.column_dimensions['B'].width = 120

    Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
    out_wb.save(opts.out)
    print('\n'.join(report))
    print(f'written {opts.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
