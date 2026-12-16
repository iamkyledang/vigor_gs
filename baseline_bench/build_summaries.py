"""
Rebuild baselines_summary.xlsx and summary.xlsx from the current baselines_summary.xlsx, the re-scored runs and the
FPS records of run_baseline_bench.sh.

    python build_summaries.py --current baselines_summary.xlsx --metrics <dir> --fps <dir> --out <dir>

metrics/<method>__<scene>.json  eval_masked_baselines.py output of a run re-scored at its training resolution
fps/<method>__<scene>.json      FPS record (fps_common.py / measure_fps_main.py) on the lab GPU
Every other value is kept from the current sheet. Methods: glint rt deformable spectromotion viet quan_dang;
scenes: vsgd wayve 3dfront.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import openpyxl
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

METHODS = {'GLINT': 'glint', 'RT-Splatting': 'rt', 'Deformable 3DGS': 'deformable', 'SpectroMotion': 'spectromotion',
           'vigor_gs_viet_huynh': 'viet', 'vigor_gs_quan_dang': 'quan_dang'}
SCENES = [  # id, title prefix in the current sheet, new section title
    ('vsgd', 'VSGD', 'VSGD 0758: each method at its training resolution (-r 1 = 1927x1080, -r 2 = 964x540)'),
    ('wayve', 'WayveScene101', 'WayveScene101 scene_001: each method at its training resolution (-r 1 = 3271x1224, -r 2 = 1636x612)'),
    ('3dfront', '3D-FRONT-T', '3D-FRONT-T scene_1: each method at its training resolution (-r 1 = 960x540, -r 2 = 480x270)'),
]
# training (= render = scored) resolution of every run (checked: cfg_args / config.json / GLINT dataset.resolution)
TRAINED = {
    ('glint', 'vsgd'): '1927x1080 (-r 1)', ('rt', 'vsgd'): '964x540 (-r 2)', ('deformable', 'vsgd'): '1927x1080 (-r 1)',
    ('spectromotion', 'vsgd'): '1927x1080 (-r 1)', ('viet', 'vsgd'): '964x540 (-r 2)', ('quan_dang', 'vsgd'): '1927x1080 (-r 1)',
    ('glint', 'wayve'): '1635x612 (ratio 0.5)', ('rt', 'wayve'): '1636x612 (-r 2)', ('deformable', 'wayve'): '3271x1224 (-r 1)',
    ('spectromotion', 'wayve'): '3271x1224 (-r 1)', ('viet', 'wayve'): '1636x612 (-r 2)', ('quan_dang', 'wayve'): '1636x612 (-r 2)',
    ('glint', '3dfront'): '480x270 (-r 2)', ('rt', '3dfront'): '960x540 (-r 1)', ('deformable', '3dfront'): '960x540 (-r 1)',
    ('spectromotion', '3dfront'): '960x540 (-r 1)', ('viet', '3dfront'): '960x540 (-r 1)', ('quan_dang', '3dfront'): '960x540 (-r 1)',
}
# (header, evaluator key, higher is better, number format); FPS has key None
COLUMNS = [('SSIM ↑', 'SSIM', True, '0.0000'), ('PSNR ↑', 'PSNR', True, '0.00'), ('LPIPS ↓', 'LPIPS', False, '0.0000'),
           ('FPS ↑', None, True, '0.00'), ('SSIM-M ↑', 'Masked SSIM', True, '0.0000'),
           ('PSNR-M ↑', 'PSNR in-mask', True, '0.00'), ('LPIPS-M ↓', 'Masked LPIPS', False, '0.0000')]
DECIMALS = {'0.0000': 4, '0.00': 2}
OLD_HEADERS = ['SSIM ↑', 'PSNR ↑', 'LPIPS ↓', 'FPS ↑', 'SSIM-M ↑', 'PSNR-M ↑', 'LPIPS-M ↓']
SOURCES = {
    'glint': {'vsgd': 'DACN_HK261/results/GLINT/results/glint/vsgd/0758 (eval/8cd8a52c2acdb9f3/pred); FPS: lab /user-data/glint_results/results/glint/vsgd/0758/checkpoints/latest.pt',
              'wayve': 'DACN_HK261/results/GLINT/results/glint_r2/wayvescene101/scene_001 (eval/fc3e33e387871463/pred); FPS: lab /user-data/glint_results_r2/results/glint/wayvescene101/scene_001/checkpoints/latest.pt',
              '3dfront': 'lab /user-data/glint_results/results/glint/3d-front-t/scene_1 (eval/8710347bb4274570/pred, checkpoints/latest.pt; Drive holds up to step_058000)'},
    'rt': {'vsgd': 'DACN_HK261/results/RT-Splatting/vsgd/test/ours_61000', 'wayve': 'DACN_HK261/results/RT-Splatting/wayve/test/ours_61000',
           '3dfront': 'DACN_HK261/results/RT-Splatting/3DFRONT/test/ours_61000'},
    'deformable': {'vsgd': 'DACN_HK261/results/Deformable-3D-Gaussians/output/vsgd/0758/test/ours_40000',
                   'wayve': 'DACN_HK261/results/Deformable-3D-Gaussians/output/wayvescene101/scene_001/test/ours_40000',
                   '3dfront': 'DACN_HK261/results/Deformable-3D-Gaussians/output/3d-front-t/scene_1/test/ours_40000'},
    'spectromotion': {'vsgd': 'DACN_HK261/results/SpectroMotion/output/vsgd/0758/test/ours_40000',
                      'wayve': 'DACN_HK261/results/SpectroMotion/output/wayvescene101/scene_001/test/ours_40000',
                      '3dfront': 'DACN_HK261/results/SpectroMotion/output/3d-front-t/scene_1/test/ours_40000'},
    'viet': {'vsgd': 'DACN_HK261/framework_run/vigor_gs_runs/VSGD_0758/full/test/ours_30000',
             'wayve': 'DACN_HK261/framework_run/vigor_gs_runs/WayveScene101_scene_001_dai/full/test/ours_30000',
             '3dfront': 'DACN_HK261/framework_run/vigor_gs_runs/3D-FRONT-T_scene_1_dai/full/test/ours_30000'},
    'quan_dang': {'vsgd': 'DACN_HK261/results/vigor_gs/output/vsgd_0758_r1_v2/test/ours_30000',
                  'wayve': 'DACN_HK261/results/vigor_gs/output/wayvescene101_scene_001_r2_v2/test/ours_30000',
                  '3dfront': 'DACN_HK261/results/vigor_gs/output/3dfrontt_scene_1_r1_v2/test/ours_30000'},
}
NAMES = {v: k for k, v in METHODS.items()}

header_fill = PatternFill('solid', fgColor='DDE4EE')
section_fill = PatternFill('solid', fgColor='F2F2F2')
thin_bottom = Border(bottom=Side(style='thin'))
center = Alignment(horizontal='center')


def read_current(path):
    """{(method id, scene id): [7 values]} from the current Baselines sheet (columns by header name)."""
    ws = openpyxl.load_workbook(path)['Baselines']
    headers = [c.value for c in ws[1]]
    index = {h: headers.index(h) + 1 for h in OLD_HEADERS if h in headers}
    values, scene = {}, None
    for r in range(2, ws.max_row + 1):
        first = ws.cell(r, 1).value
        if first is None:
            break
        prefix = next((sid for sid, p, _ in SCENES if str(first).startswith(p)), None)
        if prefix and ws.cell(r, 2).value is None and first not in METHODS:
            scene = prefix
            continue
        if first in METHODS and scene:
            values[(METHODS[first], scene)] = [ws.cell(r, index[h]).value if h in index else None for h in OLD_HEADERS]
    return values


def load_dir(folder):
    out = {}
    for path in Path(folder).glob('*__*.json'):
        method, scene = path.stem.split('__')
        out[(method, scene)] = json.loads(path.read_text())
    return out


def fps_comment(record):
    passes = ', '.join(f'{v:.2f}' for v in record.get('fps_per_pass', []))
    busy = (record.get('gpu_before') or {}).get('utilization_percent')
    return (f'Mean of {record.get("timed_passes", 3)} timed passes ({passes}) after {record.get("warmup_passes", 1)} warm-up pass, '
            f'{record["size"][0]}x{record["size"][1]}, {record["frames"]} test views, {record["gpu"]}; measured {record["measured"]}'
            + (f'; GPU utilization before: {busy:.0f} %' if busy is not None else ''))


def write_table(ws, rows_by_scene, with_method=True):
    headers = (['Method', 'Resolution'] if with_method else ['Scene', 'Resolution']) + [h for h, *_ in COLUMNS]
    ws.append(headers)
    for c in ws[1]:
        c.font, c.fill, c.border = Font(bold=True), header_fill, thin_bottom
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[1].height = 30
    width = len(headers)
    for title, rows in rows_by_scene:
        if with_method:
            ws.append([title])
            r = ws.max_row
            ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=width)
            ws.cell(r, 1).font, ws.cell(r, 1).fill = Font(bold=True, italic=True), section_fill
        best = []
        for j, (_, _, higher, fmt) in enumerate(COLUMNS):
            column = [round(row['values'][j], DECIMALS[fmt]) for row in rows if row['values'][j] is not None]
            best.append((max if higher else min)(column) if column else None)
        for row in rows:
            ws.append([row['name'], row['resolution']] + row['values'])
            r = ws.max_row
            ws.cell(r, 2).alignment = center
            for j, (_, _, _, fmt) in enumerate(COLUMNS):
                cell = ws.cell(r, 3 + j)
                cell.number_format, cell.alignment = fmt, center
                if with_method and row['values'][j] is not None and round(row['values'][j], DECIMALS[fmt]) == best[j]:
                    cell.font = Font(bold=True)
            if row['fps_comment']:
                comment = Comment(row['fps_comment'], 'run_baseline_bench')
                comment.width, comment.height = 160, 90
                ws.cell(r, 6).comment = comment
    ws.column_dimensions['A'].width = 24 if with_method else 26
    ws.column_dimensions['B'].width = 18
    for j in range(3, width + 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = 12
    ws.freeze_panes = 'C2'


def main():
    cli = ArgumentParser()
    cli.add_argument('--current', required=True)
    cli.add_argument('--metrics', required=True)
    cli.add_argument('--fps', required=True)
    cli.add_argument('--out', required=True)
    opts = cli.parse_args()

    current = read_current(opts.current)
    rescored, fps = load_dir(opts.metrics), load_dir(opts.fps)
    gpus = sorted({r['gpu'] for r in fps.values()})
    missing_fps, kept = [], []

    rows_by_scene, ours = [], []
    for sid, _, title in SCENES:
        rows = []
        for name, mid in METHODS.items():
            values = list(current.get((mid, sid)) or [None] * 7)
            if (mid, sid) in rescored:
                mean = rescored[(mid, sid)]['mean']
                for j, (_, key, _, _) in enumerate(COLUMNS):
                    if key:
                        values[j] = mean[key]
            record = fps.get((mid, sid))
            values[3] = record['fps'] if record else None
            if not record:
                missing_fps.append(f'{name} / {sid}')
            if (mid, sid) not in current and (mid, sid) not in rescored:
                kept.append(f'{name} / {sid}: no metrics')
            resolution = TRAINED[(mid, sid)]
            if (mid, sid) in rescored:  # the size it was actually scored at
                w, h = rescored[(mid, sid)]['eval_size']
                if not resolution.startswith(f'{w}x{h} '):
                    resolution = f'{w}x{h} (-r {rescored[(mid, sid)]["resolution"]})'
            row = {'name': name, 'resolution': resolution, 'values': values,
                   'fps_comment': fps_comment(record) if record else 'FPS not measured on the lab GPU (see run_baseline_bench.sh logs/)'}
            rows.append(row)
            if mid == 'quan_dang':
                ours.append((title.split(':')[0], [{**row, 'name': title.split(':')[0]}]))
        rows_by_scene.append((title, rows))

    gpu = gpus[0] if len(gpus) == 1 else ' / '.join(gpus) or 'the lab GPU'
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Baselines'
    write_table(ws, rows_by_scene)
    ws.append([])
    notes = [
        'Bold = best in the scene (ties at the shown precision all bold). ↑ higher is better, ↓ lower is better. Hover FPS cells for the timed passes.',
        'Every method is scored at its own training resolution (= the resolution it renders at), against the reference images '
        'rebuilt at that size; methods of one scene can therefore be scored at different sizes (see Resolution).',
        f'FPS: every row measured on one GPU ({gpu}), at the method\'s training resolution, with its own render code (see Protocol).',
        'GLINT / WayveScene101: trained at ratio 0.5 of 3271x1224 = 1635x612 (GLINT rounds down; -r 2 would be 1636x612) and scored at 1635x612.',
        'vigor_gs_quan_dang: VIGOR-GS Revision 2 (hybrid interface, plane sweep, mirrored-field raster, joint stage), test/ours_30000 '
        '(the composite after the joint stage).',
    ]
    if missing_fps:
        notes.append('FPS missing (measurement failed): ' + ', '.join(missing_fps))
    for note in notes:
        ws.append([note])

    proto = wb.create_sheet('Protocol')
    rows = [
        ('image_metrics', 'eval_masked_baselines.py (vigor_gs_quan_dang commit 30ad2c4): PSNR/SSIM/LPIPS(VGG) on the full image; '
                          'PSNR-M = PSNR over the glass-mask pixels only; SSIM-M / LPIPS-M on mask-multiplied images; views without glass '
                          'excluded from -M means (none here).'),
        ('reference', 'GT and glass masks rebuilt from vigor_gs_data/<scene>/colmap (split.json test frames) with the VIGOR-GS loader '
                      '(cv2 INTER_AREA, mask area > 0.5) at each method\'s training resolution (-r of the run); renders matched to test '
                      'frames by thumbnail. A run is scored at exactly the size it was trained and rendered at (GLINT / Wayve: 1635x612, --size).'),
        ('fps', f'One GPU for every method ({gpu}), measured by run_baseline_bench.sh: each method\'s own code and final checkpoint, '
                'its test views at its training resolution; 1 warm-up pass + 3 timed passes, CUDA events around the per-view render '
                'call (deformation networks, rasterization / ray tracing, composition included; moving the view to the GPU, saving and '
                'metrics excluded); FPS = 1000 / mean ms. Measured only on an idle GPU.'),
        ('fps_code', 'Deformable 3DGS: deform.step + render (fps_deformable.py); SpectroMotion: deform.step, normals / reflection '
                     'directions, deform_env.step, render (fps_spectromotion.py); RT-Splatting: render of the static field '
                     '(fps_viet.py --kind rt, the code it was trained with); vigor_gs_viet_huynh: render_direct + render_composite '
                     '(fps_viet.py --kind vigor); GLINT: render_glint_transport with the OptiX tracer (fps_glint.py); vigor_gs_quan_dang: '
                     'render.py\'s test pass (measure_fps_main.py).'),
        ('previous', 'Before this version: VSGD and Wayve scored at -r 2 for every method (full-resolution renders shrunk), GLINT '
                     '3D-FRONT-T upsampled to 960x540, and the baselines\' FPS from an RTX 3060 Laptop GPU; that file is kept under '
                     'results/vigor_gs/output/previous_summaries/.'),
        (None, None),
        ('source', 'Drive path of each scored run'),
    ]
    for key, text in rows:
        proto.append([key, text])
        if key:
            proto.cell(proto.max_row, 1).font = Font(bold=True)
    scene_names = {'vsgd': 'VSGD_0758', 'wayve': 'WayveScene101_scene_001', '3dfront': '3D-FRONT-T_scene_1'}
    for name, mid in METHODS.items():
        for sid in ('vsgd', 'wayve', '3dfront'):
            proto.append([f'{name} / {scene_names[sid]}', SOURCES[mid][sid]])
    for r in range(1, proto.max_row + 1):
        proto.cell(r, 1).alignment = Alignment(vertical='top')
        proto.cell(r, 2).alignment = Alignment(wrap_text=True, vertical='top')
    proto.column_dimensions['A'].width = 18
    proto.column_dimensions['B'].width = 120

    out = Path(opts.out)
    out.mkdir(parents=True, exist_ok=True)
    wb.save(out / 'baselines_summary.xlsx')

    sb = openpyxl.Workbook()
    ss = sb.active
    ss.title = 'vigor_gs_quan_dang'
    write_table(ss, ours, with_method=False)
    ss.append([])
    for note in ['vigor_gs_quan_dang (VIGOR-GS Revision 2), test/ours_30000: the composite after the joint stage, scored with '
                 'eval_masked_baselines.py at the resolution it was trained at (the baselines_summary.xlsx protocol). '
                 '↑ higher is better, ↓ lower is better.',
                 '-M = glass region: PSNR-M over the glass-mask pixels only; SSIM-M / LPIPS-M on mask-multiplied images.',
                 f'FPS: {gpu}, render.py\'s test pass (measure_fps_main.py), 1 warm-up + 3 timed passes. Hover FPS cells for the passes.']:
        ss.append([note])
    sb.save(out / 'summary.xlsx')

    print(f'[report] written {out / "baselines_summary.xlsx"}, {out / "summary.xlsx"}')
    for title, rows in rows_by_scene:
        print(f'  {title}')
        for row in rows:
            v = row['values']
            fmt = lambda x, d: '—' if x is None else f'{x:.{d}f}'
            print(f'    {row["name"]:<20} {row["resolution"]:<18} PSNR {fmt(v[1], 2):>6}  PSNR-M {fmt(v[5], 2):>6}  '
                  f'SSIM {fmt(v[0], 4)}  LPIPS {fmt(v[2], 4)}  FPS {fmt(v[3], 2):>6}')
    if missing_fps:
        print('[report] FPS missing: ' + ', '.join(missing_fps))
    if kept:
        print('[report] ' + '; '.join(kept))


if __name__ == '__main__':
    main()
