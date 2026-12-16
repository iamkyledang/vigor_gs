"""
Update baselines_summary.xlsx with the baseline reruns (2026-12-06): every method at the per-dataset resolution of the
fair protocol (VSGD -r 1, WayveScene101 -r 2, 3D-FRONT-T -r 1), scored with eval_masked_baselines.py on the lab GPU.

    python update_reruns_xlsx.py --current baselines_summary.xlsx --metrics <rescore metrics dir> --out new.xlsx

Starts from the current sheet (so rows added by hand, e.g. vigor_gs_quan_dang v2, and the FPS hover notes stay):
  - the rerun rows get the rescored values and their training resolution; their FPS is left empty (not measured yet:
    the lab GPU is busy, and FPS is only measured on an idle GPU);
  - GLINT / WayveScene101 (retraining at -r 2 with spatial_scale 30.898) is shown as '-';
  - vigor_gs_viet_huynh is removed (dropped from the baseline table on 2026-12-01);
  - check rows (scored again on the lab only to confirm the table) must agree with the sheet at its shown precision;
  - bold (best per scene and column) is recomputed; the Protocol sheet's sources are updated.
build_summaries.py is not used: it rebuilds from METHODS and would drop the v2 rows.
"""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'vendor'))
import openpyxl  # noqa: E402
from openpyxl.comments import Comment  # noqa: E402
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side  # noqa: E402

HEADERS = ['SSIM ↑', 'PSNR ↑', 'LPIPS ↓', 'FPS ↑', 'SSIM-M ↑', 'PSNR-M ↑', 'LPIPS-M ↓']
KEYS = ['SSIM', 'PSNR', 'LPIPS', None, 'Masked SSIM', 'PSNR in-mask', 'Masked LPIPS']
HIGHER = [True, True, False, True, True, True, False]
FORMATS = ['0.0000', '0.00', '0.0000', '0.00', '0.0000', '0.00', '0.0000']
DECIMALS = {'0.0000': 4, '0.00': 2}
SCENES = {'VSGD': 'vsgd', 'WayveScene101': 'wayve', '3D-FRONT-T': '3dfront'}
SCENE_DIRS = {'vsgd': 'VSGD_0758', 'wayve': 'WayveScene101_scene_001', '3dfront': '3D-FRONT-T_scene_1'}
DROPPED = {'vigor_gs_viet_huynh'}
ROW_IDS = {'GLINT': 'glint', 'RT-Splatting': 'rt', 'Deformable 3DGS': 'deformable', 'SpectroMotion': 'spectromotion',
           'vigor_gs_quan_dang': 'quan_dang', 'vigor_gs_quan_dang v2': 'quan_dang_v2'}
RR = 'DACN_HK261/results/baselines_summary/reruns/runs'
RERUNS = {  # (method, scene): (resolution label, Drive source of the scored renders, how it was trained)
    ('glint', 'vsgd'): ('1927x1080 (-r 1)', f'{RR}/GLINT/VSGD_0758_r1_scale6.81/vsgd/0758 (eval/d49c8bdab870d27c/pred, step 60000)',
                        'GLINT -r 1 (ratio 1.0), spatial_scale 6.810 (the scene\'s 3DGS camera extent), 60k, Modal'),
    ('rt', 'vsgd'): ('1927x1080 (-r 1)', f'{RR}/RT-Splatting/VSGD_0758_r1/test/ours_61000',
                     'RT-Splatting -r 1 (viet\'s RT code, train_resumable.py), 61k, Modal'),
    ('deformable', 'wayve'): ('1636x612 (-r 2)', f'{RR}/Deformable 3DGS/WayveScene101_scene_001_r2/scene_001/test/ours_40000',
                              'Deformable 3DGS -r 2, 40k, RTX 3060 Laptop'),
    ('spectromotion', 'wayve'): ('1636x612 (-r 2)', f'{RR}/SpectroMotion/WayveScene101_scene_001_r2/wayvescene101/scene_001/test/ours_40000',
                                 'SpectroMotion -r 2, 40k, Kaggle T4 / Modal L4'),
    ('glint', '3dfront'): ('960x540 (-r 1)', f'{RR}/GLINT/3D-FRONT-T_scene_1_r1/3d-front-t/scene_1 (eval/da30955e72123e90/pred, step 60000)',
                           'GLINT -r 1 (ratio 1.0), the authors\' scene YAML (spatial_scale 4.27, perceptual loss from 45k), 60k, Kaggle T4 / Modal L4'),
}
PENDING = {('glint', 'wayve'): ('1635x612 (ratio 0.5)', f'{RR}/GLINT/WayveScene101_scene_001_r2_scale30.9 (training on the lab GPU)')}
FPS_EMPTY_NOTE = ('FPS not measured yet: retrained run (2026-12). FPS is measured only on an idle GPU, and the lab GPU is '
                  'training GLINT WayveScene101; left empty until it is measured with the same protocol.')

header_fill = PatternFill('solid', fgColor='DDE4EE')
section_fill = PatternFill('solid', fgColor='F2F2F2')
thin_bottom = Border(bottom=Side(style='thin'))
center = Alignment(horizontal='center')


def read_sheet(ws):
    """Sections [(title, [row dict])] and the note lines after the table."""
    headers = [c.value for c in ws[1]]
    assert headers[:2] == ['Method', 'Resolution'] and headers[2:9] == HEADERS, headers
    sections, notes, r = [], [], 2
    while r <= ws.max_row:
        first = ws.cell(r, 1).value
        if first is None:
            r += 1
            break
        if ws.cell(r, 2).value is None and any(str(first).startswith(p) for p in SCENES):
            sections.append((first, []))
        else:
            fps_cell = ws.cell(r, 6)
            sections[-1][1].append({'name': first, 'resolution': ws.cell(r, 2).value,
                                    'values': [ws.cell(r, 3 + j).value for j in range(7)],
                                    'comment': fps_cell.comment.text if fps_cell.comment else None,
                                    'author': fps_cell.comment.author if fps_cell.comment else 'run_baseline_bench'})
        r += 1
    for rr in range(r, ws.max_row + 1):
        if ws.cell(rr, 1).value is not None:
            notes.append(ws.cell(rr, 1).value)
    return sections, notes


def same(a, b, fmt):
    return a is not None and b is not None and round(a, DECIMALS[fmt]) == round(b, DECIMALS[fmt])


def write_sheet(ws, sections, notes):
    ws.append(['Method', 'Resolution'] + HEADERS)
    for c in ws[1]:
        c.font, c.fill, c.border = Font(bold=True), header_fill, thin_bottom
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    ws.row_dimensions[1].height = 30
    for title, rows in sections:
        ws.append([title])
        r = ws.max_row
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=9)
        ws.cell(r, 1).font, ws.cell(r, 1).fill = Font(bold=True, italic=True), section_fill
        best = []
        for j in range(7):
            column = [round(row['values'][j], DECIMALS[FORMATS[j]]) for row in rows if isinstance(row['values'][j], (int, float))]
            best.append((max if HIGHER[j] else min)(column) if column else None)
        for row in rows:
            ws.append([row['name'], row['resolution']] + row['values'])
            r = ws.max_row
            ws.cell(r, 2).alignment = center
            for j in range(7):
                cell = ws.cell(r, 3 + j)
                cell.number_format, cell.alignment = FORMATS[j], center
                v = row['values'][j]
                if isinstance(v, (int, float)) and round(v, DECIMALS[FORMATS[j]]) == best[j]:
                    cell.font = Font(bold=True)
            if row['comment']:
                comment = Comment(row['comment'], row['author'] or 'run_baseline_bench')
                comment.width, comment.height = 160, 90
                ws.cell(r, 6).comment = comment
    ws.append([])
    for note in notes:
        ws.append([note])
    ws.column_dimensions['A'].width = 24
    ws.column_dimensions['B'].width = 18
    for j in range(3, 10):
        ws.column_dimensions[openpyxl.utils.get_column_letter(j)].width = 12
    ws.freeze_panes = 'C2'


def main():
    cli = ArgumentParser()
    cli.add_argument('--current', required=True)
    cli.add_argument('--metrics', required=True)
    cli.add_argument('--out', required=True)
    opts = cli.parse_args()

    wb = openpyxl.load_workbook(opts.current)
    sections, notes = read_sheet(wb['Baselines'])
    scored = {tuple(p.stem.split('__')): json.loads(p.read_text()) for p in Path(opts.metrics).glob('*__*.json')}
    problems, report = [], []

    new_sections = []
    for title, rows in sections:
        sid = next(v for k, v in SCENES.items() if title.startswith(k))
        kept = []
        for row in rows:
            if row['name'] in DROPPED:
                report.append(f'removed {row["name"]} / {sid}')
                continue
            mid = ROW_IDS[row['name']]
            if (mid, sid) in RERUNS:
                resolution, _, _ = RERUNS[(mid, sid)]
                record = scored.get((mid, sid))
                if record is None:
                    problems.append(f'{row["name"]} / {sid}: rerun not scored')
                    continue
                w, h = record['eval_size']
                if not resolution.startswith(f'{w}x{h} ') or int(record['resolution']) != int(resolution.split('-r ')[1][0]):
                    problems.append(f'{row["name"]} / {sid}: scored at {w}x{h} -r {record["resolution"]}, expected {resolution}')
                old = row['values']
                row = {**row, 'resolution': resolution, 'comment': FPS_EMPTY_NOTE, 'author': 'update_reruns_xlsx',
                       'values': [record['mean'][k] if k else None for k in KEYS]}
                report.append(f'rerun  {row["name"]:<16} {sid:<8} {resolution:<18} PSNR {old[1]:.2f} -> {row["values"][1]:.2f}  '
                              f'PSNR-M {old[5]:.2f} -> {row["values"][5]:.2f}  SSIM {row["values"][0]:.4f}  LPIPS {row["values"][2]:.4f}  FPS empty')
            elif (mid, sid) in PENDING:
                row = {**row, 'resolution': PENDING[(mid, sid)][0], 'values': ['-'] * 7,
                       'comment': 'Retraining at -r 2 (ratio 0.5) with spatial_scale 30.898 on the lab GPU; no values until it finishes.',
                       'author': 'update_reruns_xlsx'}
                report.append(f'pending {row["name"]} / {sid}: "-"')
            elif (mid, sid) in scored:  # check row: the lab score must equal the sheet at the shown precision
                record = scored[(mid, sid)]
                w, h = record['eval_size']
                if not str(row['resolution']).startswith(f'{w}x{h} '):
                    problems.append(f'check {row["name"]} / {sid}: lab scored {w}x{h}, sheet says {row["resolution"]}')
                diffs = [f'{HEADERS[j]} {row["values"][j]} vs {record["mean"][KEYS[j]]}' for j in range(7)
                         if KEYS[j] and not same(row['values'][j], record['mean'][KEYS[j]], FORMATS[j])]
                if diffs:
                    problems.append(f'check {row["name"]} / {sid} differs: ' + '; '.join(diffs))
                else:
                    report.append(f'check  {row["name"]:<16} {sid:<8} identical at the shown precision')
            kept.append(row)
        new_sections.append((title, kept))
    if problems:
        print('NOT WRITTEN:\n  ' + '\n  '.join(problems))
        return 1

    notes = [n for n in notes if 'vigor_gs_viet_huynh' not in n]
    notes = [n.replace('FPS: every row measured on one GPU', 'FPS: every measured row on one GPU') for n in notes]
    notes += [
        'Reruns (2026-12-06), so that every method runs at the same per-dataset resolution (VSGD -r 1, WayveScene101 -r 2, '
        '3D-FRONT-T -r 1), each with its own code, defaults and iteration count: GLINT / VSGD (-r 1, spatial_scale 6.810), '
        'RT-Splatting / VSGD (-r 1), Deformable 3DGS and SpectroMotion / WayveScene101 (-r 2), GLINT / 3D-FRONT-T (-r 1). '
        'Scored on the lab GPU with the same evaluator and reference as the other rows. Their FPS is empty until measured on '
        'an idle lab GPU (hover the cells).',
        'GLINT / WayveScene101: "-" = retraining at -r 2 (ratio 0.5, 1635x612) with spatial_scale 30.898 on the lab GPU; filled '
        'in when it finishes.',
        'vigor_gs_viet_huynh is no longer in the table (dropped 2026-12-01).',
    ]
    out_wb = openpyxl.Workbook()
    write_sheet(out_wb.active, new_sections, notes)
    out_wb.active.title = 'Baselines'

    proto_old = wb['Protocol']
    proto = out_wb.create_sheet('Protocol')
    names = {v: k for k, v in ROW_IDS.items()}
    sources = {}
    for (mid, sid), (_, source, how) in RERUNS.items():
        sources[f'{names[mid]} / {SCENE_DIRS[sid]}'] = f'{source}; trained: {how}'
    for (mid, sid), (_, source) in PENDING.items():
        sources[f'{names[mid]} / {SCENE_DIRS[sid]}'] = source
    for r in range(1, proto_old.max_row + 1):
        key, text = proto_old.cell(r, 1).value, proto_old.cell(r, 2).value
        if key and str(key).startswith(tuple(DROPPED)):
            continue
        if key in sources:
            text = sources[key]
        if key == 'previous':
            text = (text + ' 2026-12-06: the rows of the reruns above replace runs at other resolutions/settings (GLINT VSGD '
                    'default spatial_scale; RT-Splatting VSGD -r 2; Deformable 3DGS and SpectroMotion WayveScene101 -r 1; GLINT '
                    '3D-FRONT-T -r 2); the sheet before is in previous_summaries/20261206_before_reruns/.')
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
