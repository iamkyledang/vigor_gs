"""
Where the glass error of a rendered model comes from. Reads the `render.py --components` output of the test split
(renders, gt, direct, glass_masks, patches, alpha; sRGB PNGs) and reports, over all test views:

    coverage            share of the annotated glass that a patch covers (alpha can be non-zero there)
    spill               share of the patch pixels that lie outside the annotation
    covered / uncovered PSNR of the composite on covered and uncovered glass; on uncovered glass alpha = 0, so the
                        composite equals the direct image there
    gain_covered        composite minus direct on covered glass: what the reflection field adds where it is allowed
    uncovered_share     share of the glass squared error that comes from uncovered pixels
    alpha               mean alpha on covered glass, and the share of it above 0.3
    spill_gain          composite minus direct on spill pixels (positive: reflection helps outside the annotation too)

    python diagnose_glass.py -m <model> [<model> ...] [--iteration 30000] [--method joint_4000]

Writes <model>/glass_diagnosis.json (with --method: <model>/glass_diagnosis_<method>.json). Pixel errors are pooled over views (sum of squared errors / pixel count).
"""

import glob
import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
from PIL import Image


def _load(folder, name, channels):
    image = np.asarray(Image.open(os.path.join(folder, name)), dtype=np.float64)
    if channels == 1 and image.ndim == 3:
        image = image[..., 0]
    return image


def _psnr(sse, count):
    return float(10 * np.log10(255.0 ** 2 / (sse / count))) if count else None


def test_folder(model, iteration=None):
    pattern = f'ours_{iteration}' if iteration is not None else 'ours_*'
    folders = sorted(glob.glob(os.path.join(model, 'test', pattern)), key=lambda p: int(p.rsplit('_', 1)[1]))
    if not folders:
        raise FileNotFoundError(f'no {os.path.join(model, "test", pattern)}: run render.py -m {model} --skip_train --components')
    return folders[-1]


def diagnose(folder):
    for needed in ('renders', 'gt', 'direct', 'glass_masks', 'patches', 'alpha'):
        if not os.path.isdir(os.path.join(folder, needed)):
            raise FileNotFoundError(f'{folder}/{needed} missing: render with --components')
    sums = {k: 0.0 for k in ('cov', 'unc', 'cov_direct', 'spill', 'spill_direct')}
    counts = {k: 0 for k in ('cov', 'unc', 'spill', 'mask', 'patch')}
    alphas, high = [], []
    names = sorted(os.listdir(os.path.join(folder, 'renders')))
    for name in names:
        render, gt, direct = (_load(os.path.join(folder, d), name, 3) for d in ('renders', 'gt', 'direct'))
        mask = _load(os.path.join(folder, 'glass_masks'), name, 1) > 127
        patch = _load(os.path.join(folder, 'patches'), name, 3).sum(-1) > 0
        alpha = _load(os.path.join(folder, 'alpha'), name, 1) / 255.0
        error, error_direct = ((render - gt) ** 2).sum(-1), ((direct - gt) ** 2).sum(-1)
        covered, uncovered, spill = mask & patch, mask & ~patch, patch & ~mask
        sums['cov'] += error[covered].sum()
        sums['cov_direct'] += error_direct[covered].sum()
        sums['unc'] += error[uncovered].sum()
        sums['spill'] += error[spill].sum()
        sums['spill_direct'] += error_direct[spill].sum()
        counts['cov'] += 3 * int(covered.sum())
        counts['unc'] += 3 * int(uncovered.sum())
        counts['spill'] += 3 * int(spill.sum())
        counts['mask'] += int(mask.sum())
        counts['patch'] += int(patch.sum())
        if covered.any():
            alphas.append(alpha[covered])
    alphas = np.concatenate(alphas) if alphas else np.zeros(0)
    glass_sse = sums['cov'] + sums['unc']
    covered_psnr, covered_direct = _psnr(sums['cov'], counts['cov']), _psnr(sums['cov_direct'], counts['cov'])
    spill_psnr, spill_direct = _psnr(sums['spill'], counts['spill']), _psnr(sums['spill_direct'], counts['spill'])
    return {
        'folder': folder,
        'views': len(names),
        'coverage': counts['cov'] / 3 / counts['mask'] if counts['mask'] else None,
        'spill': counts['spill'] / 3 / counts['patch'] if counts['patch'] else None,
        'glass_psnr': _psnr(glass_sse, counts['cov'] + counts['unc']),
        'covered_psnr': covered_psnr,
        'covered_direct_psnr': covered_direct,
        'gain_covered': covered_psnr - covered_direct if covered_psnr is not None and covered_direct is not None else None,
        'uncovered_psnr': _psnr(sums['unc'], counts['unc']),
        'uncovered_share': sums['unc'] / glass_sse if glass_sse else None,
        'alpha_mean': float(alphas.mean()) if alphas.size else None,
        'alpha_above_0.3': float((alphas > 0.3).mean()) if alphas.size else None,
        'spill_gain': spill_psnr - spill_direct if spill_psnr is not None and spill_direct is not None else None,
    }


def main(argv=None):
    parser = ArgumentParser(description='Glass coverage and per-region error of rendered test views')
    parser.add_argument('-m', '--model_paths', nargs='+', required=True)
    parser.add_argument('--iteration', type=int, default=None, help='test/ours_<iteration>; default: the latest')
    parser.add_argument('--method', default=None, help='test/<method> instead (e.g. joint_4000); writes glass_diagnosis_<method>.json')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    for model in args.model_paths:
        folder = os.path.join(model, 'test', args.method) if args.method else test_folder(model, args.iteration)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f'no {folder}')
        report = diagnose(folder)
        name = f'glass_diagnosis_{args.method}.json' if args.method else 'glass_diagnosis.json'
        with open(os.path.join(model, name), 'w') as f:
            json.dump(report, f, indent=2)
        print(model)
        for key, value in report.items():
            if key != 'folder':
                print(f'  {key:22s} {value:.4f}' if isinstance(value, float) else f'  {key:22s} {value}')


if __name__ == '__main__':
    main()
