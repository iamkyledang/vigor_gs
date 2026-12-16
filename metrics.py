"""
Image metrics of the renders written by render.py, streamed one view at a time, in sRGB.

Per method folder (<model>/<split>/<method>/), averaged over the views:

    PSNR               full image against the original image
    SSIM               full image
    LPIPS              full image, VGG, inputs in [0, 1]: the convention of RT-Splatting's metrics.py and of
                       eval_masked_baselines.py, so the values compare directly with the baseline tables
    PSNR-M             PSNR over the annotated glass pixels only (MSE over those pixels)
    SSIM-M             SSIM of the two images multiplied by the glass mask
    LPIPS-M            LPIPS of the two images multiplied by the glass mask
    PSNR out-of-mask   PSNR over the other pixels
    FPS                test-view render speed of the method, from render.py's render_stats.json (not per view)

The -M metrics follow the masked convention of the baselines (SpectroMotion/eval_vsgd_masked.py: PSNR over the mask
pixels, SSIM / LPIPS on mask-multiplied images); a view without glass pixels has no -M values and is left out of
their means. Undistortion borders (valid_masks/, absent pixels of the source image) are left out of the masked
metrics; the three scenes have none. Glass masks are the test annotations; they are used only here, never to render.

    python metrics.py -m <model> [<model> ...] [--skip_lpips]

Writes <model>/results.json (means) and <model>/per_view.json.
"""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from utils.image_utils import masked_psnr
from utils.loss_utils import ssim

METRICS = ('PSNR', 'SSIM', 'LPIPS', 'PSNR-M', 'SSIM-M', 'LPIPS-M', 'PSNR out-of-mask')  # per view
COLUMNS = METRICS + ('FPS',)  # results.json, per method


def read_image(path, device, gray=False):
    array = np.asarray(Image.open(path).convert('L' if gray else 'RGB')).copy()
    value = torch.from_numpy(array).float().div_(255)
    return (value[None, None] if gray else value.permute(2, 0, 1)[None]).to(device)


def mean_of(values, key):
    present = [v[key] for v in values if v.get(key) is not None]
    return float(np.mean(present)) if present else None


@torch.no_grad()
def evaluate_view(folder, name, device, perceptual):
    prediction = read_image(folder / 'renders' / name, device)
    target = read_image(folder / 'gt' / name, device)
    if prediction.shape != target.shape:
        raise ValueError(f'Size mismatch for {folder / name}')
    mask = read_image(folder / 'glass_masks' / name, device, True)[0] > 0.5
    valid_path = folder / 'valid_masks' / name
    valid = read_image(valid_path, device, True)[0] > 0.5 if valid_path.exists() else torch.ones_like(mask)
    p, t = prediction[0], target[0]
    glass = mask & valid
    has_glass = bool(glass.any())
    weight = glass.float()[None]  # (1, 1, H, W), broadcast over the channels
    masked_prediction, masked_target = prediction * weight, target * weight
    return {
        'PSNR': masked_psnr(p, t, torch.ones_like(mask)),
        'SSIM': float(ssim(prediction, target)),
        'LPIPS': float(perceptual(prediction, target)) if perceptual is not None else None,
        'PSNR-M': masked_psnr(p, t, glass),
        'SSIM-M': float(ssim(masked_prediction, masked_target)) if has_glass else None,
        'LPIPS-M': float(perceptual(masked_prediction, masked_target)) if perceptual is not None and has_glass else None,
        'PSNR out-of-mask': masked_psnr(p, t, ~mask & valid),
    }


def render_fps(root, split, method):
    """The FPS render.py measured for <root>/<split>/<method>, or None."""
    path = root / 'render_stats.json'
    if not path.exists():
        return None
    return json.loads(path.read_text()).get(split, {}).get(method, {}).get('fps')


def evaluate(model_paths, device='cuda', skip_lpips=False, split='test'):
    if str(device).startswith('cuda') and torch.cuda.is_available():
        # Called in-process after training and rendering (hypothesis_common.py): return the memory the caching
        # allocator still holds from them before LPIPS loads. On a GPU with a hard per-container limit (HAMi on the
        # lab GPU) that cache made the metrics' allocations fail and retry (logged "HAMI-core ERROR ... OOM").
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    perceptual = None
    if not skip_lpips:
        from lpipsPyTorch import LPIPS

        perceptual = LPIPS(net_type='vgg').to(device).eval()
    for model_path in model_paths:
        root = Path(model_path)
        parent = root / split
        if not parent.exists():
            raise FileNotFoundError(f'No {split} renders under {root}: run render.py first')
        results, per_view = {}, {}
        for folder in sorted(p for p in parent.iterdir() if (p / 'renders').is_dir()):
            names = sorted(p.name for p in (folder / 'renders').glob('*.png'))
            if not names:
                raise ValueError(f'No renders in {folder}')
            values = {name: evaluate_view(folder, name, device, perceptual) for name in tqdm(names, desc=folder.name)}
            summary = {key: mean_of(values.values(), key) for key in METRICS}
            summary['FPS'] = render_fps(root, split, folder.name)
            results[folder.name], per_view[folder.name] = summary, values
            print(folder.name, json.dumps(summary, indent=2))
        if not results:
            raise ValueError(f'No method folders under {parent}')
        (root / 'results.json').write_text(json.dumps(results, indent=2, allow_nan=False))
        (root / 'per_view.json').write_text(json.dumps(per_view, indent=2, allow_nan=False))
    return results


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('-m', '--model_paths', nargs='+', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--skip_lpips', action='store_true', help='omit LPIPS (smoke tests)')
    parser.add_argument('--split', choices=['train', 'test'], default='test')
    args = parser.parse_args()
    evaluate(args.model_paths, args.device, args.skip_lpips, args.split)
