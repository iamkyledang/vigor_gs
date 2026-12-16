"""Inference outputs, the comparison video and the metrics."""

import json
import os

import numpy as np
import pytest
from PIL import Image


def test_metrics_are_full_image_and_region_psnr(tmp_path):
    import metrics

    folder = tmp_path / 'test' / 'ours_1'
    for sub in ('renders', 'gt', 'glass_masks'):
        (folder / sub).mkdir(parents=True)
    gt = np.full((8, 8, 3), 100, np.uint8)
    render = gt.copy()
    render[:4] += 10  # error only in the top half, which is the glass
    mask = np.zeros((8, 8), np.uint8)
    mask[:4] = 255
    Image.fromarray(render).save(folder / 'renders' / 'a.png')
    Image.fromarray(gt).save(folder / 'gt' / 'a.png')
    Image.fromarray(mask).save(folder / 'glass_masks' / 'a.png')
    result = metrics.evaluate([str(tmp_path)], device='cpu', skip_lpips=True)['ours_1']
    assert set(result) == set(metrics.COLUMNS)
    assert result['PSNR-M'] == pytest.approx(10 * np.log10(255 ** 2 / 100), abs=1e-3)
    assert result['PSNR out-of-mask'] == pytest.approx(120.0)  # error-free region: masked_psnr caps the MSE at 1e-12
    assert result['PSNR'] == pytest.approx(result['PSNR-M'] + 10 * np.log10(2), abs=1e-3)  # half the pixels carry the error
    assert result['LPIPS'] is None and result['LPIPS-M'] is None
    assert 0 < result['SSIM-M'] < 1  # the glass carries the error; masked SSIM sees it
    assert result['FPS'] is None  # no render_stats.json in this folder


def test_comparison_video_is_ours_left_gt_right_in_the_given_order(tmp_path):
    import cv2

    from render import create_comparison_video

    for sub in ('renders', 'gt'):
        (tmp_path / sub).mkdir()
    for name, size, ours, gt in [('later', (25, 33), (0, 255, 0), (255, 255, 0)), ('earlier', (21, 29), (255, 0, 0), (0, 0, 255))]:
        Image.fromarray(np.full((*size, 3), ours, np.uint8)).save(tmp_path / 'renders' / f'{name}.png')
        Image.fromarray(np.full((*size, 3), gt, np.uint8)).save(tmp_path / 'gt' / f'{name}.png')
    capture = cv2.VideoCapture(str(create_comparison_video(tmp_path, ['earlier', 'later'], fps=12.0)))
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(12.0, abs=0.01)
        for left, right in [((0, 0, 255), (255, 0, 0)), ((0, 255, 0), (0, 255, 255))]:  # BGR
            ok, frame = capture.read()
            assert ok and frame.shape == (66, 66, 3)
            np.testing.assert_allclose(frame[52, 16], left, atol=15)
            np.testing.assert_allclose(frame[52, 49], right, atol=15)
        assert not capture.read()[0]
    finally:
        capture.release()
    with pytest.raises(ValueError):
        create_comparison_video(tmp_path, ['earlier'], fps=0.0)
    with pytest.raises(ValueError):
        create_comparison_video(tmp_path, [])


@pytest.mark.gpu
@pytest.mark.slow
def test_render_and_metrics_of_a_trained_model(trained_interface, synthetic_scene, tmp_path):
    import metrics
    import render
    import train_reflection
    from tests.test_reflection_phase import copy_phase_one

    model = copy_phase_one(trained_interface, synthetic_scene, tmp_path)
    train_reflection.main(['-m', model, '--iterations', '60', '--warm_up', '20', '--test_interval', '60', '--checkpoint_interval', '60',
                           '--reflection_init_points', '2000', '--densify_until_iter', '0', '--quiet'])
    render.main(['-m', model, '--components'])
    render.main(['-m', model, '--direct_only', '--skip_train', '--no_video'])
    folder = os.path.join(model, 'test', 'ours_60')
    for sub in ('renders', 'gt', 'glass_masks', 'valid_masks', 'direct', 'reflection', 'alpha', 'patches'):
        assert len(os.listdir(os.path.join(folder, sub))) == 3, sub
    assert not os.path.exists(os.path.join(folder, 'clean'))  # Step 4 ('sweep') models never load reflection-removed images
    assert os.path.exists(os.path.join(folder, 'comparison.mp4'))
    poses = json.load(open(os.path.join(folder, 'virtual_cameras.json')))
    assert len(poses) == 3 and all('0' in p for p in poses.values())
    # Off the glass the composite is the direct image: alpha is zero there.
    alpha = np.asarray(Image.open(os.path.join(folder, 'alpha', sorted(os.listdir(os.path.join(folder, 'alpha')))[0])))
    patches = np.asarray(Image.open(os.path.join(folder, 'patches', sorted(os.listdir(os.path.join(folder, 'patches')))[0])))
    assert np.all(alpha[patches.sum(-1) == 0] == 0) and alpha[patches.sum(-1) > 0].max() > 0

    results = metrics.evaluate([model], skip_lpips=True)
    ours, direct = results['ours_60'], results['direct_300']
    for key in ('PSNR', 'SSIM', 'PSNR-M', 'SSIM-M', 'PSNR out-of-mask', 'FPS'):
        assert ours[key] is not None, key
    assert ours['PSNR-M'] > direct['PSNR-M']
    assert os.path.exists(os.path.join(model, 'per_view.json'))
