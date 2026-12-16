"""Step 4a: plane sweep for the transmission depth, the min-composite target and the confidence (synthetic scene)."""

import pytest
import torch

from tests.test_glass_geometry import view
from utils.glass_geometry import first_hit, validate_patches
from utils.point_utils import camera_rays

pytestmark = pytest.mark.gpu


def texture(x, y, phase=0.0):
    return 0.5 + 0.25 * torch.sin(9 * x + phase) * torch.cos(7 * y - phase) + 0.15 * torch.sin(23 * x + 17 * y + phase)


def render(cam, reflection=0.4):
    """Transmission: a textured plane z = -1 behind the glass z = 0 (pane |x| < 0.6, |y| < 0.45). On the pane a
    reflection adds `reflection` x another texture lying on the virtual plane z = -3 (a mirror image 3 units away)."""
    origin, rays = camera_rays(cam)
    t1 = (-1 - origin[2]) / rays[..., 2]
    p1 = origin + t1[..., None] * rays
    image = texture(p1[..., 0], p1[..., 1])[None].repeat(3, 1, 1)
    t0 = -origin[2] / rays[..., 2]
    p0 = origin + t0[..., None] * rays
    pane = (p0[..., 0].abs() < 0.6) & (p0[..., 1].abs() < 0.45)
    t3 = (-3 - origin[2]) / rays[..., 2]
    p3 = origin + t3[..., None] * rays
    image = image + reflection * pane * texture(p3[..., 0], p3[..., 1], 1.3)[None]
    return image, pane, t1 / rays.norm(dim=-1)  # camera z of the transmission


def cameras(count=9):
    cams = []
    for i in range(count):
        x = -0.4 + 0.1 * i
        cam = view(center=(x, 0.02 * i, 2.0), target=(x, 0.0, -1.0), width=80, height=60, focal=60.0)
        cam.world_view_transform, cam.camera_center = cam.world_view_transform.cuda(), cam.camera_center.cuda()
        cam.image_name = str(i)
        cam.original_linear, _, _ = render(cam)
        cam.valid_mask = torch.ones(1, 60, 80, dtype=torch.bool, device='cuda')
        cams.append(cam)
    return cams


def test_sweep_finds_the_transmission_and_removes_the_reflection():
    from utils.parallax import neighbours_for, sweep_view

    cams = cameras()
    cam = cams[4]
    image, pane, transmission_depth = render(cam)
    clean, _, _ = render(cam, reflection=0.0)
    patches = validate_patches([{'normal': [0, 0, 1], 'offset': 0.0, 'vertices': [[-0.6, -0.45, 0], [0.6, -0.45, 0], [0.6, 0.45, 0], [-0.6, 0.45, 0]]}])
    geometry = first_hit(cam, patches)
    out = sweep_view(cam, neighbours_for(cams, 4), geometry, transmission_depth, torch.ones_like(transmission_depth), far=50.0)
    y0, y1, x0, x1 = out['box']
    inside = out['region'].cuda() & (torch.arange(y1 - y0, device='cuda')[:, None] > 4) & (torch.arange(y1 - y0, device='cuda')[:, None] < y1 - y0 - 5)
    depth = out['depth'].float().cuda()
    error = ((depth - transmission_depth[y0:y1, x0:x1]).abs() / transmission_depth[y0:y1, x0:x1])[inside]
    assert error.median() < 0.05, float(error.median())  # the transmission depth, not the reflection's (3 units away)
    target = out['target'].float().cuda()
    before = (image[:, y0:y1, x0:x1] - clean[:, y0:y1, x0:x1]).mean(0)[inside]
    after = (target - clean[:, y0:y1, x0:x1]).mean(0)[inside]
    # A min-composite removes the part of an additive reflection that moves differently from the transmission; a
    # uniform veil (here the reflection texture's floor) is the same in every frame and stays (Phase II explains it).
    # Measured 2026-11-23 with 8 neighbours: mean -33%, spread -21% (a smooth reflection texture keeps part of its
    # structure in a 20th-percentile composite of 9 frames).
    assert after.abs().mean() < 0.8 * before.abs().mean(), (float(before.abs().mean()), float(after.abs().mean()))
    assert after.std() < 0.9 * before.std(), (float(before.std()), float(after.std()))
    assert out['mean_confidence'] < 0.7  # glass pixels with a moving reflection are not trusted (measured 0.63)
    assert 0 < out['sigma'] < 0.2  # residual outside the glass (texture + interpolation), measured 0.10


def test_without_a_reflection_the_glass_is_trusted():
    from utils.parallax import neighbours_for, sweep_view

    cams = cameras()
    for cam in cams:
        cam.original_linear, _, _ = render(cam, reflection=0.0)
    cam = cams[4]
    _, _, transmission_depth = render(cam)
    patches = validate_patches([{'normal': [0, 0, 1], 'offset': 0.0, 'vertices': [[-0.6, -0.45, 0], [0.6, -0.45, 0], [0.6, 0.45, 0], [-0.6, 0.45, 0]]}])
    out = sweep_view(cam, neighbours_for(cams, 4), first_hit(cam, patches), transmission_depth, torch.ones_like(transmission_depth), far=50.0)
    assert out['mean_confidence'] > 0.95  # measured 0.999
