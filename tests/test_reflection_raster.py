"""Step 2: the gsplat render of the mirrored field equals the exact reflected-ray render (planar glass)."""

from types import SimpleNamespace

import pytest
import torch

from gaussian_renderer.composition import reflection_renderer
from gaussian_renderer.reflection_raster import plane_groups
from tests.test_glass_geometry import square, view
from utils.glass_geometry import first_hit, mirror_points, validate_patches


def test_coplanar_patches_share_one_render():
    left, right = square(0.0, half=0.5, cx=-1.0), square(0.0, half=0.5, cx=1.0)
    flipped = {**square(0.0, half=0.5, cx=3.0), 'normal': [0, 0, -1], 'offset': 0.0}  # same plane, other orientation
    other = square(0.4, half=0.5)
    groups = plane_groups(validate_patches([left, right, other, flipped], device='cpu'))
    assert [members for _, _, members in groups] == [[0, 1, 3], [2]]


def test_old_configs_keep_the_ray_renderer_and_pinhole_always_uses_rays():
    old = SimpleNamespace(ablate_virtual_camera=False, pinhole_virtual_camera=False)  # config.json before Step 2
    assert reflection_renderer(old) == 'rays'
    assert reflection_renderer(SimpleNamespace(**vars(old), reflection_renderer='raster')) == 'raster'
    pinhole = SimpleNamespace(ablate_virtual_camera=False, pinhole_virtual_camera=True, reflection_renderer='raster')
    assert reflection_renderer(pinhole) == 'rays'
    with pytest.raises(ValueError):
        reflection_renderer(SimpleNamespace(**vars(old), reflection_renderer='splat'))


def _scene(points, colors, log_scale, opacity_logit=4.0):
    from scene.deformation import Deformation
    from scene.gaussian_model import ReflectionField

    field = ReflectionField(0)
    field.create_from_points(points, colors, 1.0)
    with torch.no_grad():
        field._scaling[:] = log_scale
        field._opacity[:] = opacity_logit
    deformation = Deformation(3, SimpleNamespace(deform_xyz_freqs=1, deform_time_freqs=1, deform_depth=1, deform_width=4), static=True).cuda()
    return field, deformation


def _camera(center=(0.3, 0.0, 2.0), width=65, height=49, focal=60.0):
    cam = view(center=center, width=width, height=height, focal=focal)
    cam.znear, cam.time = 0.01, 0.0
    cam.world_view_transform, cam.camera_center = cam.world_view_transform.cuda(), cam.camera_center.cuda()
    return cam


@pytest.mark.gpu
def test_a_gaussian_in_front_of_the_glass_appears_at_its_mirror_image_and_one_behind_it_does_not():
    from gaussian_renderer.reflection_raster import render_reflection_raster

    cam = _camera()
    patches = validate_patches([square(0.0, half=3.0)])
    geometry = first_hit(cam, patches)
    front = torch.tensor([[-0.2, 0.15, 0.4]], device='cuda')  # camera side, close to the glass
    field, deformation = _scene(front, torch.ones(1, 3), -4.0)
    image = render_reflection_raster(cam, field, deformation, geometry, patches)['reflection']
    brightest = torch.nonzero(image[0] == image[0].max())[0].float()
    mirrored = mirror_points(front[0], patches[0]['normal'], patches[0]['offset'])
    camera = mirrored @ cam.world_view_transform[:3, :3] + cam.world_view_transform[3, :3]
    expected = torch.stack([camera[1] / camera[2] * cam.fy + cam.cy - 0.5, camera[0] / camera[2] * cam.fx + cam.cx - 0.5])
    assert image.max() > 0.5 and (brightest - expected).norm().item() <= 1.0

    behind = torch.tensor([[-0.2, 0.15, -0.4]], device='cuda')  # far side of the glass: never reflected
    field, deformation = _scene(behind, torch.ones(1, 3), -4.0)
    assert render_reflection_raster(cam, field, deformation, geometry, patches)['reflection'].max() < 1e-3
    seen_through = render_reflection_raster(cam, field, deformation, geometry, patches, mode='unreflected')['reflection']
    assert seen_through.max() > 0.5  # the no-virtual-camera ablation sees it straight through the glass


@pytest.mark.gpu
@pytest.mark.parametrize('mode', ['exact', 'unreflected'])
@pytest.mark.parametrize('log_scale, dilation', [(-2.0, 0.3), (-3.2, 0.0)])
def test_raster_matches_the_exact_ray_kernel(mode, log_scale, dilation, monkeypatch):
    """
    Same field, same glass (two planes at different angles): the mirrored rasterization and the per-pixel ray kernel
    agree. The only systematic difference is the 3DGS screen-space dilation (eps2d = 0.3 px^2), which widens Gaussians
    of about one pixel; without it, even those match.
    """
    import gsplat

    from gaussian_renderer.reflection import ray_bundle, render_reflection
    from gaussian_renderer.reflection_raster import render_reflection_raster

    rasterization = gsplat.rasterization
    monkeypatch.setattr(gsplat, 'rasterization', lambda *a, **k: rasterization(*a, **{**k, 'eps2d': dilation}))
    cam = _camera(center=(0.4, 0.1, 3.0), width=96, height=72, focal=90.0)
    patches = validate_patches([square(0.0, half=1.0, cx=-0.9), {'normal': [0.2, 0.0, 1.0], 'offset': -0.3,
                                'vertices': [[0.2, -1, 0.26], [1.6, -1, -0.02], [1.6, 1, -0.02], [0.2, 1, 0.26]]}])
    geometry = first_hit(cam, patches)
    generator = torch.Generator().manual_seed(0)
    count = 400
    depth = (0.3 + 1.5 * torch.rand(count, 1, generator=generator)) * (1 if mode == 'exact' else -1)
    points = torch.cat([torch.rand(count, 2, generator=generator) * torch.tensor([3.0, 2.0]) - torch.tensor([1.5, 1.0]), depth], 1).cuda()
    colors = torch.rand(count, 3, generator=generator)
    field, deformation = _scene(points, colors, log_scale, opacity_logit=0.0)
    raster = render_reflection_raster(cam, field, deformation, geometry, patches, mode=mode)['reflection']
    pipe = SimpleNamespace(tile_size=16, ray_cutoff=3.5, max_tile_entries=10_000_000)
    rays = render_reflection(cam, field, deformation, ray_bundle(cam, geometry, patches, mode), patches, pipe)['reflection']
    glass = geometry['visible']
    assert raster[:, ~glass].abs().max() == 0  # nothing off the glass
    difference = (raster - rays)[:, glass].abs().mean() / rays[:, glass].abs().mean()
    assert rays[:, glass].mean() > 0.05 and difference < 0.03, float(difference)


@pytest.mark.gpu
def test_raster_gradients_reach_every_parameter_and_the_screen_points():
    from gaussian_renderer.reflection_raster import render_reflection_raster, screen_gradient_norms

    cam = _camera()
    patches = validate_patches([square(0.0, half=3.0)])
    geometry = first_hit(cam, patches)
    points = torch.tensor([[-0.2, 0.15, 0.4], [0.3, -0.1, 0.8]], device='cuda')
    field, deformation = _scene(points, torch.ones(2, 3), -3.0)
    with torch.no_grad():  # anisotropic and rotated, so the rotation matters
        field._scaling[:] = torch.tensor([-2.5, -3.5, -3.0], device='cuda')
        field._rotation[:] = torch.tensor([0.9, 0.3, 0.2, 0.1], device='cuda')
    for name in ('_xyz', '_scaling', '_rotation', '_opacity', '_f_dc'):
        getattr(field, name).requires_grad_(True)
    out = render_reflection_raster(cam, field, deformation, geometry, patches)
    out['reflection'].sum().backward()
    for name in ('_xyz', '_scaling', '_rotation', '_opacity', '_f_dc'):
        grad = getattr(field, name).grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    (gradient, seen), = screen_gradient_norms(out, cam)
    assert seen.all() and (gradient[seen] > 0).all()
