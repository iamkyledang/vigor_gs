"""Step 1: the hybrid interface field (3D Gaussians + a flattened glass layer) and its gsplat renderer."""

from types import SimpleNamespace

import pytest
import torch

from tests.test_glass_geometry import view

pytestmark = pytest.mark.gpu


def _field(points, scales, rotations=None, occupancy=0.9, opacity=0.9, color=(1.0, 1.0, 1.0)):
    from scene.gaussian_model import HybridInterfaceField
    from utils.general_utils import inverse_sigmoid

    field = HybridInterfaceField(0)
    points = torch.as_tensor(points, dtype=torch.float32, device='cuda')
    field.create_from_points(points, torch.tensor([color] * len(points)), 1.0)
    with torch.no_grad():
        field._scaling[:] = torch.log(torch.as_tensor(scales, dtype=torch.float32, device='cuda'))
        if rotations is not None:
            field._rotation[:] = torch.as_tensor(rotations, dtype=torch.float32, device='cuda')
        field._occupancy[:] = inverse_sigmoid(torch.full_like(field._occupancy, occupancy))
        field._opacity[:] = inverse_sigmoid(torch.full_like(field._opacity, opacity))
    return field


def test_rotation_to_quaternion_round_trip():
    from scene.gaussian_model import rotation_to_quaternion
    from utils.general_utils import build_rotation

    q = torch.nn.functional.normalize(torch.randn(200, 4, device='cuda'), dim=-1)
    back = rotation_to_quaternion(build_rotation(q))
    assert torch.allclose(build_rotation(back), build_rotation(q), atol=1e-5)


def test_promotion_keeps_the_gaussian_and_moves_its_thin_axis_last():
    from utils.general_utils import build_rotation

    q = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    field = _field([[0, 0, 0]] * 3, [[0.01, 0.5, 0.3], [0.4, 0.01, 0.2], [0.3, 0.2, 0.5]], q)  # thin axis 0, 1; not flat
    covariance = lambda f: build_rotation(f.get_rotation) @ torch.diag_embed(torch.exp(f._scaling) ** 2) @ build_rotation(f.get_rotation).transpose(1, 2)  # noqa: E731
    before = covariance(field)
    thin_before = torch.stack([build_rotation(field.get_rotation)[i, :, j] for i, j in ((0, 0), (1, 1))])
    assert field.promote_flat(torch.ones(3, dtype=torch.bool, device='cuda')) == 2
    assert field.is_flat.tolist() == [True, True, False]
    assert torch.allclose(covariance(field), before, atol=1e-5)  # the same ellipsoid, axes relabelled
    axes = build_rotation(field.get_rotation)
    assert torch.allclose(axes[:2, :, 2].abs(), thin_before.abs(), atol=1e-5)  # the thin axis is now the third
    assert (field.get_scaling[:2, 2] <= 1e-3 * field.get_scaling[:2, :2].min(-1).values + 1e-9).all()  # held thin
    normal, flatness = field.normals_and_flatness(field.get_rotation, field.get_scaling)
    assert torch.allclose(normal[:2].abs(), thin_before.abs(), atol=1e-5) and (flatness[:2] > 0.99).all() and flatness[2] < 0.7


def test_renderer_glass_map_depth_and_normals():
    from gaussian_renderer.interface import render_interface
    from scene.deformation import Deformation

    cam = view(center=(0.0, 0.0, 3.0), width=48, height=40, focal=40.0)
    cam.world_view_transform, cam.camera_center = cam.world_view_transform.cuda(), cam.camera_center.cuda()
    cam.znear, cam.time = 0.01, 0.0
    # A flat, transparent disk on z = 0 (present p = 0.9, opacity o = 0.2), large enough to cover the image center.
    field = _field([[0.0, 0.0, 0.0]], [[2.0, 2.0, 0.001]], [[1.0, 0.0, 0.0, 0.0]], occupancy=0.9, opacity=0.2)
    field.promote_flat(torch.ones(1, dtype=torch.bool, device='cuda'))
    deformation = Deformation(3, SimpleNamespace(deform_xyz_freqs=1, deform_time_freqs=1, deform_depth=1, deform_width=4), static=True).cuda()
    out = render_interface(cam, field, deformation, SimpleNamespace(depth_ratio=0.0, debug=False), surface=True)
    center = (slice(None), 20, 24)
    assert abs(float(out['alpha'][center]) - 0.9 * 0.2) < 0.02  # direct pass: p * o
    assert abs(float(out['surface_alpha'][center]) - 0.9) < 0.02  # surface pass: p
    assert abs(float(out['glass_map'][center]) - 0.9 * 0.8) < 0.03  # sum w (1 - o)
    assert abs(float(out['depth'][center]) - 3.0) < 0.05 and abs(float(out['surface_depth'][center]) - 3.0) < 0.05
    assert float(out['normal'][2, 20, 24]) > 0.99  # +z: toward the camera
    assert float(out['flatness'][center]) > 0.99
    for key in ('direct', 'depth_normal', 'surface_valid', 'viewspace_points', 'visibility_filter', 'radii', 'screen_scale'):
        assert key in out


def test_old_configs_build_disks_and_new_ones_the_hybrid_field():
    from scene.gaussian_model import HybridInterfaceField, InterfaceField, interface_field

    old = SimpleNamespace(sh_degree=1, max_interface_points=10, ablate_factorization=False)  # config before Step 1
    field, scale_dim = interface_field(old)
    assert type(field) is InterfaceField and scale_dim == 2
    field, scale_dim = interface_field(SimpleNamespace(**vars(old), interface_primitive='hybrid'))
    assert isinstance(field, HybridInterfaceField) and scale_dim == 3
