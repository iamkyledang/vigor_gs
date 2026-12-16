"""Step 3: voted glass supports on planes, soft-gating band, multi-plane extraction pieces, alpha form."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.test_glass_geometry import view
from utils.glass_geometry import first_hit, on_patches, patches_to_records, validate_patches
from utils.glass_support import close, decode_grid, dilate, encode_grid, plane_axes, support_record


def l_shaped_patch(cell=0.1, band_cells=2, device='cpu'):
    """Plane z = 0 (normal +z), support an L: a 2 x 2 square without its upper-right quarter, cells of 0.1."""
    normal = torch.tensor([0.0, 0.0, 1.0])
    axes = plane_axes(normal)
    grid = np.zeros((20, 20), bool)
    grid[:, :10] = True
    grid[:10, :] = True
    record = support_record(normal, 0.0, torch.zeros(3), axes, cell, [-1.0, -1.0], grid, band_cells)
    return validate_patches([record], device=device)[0], axes


def test_grid_records_round_trip():
    grid = np.random.default_rng(0).random((13, 7)) > 0.5
    assert (decode_grid(encode_grid(grid)) == grid).all()
    patch, _ = l_shaped_patch()
    assert patch['grid'].shape == (24, 24)  # padded by the 2-cell band on every side
    again = validate_patches(patches_to_records([patch]), device='cpu')[0]
    assert torch.equal(again['grid'], patch['grid']) and torch.equal(again['band'], patch['band']) and again['band_cells'] == 2
    assert torch.allclose(again['lo'], patch['lo'])  # a reloaded patch does not grow
    with pytest.raises(ValueError, match='empty'):
        validate_patches([support_record(torch.tensor([0.0, 0, 1]), 0.0, torch.zeros(3), plane_axes(torch.tensor([0.0, 0, 1])), 0.1, [0, 0],
                                         np.zeros((3, 3), bool), 1)], device='cpu')


def test_morphology():
    grid = torch.zeros(9, 9, dtype=torch.bool)
    grid[2:7, 2:7] = True
    grid[4, 4] = False  # a one-cell hole
    assert close(grid)[4, 4] and not close(grid)[0, 0]
    assert dilate(grid, 1)[1, 1] and not dilate(grid, 1)[0, 0]


def _uv(axes, x, y):
    return x * axes[0] + y * axes[1]  # a point of the plane z = 0 with plane coordinates (x, y)


def test_first_hit_uses_the_voted_support_and_the_band_only_with_the_glass_map():
    patch, axes = l_shaped_patch()
    cam = view(center=(0.0, 0.0, 3.0), width=61, height=61, focal=40.0)
    plain = first_hit(cam, [patch])

    def pixel(point):
        camera = point @ cam.world_view_transform[:3, :3] + cam.world_view_transform[3, :3]
        return int(camera[1] / camera[2] * cam.fy + cam.cy), int(camera[0] / camera[2] * cam.fx + cam.cx)

    inside, notch, border = pixel(_uv(axes, -0.5, -0.5)), pixel(_uv(axes, 0.5, 0.5)), pixel(_uv(axes, -1.1, -0.5))
    assert plain['visible'][inside] and plain['weight'][inside] == 1
    assert not plain['visible'][notch]  # the missing quarter of the L is not glass
    assert not plain['visible'][border]  # just outside the support: only the band reaches it
    glass_map = torch.full((1, 61, 61), 0.6)
    gated = first_hit(cam, [patch], glass_map=glass_map)
    assert gated['visible'][border] and gated['band'][border] and abs(float(gated['weight'][border]) - 0.6) < 1e-6
    assert gated['weight'][inside] == 1 and not gated['band'][inside]
    assert not gated['visible'][notch] or gated['band'][notch]  # the notch is reachable only through the band
    nothing = first_hit(cam, [patch], glass_map=torch.zeros(1, 61, 61))
    assert not nothing['visible'][border]  # no glass seen by Phase I: no band weight


def test_on_patches_uses_the_band_of_a_grid():
    patch, axes = l_shaped_patch()
    points = torch.stack([_uv(axes, -0.5, -0.5), _uv(axes, -1.15, -0.5), _uv(axes, -0.5, -0.5) + torch.tensor([0, 0, 0.5]), _uv(axes, -3.0, 0.0)])
    assert on_patches(points, [patch], margin=0.01).tolist() == [True, True, False, False]


def test_ransac_with_ring_points_and_plane_merging():
    from utils.patch_extraction import ransac_plane, same_plane

    rng = np.random.default_rng(0)
    glass = np.c_[rng.uniform(-1, 1, (300, 2)), 0.03 + rng.normal(0, 0.002, 300)]  # glass samples biased 3 cm behind
    ring = np.c_[rng.uniform(-1.2, 1.2, (500, 2)), rng.normal(0, 0.002, 500)]  # the frame, in the true plane z = 0
    normal, offset, _, glass_in, ring_in = ransac_plane(glass, ring, threshold=0.05, rng=rng)
    assert abs(abs(normal[2]) - 1) < 1e-3 and abs(offset) < 0.005  # the median offset follows the frame
    assert glass_in.all() and ring_in.all()
    # A one-sided ring on a tilted surface (a reflective floor below the pane) must not tilt the plane.
    floor = np.c_[rng.uniform(-1, 1, 2000), -1.0 + rng.uniform(0, 0.04, 2000), rng.uniform(-0.04, 0.04, 2000)]
    floor[:, 2] += (floor[:, 1] + 1.0) * 0.8  # 39 degrees off the pane, but within the threshold near the edge
    normal, _, _, _, _ = ransac_plane(glass, floor, threshold=0.05, rng=rng)
    assert abs(abs(normal[2]) - 1) < 1e-3
    assert same_plane((np.array([0, 0, 1.0]), 0.0), (np.array([0, 0.03, 1.0]) / np.linalg.norm([0, 0.03, 1.0]), 0.001), 3.0, 0.01)
    assert same_plane((np.array([0, 0, 1.0]), 0.2), (np.array([0, 0, -1.0]), -0.2), 3.0, 0.01)  # other orientation
    assert not same_plane((np.array([0, 0, 1.0]), 0.0), (np.array([0, 0.1, 1.0]) / np.linalg.norm([0, 0.1, 1.0]), 0.0), 3.0, 0.01)
    assert not same_plane((np.array([0, 0, 1.0]), 0.0), (np.array([0, 0, 1.0]), 0.05), 3.0, 0.01)


def _gpu_view(center, width=64, height=48, focal=50.0, name='v'):
    cam = view(center=center, width=width, height=height, focal=focal)
    cam.world_view_transform, cam.camera_center = cam.world_view_transform.cuda(), cam.camera_center.cuda()
    cam.image_name = name
    return cam


def _mask_of(cam, inside):
    """The view's mask of the pixels whose ray meets the plane z = 0 at a point where inside(x, y) holds."""
    from utils.point_utils import camera_rays

    origin, rays = camera_rays(cam)
    t = -origin[2] / rays[..., 2]
    points = origin + t[..., None] * rays
    return inside(points[..., 0], points[..., 1]) & (t > 0)


@pytest.mark.gpu
def test_votes_recover_a_pane_with_a_hole_from_masks():
    from utils.patch_extraction import vote_support

    pane = lambda x, y: (x.abs() < 0.8) & (y.abs() < 0.6) & ~((x.abs() < 0.1) & (y.abs() < 0.6))  # two panes, a mullion between  # noqa: E731
    glass = SimpleNamespace(occlusion_alpha=0.5, occlusion_tolerance=0.02, support_band=0.05, support_vote=0.5, support_min_views=2)
    maps = []
    for i, center in enumerate([(-0.4, 0.1, 2.5), (0.0, 0.0, 2.6), (0.4, -0.1, 2.4), (0.2, 0.2, 2.7)]):
        cam = _gpu_view(center, name=str(i))
        mask = _mask_of(cam, pane)
        if i == 3:
            mask = mask | _mask_of(cam, lambda x, y: (x > 0.9) & (x < 1.1) & (y.abs() < 0.2))  # a spurious blob in one view only
        shape = (cam.image_height, cam.image_width)
        maps.append({'cam': cam, 'mask': mask.cpu(), 'valid': torch.ones(shape, dtype=torch.bool),
                     'depth': torch.full(shape, 10.0), 'alpha': torch.ones(shape)})  # an opaque wall far behind the glass
    patch = vote_support(np.array([0, 0, 1.0]), 0.0, np.zeros(3), maps, glass)
    assert patch is not None and patch['cell'] < 0.06  # about one pixel at 2.5 units with focal 50

    def at(x, y):
        point = torch.tensor([x, y, 0.0], device='cuda')
        index = torch.floor(((point - patch['origin']) @ patch['axes'].T - patch['lo']) / patch['cell']).long()
        rows, cols = patch['grid'].shape
        return 0 <= index[1] < rows and 0 <= index[0] < cols and bool(patch['grid'][index[1], index[0]])

    assert at(0.5, 0.3) and at(-0.5, -0.3)  # both panes
    assert not at(0.0, 0.0)  # the mullion (a hole a convex hull would fill)
    assert not at(1.0, 0.0)  # seen as glass in one of four views only
    assert patch['band_cells'] >= 1 and patch['band'].sum() > patch['grid'].sum()


@pytest.mark.gpu
def test_static_glass_rejects_masks_that_move_between_views():
    from utils.patch_extraction import static_glass

    cams = [_gpu_view((x, 0.0, 2.5), name=str(i)) for i, x in enumerate((-0.2, 0.0, 0.2))]
    pane = lambda x, y: (x.abs() < 0.5) & (y.abs() < 0.4)  # noqa: E731
    for cam in cams:
        cam.glass_mask, cam.valid_mask = _mask_of(cam, pane)[None], torch.ones(1, cam.image_height, cam.image_width, dtype=torch.bool, device='cuda')
    middle = cams[1]
    shape = (middle.image_height, middle.image_width)
    from utils.point_utils import camera_rays

    origin, rays = camera_rays(middle)
    depth = (-origin[2] / rays[..., 2]).float()  # camera z of the plane z = 0 (rays have z = 1)
    static = static_glass(middle, [cams[0], cams[2]], depth, torch.ones(shape, device='cuda'), 0.5)
    assert static[middle.glass_mask[0]].float().mean() > 0.95  # a fixed pane: consistent everywhere
    moving = _mask_of(middle, lambda x, y: ((x - 0.9).abs() < 0.2) & (y.abs() < 0.2))  # a window seen only in this view
    middle.glass_mask = (middle.glass_mask[0] | moving)[None]
    static = static_glass(middle, [cams[0], cams[2]], depth, torch.ones(shape, device='cuda'), 0.5)
    assert not static[moving & ~_mask_of(middle, pane)].any()


def test_alpha_forms():
    from gaussian_renderer.composition import PlaneReflectance, pane_f0, reflection_weight, schlick

    geometry = {'visible': torch.tensor([[True, True, False]]), 'weight': torch.tensor([[1.0, 0.5, 0.0]]),
                'cosine': torch.tensor([[1.0, 0.6, 0.0]]), 'patch': torch.tensor([[0, 1, -1]], dtype=torch.int32), 'hits': torch.zeros(1, 3, 3)}
    params = SimpleNamespace(alpha_form='sigmoid', eta_air=1.0, eta_glass=1.5)
    reflectance = PlaneReflectance(2, pane_f0(1.0, 1.5))
    alpha, _ = reflection_weight(geometry, SimpleNamespace(time=0.0), params, reflectance=reflectance)
    f0 = pane_f0(1.0, 1.5)
    assert abs(f0 - 0.0769) < 1e-3
    assert torch.allclose(alpha[0, 0, 0], torch.tensor(f0), atol=1e-5)  # h = 0: exactly Schlick with the pane F0
    assert abs(float(alpha[0, 0, 1]) - 0.5 * (f0 + (1 - f0) * 0.4 ** 5)) < 1e-5  # weighted by the band's glass map
    assert alpha[0, 0, 2] == 0
    old = SimpleNamespace(eta_air=1.0, eta_glass=1.5)  # a config before Step 3: clip form, fixed F0
    alpha, _ = reflection_weight({k: v for k, v in geometry.items() if k != 'weight'}, SimpleNamespace(time=0.0), old)
    assert torch.allclose(alpha[0, 0, :2], schlick(geometry['cosine'][0, :2], 1.0, 1.5))


@pytest.mark.gpu
def test_another_glass_face_does_not_vote_for_the_empty_extension_of_a_plane():
    """A glass corner: face A on z = 0 (x in [-0.8, 0]) and face B on x = 0 (z in [0, 0.8]). Rays through B reach A's
    plane beyond A's edge (x > 0). With Phase I's glass surface, B's pixels do not vote there; without it they do."""
    from utils.patch_extraction import vote_support
    from utils.point_utils import camera_rays

    glass = SimpleNamespace(occlusion_alpha=0.5, occlusion_tolerance=0.02, support_band=0.05, support_vote=0.5, support_min_views=2)
    maps = []
    for i, center in enumerate([(-0.5, 0.0, 2.2), (-0.3, 0.1, 2.4), (-0.6, -0.1, 2.0), (-0.4, 0.05, 2.6)]):
        cam = _gpu_view(center, width=96, height=72, focal=60.0, name=str(i))
        cam.world_view_transform = view(center=center, target=(0.0, 0.0, 0.3), width=96, height=72, focal=60.0).world_view_transform.cuda()
        origin, rays = camera_rays(cam)  # rays have camera-space z = 1, so t below is the camera depth
        t_a = -origin[2] / rays[..., 2]
        a = origin + t_a[..., None] * rays
        hit_a = (t_a > 0) & (a[..., 0] > -0.8) & (a[..., 0] < 0) & (a[..., 1].abs() < 0.5)
        t_b = -origin[0] / rays[..., 0]
        b = origin + t_b[..., None] * rays
        hit_b = (t_b > 0) & (b[..., 2] > 0) & (b[..., 2] < 0.8) & (b[..., 1].abs() < 0.5)
        first = torch.where(hit_b & (~hit_a | (t_b < t_a)), t_b, torch.where(hit_a, t_a, torch.zeros_like(t_a)))
        shape = first.shape
        maps.append({'cam': cam, 'mask': (hit_a | hit_b).cpu(), 'valid': torch.ones(shape, dtype=torch.bool),
                     'depth': torch.full(shape, 10.0), 'alpha': torch.ones(shape),  # glass is transparent: the wall far behind
                     'surface_depth': first.cpu(), 'surface_alpha': (first > 0).float().cpu()})

    def covers(patch, x):
        point = torch.tensor([x, 0.0, 0.0], device='cuda')
        index = torch.floor(((point - patch['origin']) @ patch['axes'].T - patch['lo']) / patch['cell']).long()
        rows, cols = patch['grid'].shape
        return 0 <= index[1] < rows and 0 <= index[0] < cols and bool(patch['grid'][index[1], index[0]])

    checked = vote_support(np.array([0, 0, 1.0]), 0.0, np.array([-0.4, 0, 0]), maps, glass, tolerance=0.03)
    assert covers(checked, -0.4)  # face A itself
    assert not covers(checked, 0.3)  # the empty extension behind face B
    unchecked = vote_support(np.array([0, 0, 1.0]), 0.0, np.array([-0.4, 0, 0]), maps, glass)  # the opaque-only rule
    assert covers(unchecked, 0.3)  # the spill the surface check removes


def test_depth_tolerance_follows_the_spread_of_the_plane_inliers():
    from utils.patch_extraction import depth_tolerance

    glass = SimpleNamespace(vote_spread=3.0, vote_max=3.0)
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1, 1, (2000, 2))
    normal = np.array([0, 0, 1.0])
    assert depth_tolerance(np.c_[xy, rng.normal(0, 0.001, 2000)], normal, 0.0, threshold=0.02, glass=glass) == 0.02  # at least one threshold
    assert abs(depth_tolerance(np.c_[xy, rng.normal(0, 0.01, 2000)], normal, 0.0, threshold=0.02, glass=glass) - 0.03) < 0.005  # 3 sigma
    assert depth_tolerance(np.c_[xy, rng.uniform(-0.02, 0.02, 2000)], normal, 0.0, threshold=0.02, glass=glass) <= 0.06  # capped
    fixed = SimpleNamespace(vote_spread=0.0, vote_max=10.0)  # the default: a fixed tolerance
    assert depth_tolerance(np.c_[xy, rng.normal(0, 0.01, 2000)], normal, 0.0, threshold=0.02, glass=fixed) == 0.2


@pytest.mark.gpu
def test_pixels_owned_by_an_accepted_plane_do_not_vote_for_another():
    from utils.patch_extraction import vote_support

    pane = lambda x, y: (x.abs() < 0.8) & (y.abs() < 0.6)  # noqa: E731
    glass = SimpleNamespace(occlusion_alpha=0.5, occlusion_tolerance=0.02, support_band=0.05, support_vote=0.5, support_min_views=2)
    maps, owned = [], []
    for i, center in enumerate([(-0.4, 0.1, 2.5), (0.0, 0.0, 2.6), (0.4, -0.1, 2.4)]):
        cam = _gpu_view(center, name=str(i))
        shape = (cam.image_height, cam.image_width)
        maps.append({'cam': cam, 'mask': _mask_of(cam, pane).cpu(), 'valid': torch.ones(shape, dtype=torch.bool),
                     'depth': torch.full(shape, 10.0), 'alpha': torch.ones(shape)})
        owned.append(_mask_of(cam, lambda x, y: (x < 0) & pane(x, y)).cpu())  # the left half belongs to another plane
    patch = vote_support(np.array([0, 0, 1.0]), 0.0, np.zeros(3), maps, glass, owned=owned)

    def at(x, y):
        point = torch.tensor([x, y, 0.0], device='cuda')
        index = torch.floor(((point - patch['origin']) @ patch['axes'].T - patch['lo']) / patch['cell']).long()
        rows, cols = patch['grid'].shape
        return 0 <= index[1] < rows and 0 <= index[0] < cols and bool(patch['grid'][index[1], index[0]])

    assert at(0.4, 0.0) and not at(-0.4, 0.0)
