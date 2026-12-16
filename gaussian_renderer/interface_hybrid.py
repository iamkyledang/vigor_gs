"""
Rendering of the Step 1 hybrid interface field (scene/gaussian_model.HybridInterfaceField) with gsplat (3DGS, classic).

Direct pass: all Gaussians with the effective opacity p * o, one depth-sorted pass. Channels: RGB (SH evaluated toward
the camera, +0.5, clamped at 0 as in 3DGS), the world normal (shortest axis, flipped toward the camera), the
flatness, and the expected depth. Disks (flat Gaussians) and ellipsoids are composited in one sort, so the glass layer
and the opaque scene never need a second compositing step.

Surface pass (optional): the same Gaussians with the occupancy p alone, carrying o as a channel; as for 2D disks,
glass_map = surface_alpha - sum_i w_i o_i = sum_i w_i (1 - o_i).

Returns the same dictionary as gaussian_renderer/interface.render_interface (so glass extraction, Phase II and
render.py are unchanged), plus `flatness` (1, H, W), the per-pixel flatness that weights the surface loss, and
`screen_scale`, which turns the pixel gradients of `viewspace_points` into the NDC units 3DGS densification uses.
"""

import torch
import torch.nn.functional as F

from utils.point_utils import depth_to_normal_sobel
from utils.sh_utils import eval_sh


def _intrinsics(view):
    return torch.tensor([[view.fx, 0.0, view.cx], [0.0, view.fy, view.cy], [0.0, 0.0, 1.0]], device='cuda')


def render_interface_hybrid(view, field, deformation, pipe, surface=False, deforming=True, drop=None, deformed=None, time_offset=0.0):
    from gsplat import rasterization

    centers, rotations, scales = deformed if deformed is not None else deformation(field, view.time, enabled=deforming, time_offset=time_offset)
    scales = field.effective_scales(scales)
    H, W = int(view.image_height), int(view.image_width)
    viewmat, K = view.world_view_transform.T[None], _intrinsics(view)[None]
    camera = view.camera_center
    sh = field.get_features.transpose(1, 2)
    rgb = (eval_sh(field.active_sh_degree, sh, F.normalize(centers - camera, dim=-1)) + 0.5).clamp_min(0)
    normal, flatness = field.normals_and_flatness(rotations, scales)
    normal = torch.where(((camera - centers) * normal).sum(-1, keepdim=True) < 0, -normal, normal)
    opacity = field.get_effective_opacity[:, 0]
    if drop is not None:
        opacity = opacity * (~drop)

    def rasterize(opacities, colors):
        return rasterization(centers, rotations, scales, opacities, colors, viewmat, K, W, H, near_plane=view.znear,
                             packed=False, render_mode='RGB+ED', rasterize_mode='classic')

    maps, alpha, info = rasterize(opacity, torch.cat([rgb, normal, flatness[:, None]], -1))
    maps, alpha = maps[0].permute(2, 0, 1), alpha[0].permute(2, 0, 1)  # (8, H, W), (1, H, W)
    direct, depth = maps[0:3], maps[7:8]
    covered = alpha.detach() > 0.1
    normal_map = F.normalize(maps[3:6], dim=0)
    flat_map = maps[6:7] / alpha.clamp_min(1e-6)
    depth_normal = depth_to_normal_sobel(view, depth.permute(1, 2, 0)).permute(2, 0, 1)
    valid = covered & (F.avg_pool2d(covered.float()[None], 3, stride=1, padding=1)[0] > 0.999)
    valid &= (normal_map.detach().norm(dim=0, keepdim=True) > 0.5) & (depth_normal.detach().norm(dim=0, keepdim=True) > 0.5)
    screen = info['means2d']
    if screen.requires_grad:
        screen.retain_grad()
    radii = info['radii'][0].max(-1).values
    out = {'direct': direct, 'depth': depth, 'alpha': alpha, 'normal': normal_map, 'depth_normal': depth_normal, 'surface_valid': valid,
           'flatness': flat_map.clamp(0, 1), 'viewspace_points': screen, 'screen_scale': torch.tensor([W / 2.0, H / 2.0], device='cuda'),
           'visibility_filter': radii > 0, 'radii': radii}
    if surface:
        carried, surface_alpha, surface_info = rasterize(field.get_occupancy[:, 0], field.get_opacity)
        carried, surface_alpha = carried[0].permute(2, 0, 1), surface_alpha[0].permute(2, 0, 1)
        surface_radii = surface_info['radii'][0].max(-1).values
        # 'ED' normalizes only the depth channel; the carried o is accumulated (sum_i w_i o_i), as the glass map needs.
        out.update(surface_alpha=surface_alpha, surface_depth=carried[1:2],
                   glass_map=(surface_alpha - carried[0:1]).clamp(0, 1),
                   radii=torch.max(radii, surface_radii), visibility_filter=(radii > 0) | (surface_radii > 0))
    return out
