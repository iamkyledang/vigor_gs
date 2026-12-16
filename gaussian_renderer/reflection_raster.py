"""
The reflection image R_t of Eq. (5) with a standard 3DGS rasterizer (gsplat), exact for planar glass.

Why it is exact. For a glass pixel u on the plane n^T x + d = 0, the reflected ray x_t(u) + s r_t(u), s >= 0, is the
mirror image (M = I - 2 n n^T) of the real camera ray through u beyond the glass. A Gaussian meets the reflected ray
exactly where its mirror image meets the real ray. So on the pixels of one plane, R_t is the *real* camera's render
of the mirrored field M(G_R): a virtual camera on the reflection side, in front of G_R, is the same as the real
camera looking at G_R mirrored into the glass (equivalently, G_R seen from the mirrored camera centre c' = M c).

    mu'    = mu - 2 (n^T mu + d) n                     mirrored mean
    Sigma' = M Sigma M                                 mirrored covariance (M is symmetric)
    o'     = o * Phi(s (n^T mu + d) / sqrt(n^T Sigma n))   soft near plane at the glass

s = +-1 is the side of the plane the camera is on, in this view, so `o'` keeps the part of each Gaussian that lies
on the camera side (Phi: standard normal CDF, the share of the Gaussian on that side). A Gaussian behind the glass
never appears in the reflection. Colors are the SH of each Gaussian in the original frame, toward the mirrored camera
centre (the direction the reflected ray arrives from), as in the ray renderer.

Patches on one plane share one render (they have the same mirror); each render is cropped to the bounding box of
that plane's pixels and only those pixels are kept. Rendering is classic 3DGS (eps2d 0.3, no antialiasing).

Mode 'unreflected' (ablation --ablate_virtual_camera): no mirror; G_R is seen straight through the glass, keeping
the part of each Gaussian on the far side, colored toward the real camera centre. Mode 'pinhole' is not rendered
here (gaussian_renderer/reflection.py renders it with the per-pixel ray kernel).
"""

import math

import torch
import torch.nn.functional as F

from utils.general_utils import build_rotation
from utils.glass_geometry import mirror_points
from utils.sh_utils import eval_sh

RASTER_MODES = ('exact', 'unreflected')


def plane_groups(patches, tolerance=1e-5):
    """[(normal, offset, [patch indices])]: patches with the same plane (either orientation) share a mirror."""
    groups = []
    for k, patch in enumerate(patches):
        n, d = patch['normal'], patch['offset']
        for group in groups:
            for sign in (1.0, -1.0):
                if float((group[0] - sign * n).abs().max()) < tolerance and abs(float(group[1] - sign * d)) < tolerance * max(1.0, abs(float(d))):
                    group[2].append(k)
                    break
            else:
                continue
            break
        else:
            groups.append((n, d, [k]))
    return groups


def normal_cdf(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def _bounding_box(region):
    rows, cols = region.any(1).nonzero().flatten(), region.any(0).nonzero().flatten()
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def render_reflection_raster(view, field, deformation, geometry, patches, mode='exact', deforming=True, time_offset=0.0):
    """
    R_t (3, H, W) in linear RGB (nonnegative), zero off the glass, plus what densification needs: deformed_means,
    visibility_filter (N,), screen_points [(means2d (1, N, 2) with retained grad, visible (N,))] one per plane render,
    and tile_entries (the number of Gaussian-tile intersections, for the log).
    """
    from gsplat import rasterization

    if mode not in RASTER_MODES:
        raise ValueError(f'raster reflection mode {mode!r}, expected one of {RASTER_MODES}')
    means, rotations, scales = deformation(field, view.time, enabled=deforming, time_offset=time_offset)
    if means.requires_grad:
        means.retain_grad()  # densification uses the 3D position gradient, as with the ray kernel
    H, W = int(view.image_height), int(view.image_width)
    camera = geometry['camera_center']
    viewmat = view.world_view_transform.T[None]  # world-to-camera, column-vector convention
    axes = build_rotation(rotations)  # (N, 3, 3), columns are the Gaussian's axes
    covariance = axes @ torch.diag_embed(scales.square()) @ axes.transpose(1, 2)
    opacity = field.get_opacity[:, 0]
    sh = field.get_features.transpose(1, 2)
    image = means.new_zeros(3, H, W)
    visible = torch.zeros(len(means), device=means.device, dtype=torch.bool)
    screen_points, entries = [], 0
    for normal, offset, members in plane_groups(patches):
        region = torch.isin(geometry['patch'], torch.tensor(members, device=geometry['patch'].device, dtype=geometry['patch'].dtype))
        if not region.any() or len(means) == 0:
            continue
        y0, y1, x0, x1 = _bounding_box(region)
        side = 1.0 if float(camera @ normal + offset) >= 0 else -1.0
        signed = side * (means @ normal + offset)
        spread = ((axes.transpose(1, 2) @ normal) * scales).norm(dim=-1).clamp_min(1e-8)  # sqrt(n^T Sigma n)
        if mode == 'exact':
            mirror = torch.eye(3, device=means.device) - 2 * torch.outer(normal, normal)
            render_means = means - 2 * (means @ normal + offset)[:, None] * normal
            render_covariance = mirror @ covariance @ mirror
            kept = normal_cdf(signed / spread)
            color_center = mirror_points(camera, normal, offset)
        else:
            render_means, render_covariance = means, covariance
            kept = normal_cdf(-signed / spread)
            color_center = camera
        colors = (eval_sh(field.active_sh_degree, sh, F.normalize(means - color_center, dim=-1)) + 0.5).clamp_min(0)
        K = torch.tensor([[view.fx, 0.0, view.cx - x0], [0.0, view.fy, view.cy - y0], [0.0, 0.0, 1.0]], device=means.device)
        render, _, info = rasterization(render_means, rotations, scales, opacity * kept, colors, viewmat, K[None], x1 - x0, y1 - y0,
                                        near_plane=view.znear, packed=False, covars=render_covariance, rasterize_mode='classic')
        if info['means2d'].requires_grad:
            info['means2d'].retain_grad()
        seen = (info['radii'][0] > 0).all(-1)
        visible |= seen
        screen_points.append((info['means2d'], seen))
        entries += int(info['flatten_ids'].numel())
        crop = render[0].permute(2, 0, 1) * region[y0:y1, x0:x1]
        image = image + F.pad(crop, (x0, W - x1, y0, H - y1))
    return {'reflection': image, 'deformed_means': means, 'visibility_filter': visible, 'screen_points': screen_points,
            'tile_entries': entries}


def screen_gradient_norms(out, view):
    """
    Per-plane-render 3DGS screen-space statistics: (gradient norm (N, 1), visible (N,)) pairs, in the NDC units of
    the full image (pixel gradient x [W/2, H/2]), as 3DGS thresholds them. Not used by training (2026-11-23: G_R gets
    gradient only through alpha on the glass, so these are 5-20x weaker than in 3DGS and the 3DGS threshold never
    densifies; training keeps the 3D-gradient rule). Kept for a later screen-space densification experiment.
    """
    scale = torch.tensor([view.image_width / 2.0, view.image_height / 2.0], device='cuda')
    stats = []
    for points, seen in out.get('screen_points', []):
        if points.grad is None:
            continue
        stats.append(((points.grad[0] * scale).norm(dim=-1, keepdim=True), seen))
    return stats
