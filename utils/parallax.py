"""
Step 4a of docs/improvement_plan.md (2026-11-23): plane sweep for the transmission depth behind the glass, and the
per-pixel confidence c(u) that a glass pixel moves like the (static) transmission.

For a glass pixel u of view i, the ray x = o + t d(u) meets its glass plane at distance t_g. The transmission is
behind the glass, so depth hypotheses t_k run from t_g to far, uniformly in inverse depth (64 by default). For each
hypothesis, the 8 neighbouring training frames (offsets +-2, 4, 6, 8) are warped to view i through the 3D point o +
t_k d, i.e. as if the pixel showed a static point at that depth.

    cost_k(u) = mean_j (1 - NCC_7x7(HP_j warped, P_k))        P_k = 20th percentile of {HP_i, HP_j warped}

HP is a high-pass luminance image (minus a Gaussian blur): the reflection adds a low-frequency, view-dependent layer,
and exposure changes shift the mean, which high-pass + NCC both ignore. The transmission depth is the arg min.

At that depth the warped colors (linear RGB) give
    T~(u) = 20th percentile of the warped frames and view i      (a min-composite: the additive reflection removed)
    r(u)  = mean_c |I_i(u) - median of the warped frames|        (how much the pixel disagrees with the transmission)
    c(u)  = exp(-(r / sigma)^2)

sigma is the 90th percentile of the same residual outside the glass, where Phase I's depth is warped instead and no
reflection exists, so c ~ 1 on pixels that move like the scene and c -> 0 where a reflection moves differently.
Pixels whose neighbours fall outside their images contribute fewer samples; with fewer than 3 valid samples the
pixel gets c = 1 and T~ = I (no evidence either way).
"""

import math

import torch
import torch.nn.functional as F

from utils.point_utils import camera_rays

LUMINANCE = torch.tensor([0.2126, 0.7152, 0.0722])


def high_pass(image, sigma=2.0):
    """(1, H, W) luminance minus its Gaussian blur."""
    gray = (image * LUMINANCE.to(image.device)[:, None, None]).sum(0, keepdim=True)
    radius = int(math.ceil(3 * sigma))
    x = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
    kernel = torch.exp(-x ** 2 / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    blurred = F.conv2d(F.pad(gray[None], (radius, radius, 0, 0), mode='replicate'), kernel[None, None, None, :])
    blurred = F.conv2d(F.pad(blurred, (0, 0, radius, radius), mode='replicate'), kernel[None, None, :, None])
    return gray - blurred[0]


def project(points, cam):
    """(..., 2) grid_sample coordinates in [-1, 1] and (...,) visibility of world points in camera `cam`."""
    camera = points @ cam.world_view_transform[:3, :3] + cam.world_view_transform[3, :3]
    z = camera[..., 2]
    u = camera[..., 0] / z.clamp_min(1e-8) * cam.fx + cam.cx  # continuous pixel coordinates (pixel i covers [i, i + 1))
    v = camera[..., 1] / z.clamp_min(1e-8) * cam.fy + cam.cy
    visible = (z > 1e-6) & (u >= 0) & (u <= cam.image_width) & (v >= 0) & (v <= cam.image_height)
    grid = torch.stack([u / cam.image_width * 2 - 1, v / cam.image_height * 2 - 1], -1)
    return grid, visible


def warp(image, grid, visible):
    """(C, ...) image sampled at grid (..., 2), NaN where not visible."""
    flat = grid.reshape(1, 1, -1, 2)
    sampled = F.grid_sample(image[None], flat, mode='bilinear', padding_mode='border', align_corners=False)[0, :, 0]
    sampled = sampled.reshape(image.shape[0], *grid.shape[:-1])
    return torch.where(visible[None], sampled, torch.full_like(sampled, float('nan')))


def nanquantile0(x, q, rows=64):
    """torch.nanquantile(x, q, dim=0) computed in chunks of `rows` rows (dim -2), so memory stays bounded."""
    return torch.cat([torch.nanquantile(x[..., i:i + rows, :], q, dim=0) for i in range(0, x.shape[-2], rows)], dim=-2)


def _box(x, size):
    return F.avg_pool2d(x[:, None], size, stride=1, padding=size // 2, count_include_pad=False)[:, 0]


def ncc_cost(stack, reference, size=7):
    """(N, H, W) stack, (H, W) reference -> (H, W) mean over valid members of 1 - NCC in size x size windows, and the
    number of valid members. NaN pixels of a member are excluded from it."""
    valid = ~torch.isnan(stack)
    a = torch.nan_to_num(stack)
    b = reference.expand_as(a) * valid
    weight = _box(valid.float(), size).clamp_min(1e-6)
    mean_a, mean_b = _box(a, size) / weight, _box(b, size) / weight
    cov = _box(a * b, size) / weight - mean_a * mean_b
    var_a = (_box(a * a, size) / weight - mean_a ** 2).clamp_min(0)
    var_b = (_box(b * b, size) / weight - mean_b ** 2).clamp_min(0)
    ncc = cov / (var_a * var_b).sqrt().clamp_min(1e-8)
    member = valid & (weight > 0.5)
    count = member.sum(0)
    cost = ((1 - ncc) * member).sum(0) / count.clamp_min(1)
    return cost, count


@torch.no_grad()
def plane_sweep(cam, neighbours, region, glass_distance, far, hypotheses=64, percentile=0.2, window=7):
    """
    Transmission depth by plane sweep for the pixels in `region` (H, W) bool of view `cam`, whose glass hit lies at
    `glass_distance` (H, W) along the unit ray. Returns, inside the bounding box of the region (y0, y1, x0, x1):
    distance (h, w) along the unit ray, cost (h, w), and `samples` (h, w) the number of valid warped members.
    """
    rows, cols = region.any(1).nonzero().flatten(), region.any(0).nonzero().flatten()
    y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    origin, rays = camera_rays(cam)
    direction = (rays / rays.norm(dim=-1, keepdim=True))[y0:y1, x0:x1]
    near = glass_distance[y0:y1, x0:x1].clamp_min(1e-3) * 1.001
    reference = high_pass(cam.original_linear)[0, y0:y1, x0:x1]
    neighbour_hp = [high_pass(other.original_linear) for other in neighbours]
    best_cost = torch.full(direction.shape[:2], float('inf'), device=direction.device)
    best_distance = near.clone()
    best_count = torch.zeros_like(best_cost, dtype=torch.long)
    for k in range(hypotheses):
        inverse = (1 / near) * (1 - k / max(hypotheses - 1, 1)) + (1 / far) * (k / max(hypotheses - 1, 1))
        distance = 1 / inverse
        points = origin + distance[..., None] * direction
        members = [reference]
        for other, hp in zip(neighbours, neighbour_hp):
            grid, visible = project(points, other)
            members.append(warp(hp, grid, visible)[0])
        stack = torch.stack(members)
        composite = nanquantile0(stack, percentile)
        composite = torch.nan_to_num(composite)
        cost, count = ncc_cost(stack[1:], composite, window)
        better = (cost < best_cost) & (count >= 2)
        best_cost = torch.where(better, cost, best_cost)
        best_distance = torch.where(better, distance, best_distance)
        best_count = torch.where(better, count, best_count)
    return {'box': (y0, y1, x0, x1), 'distance': best_distance, 'cost': best_cost, 'samples': best_count}


@torch.no_grad()
def warped_colors(cam, neighbours, distance, box):
    """(N + 1, 3, h, w) view `cam`'s colors and its neighbours' colors warped through the points at `distance`."""
    y0, y1, x0, x1 = box
    origin, rays = camera_rays(cam)
    direction = (rays / rays.norm(dim=-1, keepdim=True))[y0:y1, x0:x1]
    points = origin + distance[..., None] * direction
    members = [cam.original_linear[:, y0:y1, x0:x1]]
    for other in neighbours:
        grid, visible = project(points, other)
        members.append(warp(other.original_linear, grid, visible))
    return torch.stack(members)


def residual_and_target(stack, percentile=0.2):
    """(residual (h, w), target (3, h, w), valid neighbour count (h, w)) from warped_colors' stack."""
    neighbours = stack[1:]
    count = (~torch.isnan(neighbours[:, 0])).sum(0)
    median = torch.nan_to_num(nanquantile0(neighbours, 0.5))
    residual = (stack[0] - median).abs().mean(0)
    target = torch.nan_to_num(nanquantile0(stack, percentile), 0.0)
    return residual, target, count


def neighbours_for(cameras, index, offsets=(-8, -6, -4, -2, 2, 4, 6, 8)):
    return [cameras[index + k] for k in offsets if 0 <= index + k < len(cameras)]


@torch.no_grad()
def sweep_view(cam, neighbours, geometry, phase_depth, phase_alpha, far, hypotheses=64, percentile=0.2, window=7):
    """
    Plane sweep, target and confidence for one view. geometry: first_hit of the view (glass pixels with weight > 0);
    phase_depth / phase_alpha (H, W): Phase I's direct-pass depth (camera z) and alpha, for sigma outside the glass.
    Returns None without glass, else the crop box and float16 crops: depth (camera z), confidence, target (linear RGB),
    region, plus sigma and summary statistics.
    """
    region = geometry['visible'] & (geometry['weight'] > 0)
    if not region.any() or len(neighbours) < 2:
        return None
    _, rays = camera_rays(cam)
    lengths = rays.norm(dim=-1)
    swept = plane_sweep(cam, neighbours, region, geometry['distance'], far, hypotheses, percentile, window)
    box = swept['box']
    y0, y1, x0, x1 = box
    stack = warped_colors(cam, neighbours, swept['distance'], box)
    residual, target, count = residual_and_target(stack, percentile)
    # sigma: the same residual outside the glass, with Phase I's depth (no reflection there).
    outside = ~region & (phase_alpha > 0.5) & (phase_depth > 0) & cam.valid_mask[0]
    full_box = (0, cam.image_height, 0, cam.image_width)
    outside_stack = warped_colors(cam, neighbours, phase_depth * lengths, full_box)
    outside_residual, _, outside_count = residual_and_target(outside_stack, percentile)
    reference = outside_residual[outside & (outside_count >= 3)]
    sigma = float(torch.quantile(reference[torch.randperm(len(reference), device=reference.device)[:200000]], 0.9)) if len(reference) > 100 else 0.05
    sigma = max(sigma, 1e-3)
    confidence = torch.exp(-(residual / sigma) ** 2)
    evidence = count >= 3
    inside = region[y0:y1, x0:x1]
    confidence = torch.where(evidence & inside, confidence, torch.ones_like(confidence))
    target = torch.where((evidence & inside)[None], target, cam.original_linear[:, y0:y1, x0:x1])
    depth = swept['distance'] / lengths[y0:y1, x0:x1]
    return {'box': box, 'depth': depth.half().cpu(), 'confidence': confidence.half().cpu(), 'target': target.half().cpu(),
            'region': inside.cpu(), 'sigma': sigma, 'mean_confidence': float(confidence[inside].mean()),
            'low_confidence': float((confidence[inside] < 0.5).float().mean()), 'evidence': float(evidence[inside].float().mean())}
