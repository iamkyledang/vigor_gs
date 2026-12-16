"""
Glass planes P from the Phase I interface geometry (Sec. 1: "S_k ... from known geometry or the Phase I interface
geometry"), for scenes whose glass geometry is not known. Step 3 of docs/improvement_plan.md (2026-11-23): K planes,
each with a voted support that may hold several disjoint panes; the cap and the acceptance count planes, not pieces.

1. View maps. On `support_views` training views, the frozen G_I gives the direct pass (depth, alpha) and the surface
   pass (occupancy only: surface depth, glass map). The training masks are used here, at extraction time only; test
   masks never are.
2. Static glass. A mask pixel is static glass when its Phase I surface point, projected into neighbouring training
   views, lands inside their masks in at least `static_vote` of the views that see it. Glass that moves (windows of
   passing cars) or that no single surface explains fails this test: it is left out of plane fitting and of the
   coverage check, and gets no reflection (a scope limit of fixed glass planes).
3. Samples. Glass samples: surface points of static glass pixels where G_I has a present, transparent surface (as
   before). Frame-ring samples: direct-pass depth on a thin ring just outside each mask boundary (frames and mullions
   are opaque and lie almost in the glass plane, so they pin down the depth of transparent glass).
4. Planes. Sequential RANSAC: hypotheses from glass triplets, scored by glass + ring inliers, refined with the normal
   from the glass inliers (SVD) and the offset from the median over glass and ring inliers (rings never tilt a plane).
   A plane within `plane_merge_angle` degrees and `plane_merge_offset` x extent of an accepted one is merged into it
   (one pane, or its two surfaces).
5. Support. Every view's rays are intersected with the plane where nothing opaque is in front of it (direct-pass
   depth test) and, for masked pixels, where Phase I's glass surface is not in front of it either. A masked pixel
   votes glass only where its glass surface lies on the plane (within 3 RANSAC thresholds); where its surface is
   behind the plane the ray crosses the plane in free space and votes not glass. Cells of a grid in plane coordinates
   (cell ~ one pixel at the median viewing distance) are glass when at least `support_vote` of the views that see
   them mark them glass (a view marks a cell when most of its seen pixels there are glass). The tolerance is per plane:
   `vote_spread` x the robust depth spread of its own RANSAC inliers, at most `vote_max` thresholds. Supports are exclusive: pixels already owned
   by an accepted plane vote not glass for later candidates, so each glass pixel belongs to one plane and Eq. (9)'s
   nearest-plane rule never cuts a pane into wedges (approved 2026-11-23). The grid is closed by one cell; the band for soft gating is `support_band` of its size.
6. Acceptance. A plane is kept when at least `plane_min_consistency` of the masked pixels in its support have Phase
   I's glass surface on it (self-consistency: rejects planes through edges or slicing a pane) and its support adds at
   least `plane_min_gain` of the static glass pixels not owned yet; up to `max_patches` planes. Rejected candidates
   are reported with the reason.
7. Quality. The planes are intersected with the rays of the views (the occlusion test included) and compared with the
   masks: coverage = |hits & static glass| / |static glass|, precision = |hits & mask| / |hits|.

Clean images and silhouettes do not determine the depth of transparent glass uniquely (Scope of the framework); the
fit residual and the mask agreement are checks, not ground truth. Curved glass needs known geometry.
"""

import math

import numpy as np
import torch

from utils.glass_geometry import first_hit
from utils.glass_support import band_radius, close, dilate, lookup, plane_axes, support_record
from utils.point_utils import camera_rays, depths_to_points


def sample_views(cameras, count=12):
    return cameras[::max(1, len(cameras) // count)]


# ---------------------------------------------------------------------------------------------- steps 1-3: maps, samples

@torch.no_grad()
def static_glass(cam, neighbours, surface_depth, surface_alpha, ratio):
    """(H, W) bool: masked pixels whose surface point lands in the neighbours' masks in >= `ratio` of the views that
    see it. Masked pixels without a Phase I surface cannot be tested and count as static."""
    mask = cam.glass_mask[0] & cam.valid_mask[0]
    tested = mask & (surface_alpha > 0.3) & (surface_depth > 0)
    if not neighbours or not tested.any():
        return mask
    points = depths_to_points(cam, surface_depth[..., None])[tested]
    seen = torch.zeros(len(points), device=points.device)
    inside = torch.zeros_like(seen)
    for other in neighbours:
        camera = points @ other.world_view_transform[:3, :3] + other.world_view_transform[3, :3]
        z = camera[:, 2].clamp_min(1e-8)
        u = torch.floor(camera[:, 0] / z * other.fx + other.cx).long()
        v = torch.floor(camera[:, 1] / z * other.fy + other.cy).long()
        visible = (camera[:, 2] > 1e-6) & (u >= 0) & (u < other.image_width) & (v >= 0) & (v < other.image_height)
        other_mask = other.glass_mask[0] & other.valid_mask[0]
        seen += visible.float()
        inside += (visible & other_mask[v.clamp(0, other.image_height - 1), u.clamp(0, other.image_width - 1)]).float()
    consistent = (seen == 0) | (inside >= ratio * seen)
    static = mask.clone()
    static[tested] = consistent
    return static


def neighbours_of(cameras, index, offsets=(-4, -2, 2, 4)):
    return [cameras[index + k] for k in offsets if 0 <= index + k < len(cameras)]


@torch.no_grad()
def view_maps(cameras, field, deformation, pipe, render, glass):
    """Step 1-2 for `glass.support_views` views: per view the maps that steps 3-7 need, kept on the CPU."""
    views = sample_views(cameras, glass.support_views)
    position = {id(cam): i for i, cam in enumerate(cameras)}
    maps = []
    for cam in views:
        out = render(cam, field, deformation, pipe, surface=True)
        mask = cam.glass_mask[0] & cam.valid_mask[0]
        static = static_glass(cam, neighbours_of(cameras, position[id(cam)]), out['surface_depth'][0], out['surface_alpha'][0], glass.static_vote)
        ring = dilate(mask, glass.ring_outer) & ~dilate(mask, glass.ring_inner) & cam.valid_mask[0] & (out['alpha'][0] >= 0.5) & (out['depth'][0] > 0)
        sample = static & (out['surface_alpha'][0] > 0.3) & (out['glass_map'][0] > 0.1) & (out['surface_depth'][0] > 0)
        maps.append({'cam': cam, 'depth': out['depth'][0].cpu(), 'alpha': out['alpha'][0].cpu(), 'surface_depth': out['surface_depth'][0].cpu(),
                     'surface_alpha': out['surface_alpha'][0].cpu(),
                     'mask': mask.cpu(), 'static': static.cpu(), 'ring': (ring if glass.frame_ring else torch.zeros_like(ring)).cpu(),
                     'sample': sample.cpu(), 'valid': cam.valid_mask[0].cpu()})
    return maps


def collect_samples(maps, per_view, seed=0):
    """(glass points, ring points) as numpy (N, 3) / (M, 3), a deterministic subsample of at most `per_view` each per view."""
    generator = torch.Generator(device='cpu').manual_seed(seed)
    glass, ring = [], []
    for m in maps:
        cam = m['cam']
        for key, depth, out in (('sample', 'surface_depth', glass), ('ring', 'depth', ring)):
            points = depths_to_points(cam, m[depth].cuda()[..., None])[m[key].cuda()]
            points = points[torch.isfinite(points).all(-1)].cpu()
            if len(points) > per_view:
                points = points[torch.randperm(len(points), generator=generator)[:per_view]]
            if len(points):
                out.append(points.numpy())
    stack = lambda parts: np.concatenate(parts).astype(np.float64) if parts else np.zeros((0, 3))  # noqa: E731
    return stack(glass), stack(ring)


# ---------------------------------------------------------------------------------------------- step 4: planes

def fit_plane(points):
    """(unit normal, offset, centroid) of the least-squares plane through points (SVD)."""
    centroid = points.mean(0)
    _, _, basis = np.linalg.svd(points - centroid, full_matrices=False)
    normal = basis[-1]
    return normal, -normal @ centroid, centroid


def fit_plane_with_ring(glass, ring):
    """
    (normal, offset, centroid): the normal from the glass samples alone (SVD), the offset the median of -n^T p over the
    glass and frame-ring points. Ring points can pin the depth of transparent glass but never tilt the plane (a ring
    on a reflective floor has a mirrored, virtual depth). Approved 2026-11-23.
    """
    normal, _, centroid = fit_plane(glass)
    points = np.concatenate([glass, ring]) if len(ring) else glass
    offset = float(np.median(-(points @ normal)))
    return normal, offset, centroid - (centroid @ normal + offset) * normal


def ransac_plane(glass, ring, threshold, rng, hypotheses=512):
    """
    The plane with the most glass + ring inliers among hypotheses drawn from glass triplets, refined twice on the
    glass and ring points within `threshold` (fit_plane_with_ring: normal from glass, offset from both). Returns
    (normal, offset, centroid, glass inliers, ring inliers).
    """
    triplets = glass[rng.integers(len(glass), size=(hypotheses, 3))]
    normals = np.cross(triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.maximum(lengths[:, None], 1e-12)
    offsets = -(normals * triplets[:, 0]).sum(-1)
    counts = np.zeros(hypotheses, int)
    for start in range(0, hypotheses, 64):  # bounded memory: 64 hypotheses x N points at a time
        block = slice(start, start + 64)
        for points in (glass, ring):
            if len(points):
                counts[block] += (np.abs(points @ normals[block].T + offsets[block]) < threshold).sum(0)
    counts[lengths < 1e-8] = 0
    normal, offset = normals[counts.argmax()], offsets[counts.argmax()]
    centroid = glass.mean(0)
    for _ in range(2):
        near_glass = glass[np.abs(glass @ normal + offset) < threshold]
        near_ring = ring[np.abs(ring @ normal + offset) < threshold] if len(ring) else ring
        if len(near_glass) < 3:
            break
        normal, offset, centroid = fit_plane_with_ring(near_glass, near_ring)
    return normal, offset, centroid, np.abs(glass @ normal + offset) < threshold, (np.abs(ring @ normal + offset) < threshold) if len(ring) else np.zeros(0, bool)


def same_plane(a, b, angle_degrees, offset_tolerance):
    """True when planes (normal, offset) a and b are within the angle and offset tolerances (either orientation)."""
    dot = float(a[0] @ b[0])
    sign = 1.0 if dot >= 0 else -1.0
    return abs(dot) >= math.cos(math.radians(angle_degrees)) and abs(a[1] - sign * b[1]) < offset_tolerance


# ---------------------------------------------------------------------------------------------- step 5: support

def _plane_rays(m, normal, offset, glass, epsilon, tolerance=None, owned=None):
    """
    For one view: (seen (H, W) bool, on_glass (H, W) bool, points (H, W, 3), distance (H, W)).

    seen: rays that meet the plane (not grazing, in front of the camera) where nothing opaque of the direct pass is in
    front of it, and, for masked pixels, where Phase I's glass surface (surface pass) is not in front of it either.
    on_glass: masked seen pixels whose glass surface lies on the plane (within `tolerance` along the ray). A masked
    pixel whose surface is behind the plane crosses it in free space: seen, not glass. Masked pixels without a Phase I
    surface are not seen. Without `tolerance` (or surface maps) every masked seen pixel counts as glass.
    This keeps the masked pixels of *other* glass faces (transparent, so never occluders) from voting glass for the
    empty extension of this plane (approved 2026-11-23).
    owned: (H, W) bool, pixels already owned by an accepted plane: seen, never glass (exclusive supports).
    """
    cam = m['cam']
    origin, rays = camera_rays(cam)
    lengths = rays.norm(dim=-1)
    direction = rays / lengths[..., None]
    denominator = direction @ normal
    safe = torch.where(denominator.abs() > 1e-8, denominator, torch.ones_like(denominator))
    distance = -(origin @ normal + offset) / safe
    depth, alpha = m['depth'].cuda(), m['alpha'].cuda()
    occluded = (alpha >= glass.occlusion_alpha) & (depth < distance / lengths * (1 - glass.occlusion_tolerance))
    seen = (denominator.abs() > 0.1) & (distance > epsilon) & m['valid'].cuda() & ~occluded
    mask = m['mask'].cuda()
    on_glass = seen & mask
    if tolerance is not None and 'surface_depth' in m:
        front, behind = tolerance if isinstance(tolerance, tuple) else (tolerance, tolerance)
        present = (m['surface_alpha'].cuda() > 0.3) & (m['surface_depth'].cuda() > 0)
        surface = m['surface_depth'].cuda() * lengths  # camera z -> distance along the unit ray
        on_plane = present & (surface >= distance - front) & (surface <= distance + behind)
        in_front = present & (surface < distance - front)
        seen = seen & ~(mask & (in_front | ~present))
        on_glass = seen & mask & on_plane
    if owned is not None:
        on_glass = on_glass & ~owned.cuda()
    return seen, on_glass, origin + distance[..., None] * direction, distance


@torch.no_grad()
def vote_support(normal, offset, centroid, maps, glass, epsilon=1e-4, max_cells=1500, tolerance=None, owned=None):
    """Step 5: the grid patch (dict of tensors, as glass_geometry.validate_patches makes) of one plane, or None.
    `tolerance`: distance along the ray within which Phase I's glass surface counts as on the plane (_plane_rays).
    `owned`: per map, the pixels owned by already accepted planes (they vote not glass)."""
    n = torch.as_tensor(normal, dtype=torch.float32, device='cuda')
    d = float(offset)
    axes = plane_axes(n)
    c = torch.as_tensor(centroid, dtype=torch.float32, device='cuda')
    origin = c - (c @ n + d) * n
    coordinates, footprints = [], []
    owned = owned or [None] * len(maps)
    for m, own in zip(maps, owned):  # pass 1: the extent of the glass hits and the size of a pixel on the plane
        _, hits, points, distance = _plane_rays(m, n, d, glass, epsilon, tolerance, own)
        if hits.any():
            coordinates.append(((points[hits] - origin) @ axes.T)[::7])
            footprints.append((distance[hits] / m['cam'].fx)[::7])
    if not coordinates:
        return None
    coordinates, footprints = torch.cat(coordinates), torch.cat(footprints)
    low, high = torch.quantile(coordinates, 0.005, dim=0), torch.quantile(coordinates, 0.995, dim=0)
    cell = float(footprints.median())
    margin = glass.support_band * float((high - low).max()) + 2 * cell
    low, high = low - margin, high + margin
    shape = torch.ceil((high - low) / cell).long()
    if int(shape.max()) > max_cells:
        cell *= float(shape.max()) / max_cells
        shape = torch.ceil((high - low) / cell).long()
    cols, rows = int(shape[0]), int(shape[1])
    seen_votes = torch.zeros(rows * cols, device='cuda')
    glass_votes = torch.zeros_like(seen_votes)
    for m, own in zip(maps, owned):  # pass 2: a cell is seen when a seen ray lands in it, glass when most of them are on glass
        seen, on_glass, points, _ = _plane_rays(m, n, d, glass, epsilon, tolerance, own)
        index = torch.floor(((points[seen] - origin) @ axes.T - low) / cell).long()
        inside = (index[:, 0] >= 0) & (index[:, 0] < cols) & (index[:, 1] >= 0) & (index[:, 1] < rows)
        flat = (index[:, 1] * cols + index[:, 0])[inside]
        seen_count = torch.bincount(flat, minlength=rows * cols)
        glass_count = torch.bincount(flat[on_glass[seen][inside]], minlength=rows * cols)
        seen_votes += (seen_count > 0).float()
        glass_votes += ((seen_count > 0) & (glass_count * 2 >= seen_count)).float()
    grid = (glass_votes >= glass.support_vote * seen_votes) & (seen_votes >= glass.support_min_views)
    grid = close(grid.reshape(rows, cols), 1)
    if not grid.any():
        return None
    band = band_radius(grid, glass.support_band)
    occupied_rows, occupied_cols = grid.any(1).nonzero().flatten(), grid.any(0).nonzero().flatten()
    r0, r1 = max(int(occupied_rows[0]) - band - 1, 0), min(int(occupied_rows[-1]) + band + 2, rows)
    c0, c1 = max(int(occupied_cols[0]) - band - 1, 0), min(int(occupied_cols[-1]) + band + 2, cols)
    grid = grid[r0:r1, c0:c1].contiguous()
    low = low + torch.tensor([c0, r0], device='cuda', dtype=torch.float32) * cell
    return {'normal': n, 'offset': torch.tensor(d, device='cuda'), 'origin': origin, 'axes': axes, 'cell': cell, 'lo': low,
            'grid': grid, 'band': dilate(grid, band), 'band_cells': band}


@torch.no_grad()
def support_hits(patch, m, glass, epsilon=1e-4):
    """(H, W) bool on the CPU: pixels of a view whose first opaque surface is this plane, inside its support."""
    seen, _, points, _ = _plane_rays(m, patch['normal'], float(patch['offset']), glass, epsilon)
    return (seen & lookup(points, patch)).cpu()


def depth_tolerance(inliers, normal, offset, threshold, glass):
    """
    The per-plane 'glass surface on the plane' tolerance: `vote_spread` x the robust spread (1.4826 MAD) of the
    residuals of the plane's own RANSAC inliers, clipped to [1, vote_max] RANSAC thresholds. Approved 2026-11-23
    (replaces a window over all samples, which other surfaces always pushed to the cap).
    """
    if glass.vote_spread <= 0:  # the default: a fixed tolerance of vote_max thresholds (chosen 2026-11-23, "v5")
        return glass.vote_max * threshold
    residual = inliers @ normal + offset
    if len(residual) < 10:
        return threshold
    spread = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    return float(np.clip(glass.vote_spread * spread, threshold, glass.vote_max * threshold))


@torch.no_grad()
def support_consistency(patch, maps, glass, tolerance, owned, epsilon=1e-4):
    """
    Share of the masked pixels in a plane's support (not owned by an accepted plane) whose Phase I glass surface lies
    on the plane. A plane fitted through a box edge, or slicing a pane at an angle, holds glass on it only along a line.
    """
    on = total = 0
    for m, own in zip(maps, owned):
        seen, on_glass, points, _ = _plane_rays(m, patch['normal'], float(patch['offset']), glass, epsilon, tolerance, own)
        inside = seen & lookup(points, patch) & m['mask'].cuda() & ~own.cuda()
        total += int(inside.sum())
        on += int((inside & on_glass).sum())
    return on / max(total, 1)


# ---------------------------------------------------------------------------------------------- steps 4-6

def extract_patches(cameras, field, deformation, pipe, glass, render, extent, seed=0):
    """
    Steps 1-6: (records, info). records: grid patch records (utils/glass_support.support_record), normals toward the
    cameras; info: sample counts, the static-glass share, accepted and rejected candidates, and `static` ({image_name:
    (H, W) bool}) for the quality check. Deterministic for a seed.
    """
    maps = view_maps(cameras, field, deformation, pipe, render, glass)
    glass_points, ring_points = collect_samples(maps, max(200, glass.plane_max_points // len(maps)), seed)
    info = {'samples': int(len(glass_points)), 'ring_samples': int(len(ring_points)), 'views': len(maps),
            'static_share': float(sum(int(m['static'].sum()) for m in maps) / max(sum(int(m['mask'].sum()) for m in maps), 1)),
            'static': {m['cam'].image_name: m['static'] for m in maps}, 'rejected': []}
    if len(glass_points) < glass.plane_min_inliers:
        raise RuntimeError(f'Phase I produced {len(glass_points)} static glass surface samples (need {glass.plane_min_inliers}): '
                           'supply known geometry with --glass_geometry, or train Phase I with the glass prior (--lambda_glass > 0)')
    rng = np.random.default_rng(seed)
    if len(glass_points) > glass.plane_max_points:
        glass_points = glass_points[rng.choice(len(glass_points), glass.plane_max_points, replace=False)]
    if len(ring_points) > glass.plane_max_points:
        ring_points = ring_points[rng.choice(len(ring_points), glass.plane_max_points, replace=False)]
    threshold = glass.plane_threshold * extent
    static_total = max(sum(int(m['static'].sum()) for m in maps), 1)
    accepted = []  # dicts: plane (normal, offset), glass / ring inlier points, tolerance, patch, gain

    def owned_by(plans):
        """Per view, the pixels owned by these planes (their support hits): exclusive supports."""
        owned = [torch.zeros_like(m['static']) for m in maps]
        for plan in plans:
            for i, m in enumerate(maps):
                owned[i] |= support_hits(plan['patch'], m, glass)
        return owned

    def vote(normal, offset, centroid, inliers, others):
        tolerance = depth_tolerance(inliers, normal, offset, threshold, glass)
        return vote_support(normal, offset, centroid, maps, glass, pipe.ray_epsilon, tolerance=tolerance, owned=owned_by(others)), tolerance

    remaining_glass, remaining_ring = glass_points, ring_points
    for _ in range(3 * glass.max_patches):
        if len(accepted) >= glass.max_patches or len(remaining_glass) < glass.plane_min_inliers:
            break
        normal, offset, centroid, glass_in, ring_in = ransac_plane(remaining_glass, remaining_ring, threshold, rng)
        if glass_in.sum() < glass.plane_min_inliers:
            break
        candidate = {'glass': remaining_glass[glass_in], 'ring': remaining_ring[ring_in] if len(remaining_ring) else remaining_ring}
        remaining_glass = remaining_glass[~glass_in]
        remaining_ring = remaining_ring[~ring_in] if len(remaining_ring) else remaining_ring
        partner = next((i for i, plan in enumerate(accepted)
                        if same_plane((normal, offset), plan['plane'], glass.plane_merge_angle, glass.plane_merge_offset * extent)), None)
        if partner is not None:  # step 4: the same pane (or its other surface): refit the accepted plane with both
            plan = accepted[partner]
            joined_glass, joined_ring = np.concatenate([plan['glass'], candidate['glass']]), np.concatenate([plan['ring'], candidate['ring']])
            normal, offset, centroid = fit_plane_with_ring(joined_glass, joined_ring)
            patch, tolerance = vote(normal, offset, centroid, joined_glass, accepted[:partner] + accepted[partner + 1:])
            if patch is not None:
                accepted[partner] = {**plan, 'plane': (normal, offset), 'glass': joined_glass, 'ring': joined_ring, 'patch': patch,
                                     'tolerance': tolerance, 'merged': plan.get('merged', 0) + 1}
            continue
        patch, tolerance = vote(normal, offset, centroid, candidate['glass'], accepted)  # pixels of accepted planes vote not glass
        if patch is None:
            info['rejected'].append({'normal': normal.tolist(), 'offset': float(offset), 'reason': 'no voted support'})
            continue
        owned = owned_by(accepted)
        consistency = support_consistency(patch, maps, glass, tolerance, owned, pipe.ray_epsilon) if glass.plane_min_consistency > 0 else None
        if consistency is not None and consistency < glass.plane_min_consistency:
            info['rejected'].append({'normal': normal.tolist(), 'offset': float(offset),
                                     'reason': f'consistency {consistency:.3f} < {glass.plane_min_consistency}'})
            continue
        new = sum(int((support_hits(patch, m, glass) & m['static'] & ~owned[i]).sum()) for i, m in enumerate(maps))
        gain = new / static_total
        if gain < glass.plane_min_gain:
            info['rejected'].append({'normal': normal.tolist(), 'offset': float(offset), 'reason': f'gain {gain:.4f} < {glass.plane_min_gain}'})
            continue
        accepted.append({'plane': (normal, offset), 'glass': candidate['glass'], 'ring': candidate['ring'], 'patch': patch, 'gain': gain,
                         'tolerance': tolerance, 'consistency': consistency})
    records = []
    for plan in accepted:
        p, (normal, offset) = plan['patch'], plan['plane']
        residual = np.abs(plan['glass'] @ normal + offset)
        records.append(support_record(p['normal'], p['offset'], p['origin'], p['axes'], p['cell'], p['lo'], p['grid'], p['band_cells'],
                                      inliers=int(len(plan['glass'])), ring_inliers=int(len(plan['ring'])), rmse=float(np.sqrt(np.mean(residual ** 2))),
                                      gain=float(plan['gain']), support_cells=int(p['grid'].sum()), merged=int(plan.get('merged', 0)),
                                      depth_tolerance=float(plan['tolerance']), consistency=plan.get('consistency')))
    info['accepted_planes'] = len(records)
    return orient_toward_cameras(records, np.stack([cam.camera_center.cpu().numpy() for cam in cameras])), info


def orient_toward_cameras(records, centers):
    """Flip each normal toward the side of the plane where most cameras are (the sign is otherwise arbitrary)."""
    for record in records:
        n, d = np.asarray(record['normal']), record['offset']
        if np.mean(centers @ n + d > 0) < 0.5:
            record['normal'], record['offset'] = (-n).tolist(), -d
    return records


@torch.no_grad()
def patch_quality(views, patches, epsilon, occlusion_for=None, static_for=None):
    """
    Step 7. `occlusion_for(cam)` returns the occlusion dict of first_hit, or None (literal Eq. 9). `static_for(cam)`
    returns the static-glass mask of the view (coverage is measured on it), or None for the whole mask.
    """
    intersection = predicted = annotated = hit_mask = 0
    for cam in views:
        hits = first_hit(cam, patches, epsilon, occlusion_for(cam) if occlusion_for else None)['visible']
        valid, mask = cam.valid_mask[0], cam.glass_mask[0]
        static = static_for(cam) if static_for else None
        static = mask & valid if static is None else static.to(mask.device)
        intersection += int((hits & static).sum())
        hit_mask += int((hits & mask & valid).sum())
        predicted += int((hits & valid).sum())
        annotated += int(static.sum())
    return {'coverage': intersection / max(annotated, 1), 'precision': hit_mask / max(predicted, 1), 'views': len(views)}
