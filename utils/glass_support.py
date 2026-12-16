"""
Voted glass support on a plane (Step 3 of docs/improvement_plan.md): the finite extent S_k of glass plane k stored as a
boolean grid in plane coordinates, plus the soft-gating band around it.

Plane k: n^T x + d = 0, an origin o on the plane and two orthonormal in-plane axes A (2, 3). A point x on the plane has
plane coordinates c = A (x - o); its cell is floor((c - lo) / cell), column along A[0], row along A[1]. `grid` holds the
voted support (non-convex, holes allowed); `band` is the support dilated by `band_cells`, where pixels may get a
reflection weighted by Phase I's glass map (soft gating).

Records (JSON) carry the grid as packed bits: {'shape': [rows, cols], 'bits': base64}.
"""

import base64

import numpy as np
import torch
import torch.nn.functional as F


def plane_axes(normal):
    """(2, 3) orthonormal axes spanning the plane with unit `normal` (deterministic)."""
    helper = F.one_hot(torch.argmin(normal.abs()), 3).to(normal)
    u = F.normalize(torch.cross(normal, helper, dim=0), dim=0)
    return torch.stack([u, torch.cross(normal, u, dim=0)])


def encode_grid(grid):
    grid = np.asarray(grid, dtype=bool)
    return {'shape': list(grid.shape), 'bits': base64.b64encode(np.packbits(grid, axis=None).tobytes()).decode('ascii')}


def decode_grid(record):
    rows, cols = record['shape']
    bits = np.frombuffer(base64.b64decode(record['bits']), dtype=np.uint8)
    return np.unpackbits(bits, count=rows * cols).astype(bool).reshape(rows, cols)


def dilate(grid, radius):
    """Square dilation of a (H, W) bool tensor by `radius` cells."""
    if radius <= 0:
        return grid
    return F.max_pool2d(grid[None, None].float(), 2 * radius + 1, stride=1, padding=radius)[0, 0] > 0


def erode(grid, radius):
    return ~dilate(~grid, radius) if radius > 0 else grid


def close(grid, radius=1):
    """Morphological closing: fills gaps up to 2 * radius cells (pixel gaps between views' votes)."""
    return erode(dilate(grid, radius), radius)


def band_radius(grid, fraction):
    """The band width in cells: `fraction` of the larger side of the support's bounding box, at least one cell."""
    rows, cols = grid.any(1).nonzero().flatten(), grid.any(0).nonzero().flatten()
    if len(rows) == 0:
        return 0
    size = max(int(rows[-1] - rows[0]) + 1, int(cols[-1] - cols[0]) + 1)
    return max(1, int(round(fraction * size)))


def cell_index(points, patch):
    """(..., 2) long cell indices (row, col) of points on the plane of a grid patch, and whether they are in the grid."""
    coords = (points - patch['origin']) @ patch['axes'].T
    index = torch.floor((coords - patch['lo']) / patch['cell']).long()
    rows, cols = patch['grid'].shape
    inside = (index[..., 1] >= 0) & (index[..., 1] < rows) & (index[..., 0] >= 0) & (index[..., 0] < cols)
    return torch.stack([index[..., 1].clamp(0, rows - 1), index[..., 0].clamp(0, cols - 1)], -1), inside


def lookup(points, patch, key='grid'):
    """(...,) bool: points on the plane that fall in the support (`grid`) or in the band (`band`)."""
    index, inside = cell_index(points, patch)
    return inside & patch[key][index[..., 0], index[..., 1]]


def support_record(normal, offset, origin, axes, cell, lo, grid, band_cells, **extra):
    """The JSON record of a grid patch (tensors or arrays in, lists out)."""
    as_list = lambda x: np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=float).tolist()  # noqa: E731
    grid = grid.detach().cpu().numpy() if torch.is_tensor(grid) else grid
    return {'normal': as_list(normal), 'offset': float(offset), 'origin': as_list(origin), 'axes': as_list(axes), 'cell': float(cell),
            'lo': as_list(lo), 'support': encode_grid(grid), 'band_cells': int(band_cells), **extra}


def grid_patch(record, normal, offset, device):
    """A validated grid patch: the plane (normal and offset already normalized) and its support and band tensors."""
    origin = torch.as_tensor(record['origin'], dtype=torch.float32, device=device)
    axes = torch.as_tensor(record['axes'], dtype=torch.float32, device=device)
    cell = float(record['cell'])
    if axes.shape != (2, 3) or not torch.isfinite(axes).all() or not np.isfinite(cell) or cell <= 0:
        raise ValueError('grid patch: invalid axes or cell size')
    if (axes @ normal).abs().max() > 1e-3 or abs(float(origin @ normal + offset)) > 1e-3 * max(1.0, float(origin.norm())):
        raise ValueError('grid patch: axes or origin do not lie in the plane')
    grid = torch.as_tensor(decode_grid(record['support']), device=device)
    if not grid.any():
        raise ValueError('grid patch: empty support')
    lo = torch.as_tensor(record['lo'], dtype=torch.float32, device=device)
    band = int(record.get('band_cells', 0))
    # Pad the array (only as much as needed, so a saved and reloaded patch does not grow) so the band fits in it.
    rows, cols = grid.any(1).nonzero().flatten(), grid.any(0).nonzero().flatten()
    top, left = max(0, band - int(rows[0])), max(0, band - int(cols[0]))
    bottom, right = max(0, band - (grid.shape[0] - 1 - int(rows[-1]))), max(0, band - (grid.shape[1] - 1 - int(cols[-1])))
    if top or bottom or left or right:
        grid = F.pad(grid[None, None].float(), (left, right, top, bottom))[0, 0] > 0
        lo = lo - torch.tensor([left, top], dtype=torch.float32, device=device) * cell
    return {'normal': normal, 'offset': offset, 'origin': origin, 'axes': axes, 'cell': cell, 'lo': lo, 'grid': grid,
            'band': dilate(grid, band), 'band_cells': band}
