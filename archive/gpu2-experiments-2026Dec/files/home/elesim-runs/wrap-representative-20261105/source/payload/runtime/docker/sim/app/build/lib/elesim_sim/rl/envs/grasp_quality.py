"""Training-only planar contact quality, independent of C/S curvature signs."""
from __future__ import annotations

import math
import torch


def antipodal_quality(points, hits, centre, axis, *, mu: float):
    """Best opposing contact pair's normalized friction-cone margin.

    Points are simultaneous force-weighted contact locations, one per arm
    link. Two contacts from the same link cannot form a pair. This is a dense
    training signal for a cylinder, not a 3-D force/lift success certificate.
    """
    if points.shape[1] < 2:
        return torch.zeros(points.shape[0], device=points.device)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    relative = points - centre.unsqueeze(1)
    planar = relative - (relative * axis.unsqueeze(1)).sum(-1, keepdim=True) * axis.unsqueeze(1)
    normals = -planar / planar.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    chord = planar.unsqueeze(1) - planar.unsqueeze(2)  # point_j - point_i
    length = chord.norm(dim=-1)
    direction = chord / length.unsqueeze(-1).clamp_min(1e-9)
    first = (normals.unsqueeze(2) * direction).sum(-1)
    second = -(normals.unsqueeze(1) * direction).sum(-1)
    cosine = torch.minimum(first, second)
    valid = hits.unsqueeze(1) & hits.unsqueeze(2) & (length > 1e-6)
    threshold = 1.0 / math.sqrt(1.0 + mu * mu)
    margin = ((cosine - threshold) / (1 - threshold)).clamp(0, 1)
    return torch.where(valid, margin, torch.zeros_like(margin)).amax(dim=(1, 2))
