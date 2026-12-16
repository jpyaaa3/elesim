"""Compare the worker's collision decisions and FP64 point transforms to the CPU model."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def kernels():
    for package in ("torch", "triton"):
        if importlib.util.find_spec(package) is None:
            pytest.skip(f"segment CUDA kernels require {package}")
    import torch
    import triton
    if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("run on CUDA or with TRITON_INTERPRET=1")
    return torch, triton


def test_batch_matches_cpu_paths_and_gaps(kernels):
    torch, _ = kernels
    from elesim_pilot.robot.arm.see_segment_cuda import SegmentBatch
    model = Path(__file__).resolve().parents[6] / "payload/data/models/planning/zed-mini"
    guard = SegmentBatch(model, (0., 0., 0., 0.), 0.003, True,
                         device="cuda" if torch.cuda.is_available() else "cpu")
    a = [-.099556398, -1.255434762, -.032922010, .245916184]
    b = [-.072134523, 1.56294877, .499892105, -.361728809]
    folded = [-.1, 0., .628, .628]
    starts = [np.zeros(4), a, a, folded]
    goals = [np.zeros(4), b, a, folded]
    gaps, minima, _ = guard.gaps(np.array(starts))
    expected = np.stack([guard.arm.pair_clearances(q) - guard.arm.required_gap for q in starts])
    np.testing.assert_allclose(gaps.cpu().numpy(), expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(minima, expected.min(axis=1), rtol=1e-11, atol=1e-12)
    decisions, _, _ = guard.certify(starts, goals)
    assert len(decisions) == len(starts)
    for start, goal, decision in zip(starts, goals, decisions):
        assert decision["accepted"] == guard.arm.certify_segment(start, goal)["accepted"]


def test_point_and_clearance_kernels_with_distinct_rows(kernels):
    torch, triton = kernels
    from elesim_pilot.robot.arm.see_segment_cuda import _place_points, _clearances
    device = "cuda" if torch.cuda.is_available() else "cpu"
    points = torch.tensor([[.25, 0, 0], [0., 0, 0], [.25, 0, 0], [0., 0, 0]],
                          device=device, dtype=torch.float64)
    owners = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=device)
    transforms = torch.eye(4, dtype=torch.float64, device=device)[:3].repeat(2, 2, 1, 1)
    transforms[0, 1, 0, 3] = .35
    transforms[1, 0, 0, 0] = -1.
    placed = torch.empty((2, 4, 3), dtype=torch.float64, device=device)
    _place_points[(2, triton.cdiv(4, 8))](points, owners, transforms, placed, 4, 2, 8, enable_fp_fusion=False)
    np.testing.assert_allclose(placed[:, :, 0].cpu(), [[.25,.35,.25,.35],[-.25,0,-.25,0]])
    ranges = torch.tensor([[0,1,0,1,1,1]], dtype=torch.int32, device=device)
    radii = torch.tensor([.02,.01], dtype=torch.float64, device=device)
    bounds = torch.tensor([.08,.08], dtype=torch.float64, device=device)
    required = torch.tensor([.07], dtype=torch.float64, device=device)
    result = torch.empty((2,1), dtype=torch.float64, device=device)
    edges = torch.empty_like(result, dtype=torch.bool)
    _clearances[(2,1)](placed, radii, bounds, ranges, required, result, edges,
                       4, 2, 1, 8, enable_fp_fusion=False)
    np.testing.assert_allclose(result.cpu(), [[0.], [.15]], atol=1e-12)
    np.testing.assert_array_equal(edges.cpu(), [[True], [False]])
