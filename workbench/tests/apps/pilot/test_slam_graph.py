"""Pose graph conventions, gauge fixing, and rejection of inconsistent loops."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_pilot.slam.graph import Edge, optimize_poses, optimize_poses_with_loops


def _pose(t, xyz):
    out = np.eye(4)
    out[:3, 3] = t
    out[:3, :3] = Rotation.from_euler("xyz", xyz, degrees=True).as_matrix()
    return out


def test_directed_edges_use_body_axes_and_leave_anchor_unchanged():
    first = _pose([2., -.8, .3], [-19., 13., 170.])
    motion = _pose([.4, .2, -.1], [25., -18., 17.])
    second = first @ motion
    poses = np.stack([first, second @ _pose([.02, -.01, .03], [-4., 3., 7.])])
    before = poses.copy()
    result = optimize_poses(poses, [Edge(1, 0, np.linalg.inv(motion))])
    np.testing.assert_array_equal(result[0], first)
    np.testing.assert_allclose(result[1], second, atol=1e-7)
    np.testing.assert_array_equal(poses, before)


def _drifting_chain():
    delta = _pose([.105, .002, 0.], [0., 0., .20])
    poses = [np.eye(4)]
    for _ in range(12):
        poses.append(poses[-1] @ delta)
    edges = [Edge(i, i + 1, delta) for i in range(12)]
    recorded = _pose([1.2, 0., 0.], [0., 0., 0.])
    edges.append(Edge(0, 12, recorded, loop=True))
    return np.stack(poses), edges, recorded


def test_loop_reduces_rotational_and_translation_drift_along_the_trajectory():
    poses, edges, target = _drifting_chain()
    result = optimize_poses(poses, edges)
    for component in ((slice(3), 3), (slice(3), slice(3))):
        before = np.linalg.norm(poses[-1][component] - target[component])
        after = np.linalg.norm(result[-1][component] - target[component])
        assert after < .20 * before
    assert 0.59 < result[6, 0, 3] < .62


def test_gross_false_loop_cannot_distort_an_otherwise_consistent_chain():
    poses, edges, _ = _drifting_chain()
    false_loop = Edge(0, 12, _pose([4., 0., .5], [0., 0., 170.]),
                      translation_sigma=.001, rotation_sigma=.001, loop=True)
    result = optimize_poses(poses, [*edges[:-1], false_loop])
    np.testing.assert_allclose(result, poses)


def test_moderate_loop_conflict_is_downweighted_as_one_observation():
    # Within the gross gate. An ordinary unweighted average would shift by 75 mm.
    delta = _pose([.15, 0., 0.], [0., 0., 0.])
    result = optimize_poses([np.eye(4)] * 2, [
        Edge(0, 1, np.eye(4)), Edge(np.uint32(1), np.uint32(0), delta, loop=True)])
    assert -.05 < result[1, 0, 3] < -.01


def test_anchoring_and_connectivity_after_gating():
    identity = np.eye(4)
    np.testing.assert_array_equal(optimize_poses([identity], []), identity[None])
    with pytest.raises(ValueError, match="disconnected"):
        optimize_poses([identity] * 3, [Edge(1, 2, identity)])
    with pytest.raises(ValueError, match="disconnected"):
        optimize_poses([identity] * 2, [Edge(0, 1, _pose([3, 0, 0], [0, 0, 0]), loop=True)])
    with pytest.raises(ValueError):
        optimize_poses([identity] * 2, [Edge(0, 2, identity)])
    with pytest.raises(ValueError):
        optimize_poses([np.zeros((4, 4))], [])
    with pytest.raises(ValueError):
        optimize_poses([], [])


@pytest.mark.parametrize("values", [
    (0, 0, np.eye(4)), (-1, 0, np.eye(4)), (0.5, 1, np.eye(4)),
    (0, 1, np.diag([1, -1, 1, 1])), (0, 1, np.eye(4), 0.),
    (0, 1, np.eye(4), .1, np.nan), (0, 1, np.eye(4), .1, .1, "false"),
])
def test_bad_edges_are_rejected(values):
    with pytest.raises(ValueError):
        Edge(*values)


def test_used_loops_preserve_graph_order_and_direction_during_optimization():
    poses, edges, target = _drifting_chain()
    rejected = Edge(3, 11, _pose([5., 0., 0.], [0., 0., 0.]), loop=True)
    reverse = Edge(12, 0, np.linalg.inv(target), loop=True)
    result, loops = optimize_poses_with_loops(poses, [*edges, rejected, reverse])
    assert loops == [(0, 12), (12, 0)]
    assert abs(result[-1, 0, 3]-target[0, 3]) < abs(poses[-1, 0, 3]-target[0, 3])
    _, empty = optimize_poses_with_loops([np.eye(4)], [])
    assert empty == []


def test_saved_loops_come_from_the_single_graph_gate_and_use_node_indices(tmp_path, monkeypatch):
    from elesim_pilot.slam import graph
    from elesim_pilot.slam.recording import Observation, write_recording
    from elesim_pilot.slam.replay import save_result
    from elesim_pilot.slam.tracker import Tracker

    class Wrist:
        digest = "test-calibration"

        def __call__(self, q):
            return np.eye(4)

    frames = [Observation(seq, 1.+i*.1, np.zeros(4), np.zeros((16, 16, 3), np.uint8),
                          np.eye(3), np.ones((16, 16), np.float32))
              for i, seq in enumerate((7, 13, 20))]
    sensors = tmp_path/"sensors"
    meta = write_recording(sensors, frames, source="fixture", boot="trial", calibration=Wrist.digest,
                           baseline_m=None, T_BL=None)
    tracker = Tracker(Wrist(), meta, "fixed")
    for frame in frames:
        tracker.push(frame)
    # The accepted loop has zero residual, so the solver returns its initial poses.
    tracker.edges.extend([Edge(0, 2, _pose([3., 0., 0.], [0., 0., 0.]), loop=True),
                          Edge(2, 0, np.eye(4), loop=True)])
    tracker.loops.extend([(0, 2), (2, 0)])
    gate = graph._accepted
    calls = []

    def counted(poses, edges):
        calls.append(1)
        return gate(poses, edges)

    monkeypatch.setattr(graph, "_accepted", counted)
    summary = save_result(tracker, sensors, tmp_path/"map", meta)
    assert len(calls) == 1
    assert summary["accepted_loops"] == tracker.accepted_loops == [(2, 0)]
    report = json.loads((tmp_path/"map/report.json").read_text())
    assert report["loop_candidates"] == [[0, 2], [2, 0]]
    assert report["accepted_loops"] == [[2, 0]]
