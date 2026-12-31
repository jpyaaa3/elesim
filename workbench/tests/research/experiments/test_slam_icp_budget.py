"""Independent checks on the ICP comparison's graph and loss accounting."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam.graph import Edge
from elesim_pilot.slam.recording import Observation, write_recording
from workbench.research.experiments.slam import icp_budget
from workbench.research.experiments.slam.room import pose


def test_measurement_uses_relative_body_frames_and_keeps_false_loop_error():
    # A global offset and a rotated initial heading must cancel from the edge.
    origin = pose((6., -3., 2.), (0., 0., np.pi / 2))
    delta = pose((.3, -.4, .2), (0., 0., np.pi))
    poses = np.stack((origin, np.eye(4), origin @ delta, origin @ delta))
    displaced = delta @ pose((.03, .04, 0.), (0., 0., np.pi / 6))
    rows = icp_budget._measure_loops(poses, [
        dict(seq=[0, 2], delta=delta.tolist(), kind="revisit"),
        dict(seq=[0, 3], delta=displaced.tolist(), kind="recovery"),
    ])
    assert rows[0]["error_m"] == pytest.approx(0., abs=1e-12)
    assert rows[0]["error_deg"] == pytest.approx(0., abs=1e-5)
    assert rows[1]["error_m"] == pytest.approx(.05)
    assert rows[1]["error_deg"] == pytest.approx(30.)
    assert rows[1]["kind"] == "recovery"


def test_only_accepted_constraints_use_original_seq_and_both_recovery_edges_are_separate():
    seq = [0, 5, 9, 29, 50]
    tracker = SimpleNamespace(
        seq=seq, edges=[Edge(0, 1, np.eye(4)), Edge(0, 2, np.eye(4), loop=True),
                        Edge(2, 3, np.eye(4), loop=True), Edge(0, 3, np.eye(4), loop=True),
                        Edge(1, 4, np.eye(4), loop=True)],
        accepted_loops=[(2, 3), (0, 3), (1, 4)],
        recoveries=[dict(seq=29, previous_seq=9, keyframe_seq=0)])
    constraints = icp_budget._constraints(tracker)
    assert [(c["seq"], c["kind"]) for c in constraints] == [
        ([9, 29], "recovery"), ([0, 29], "recovery"), ([5, 50], "revisit")]
    tracker.edges.append(Edge(1, 4, np.eye(4), loop=True))
    with pytest.raises(ValueError, match="ambiguous"):
        icp_budget._constraints(tracker)


def test_total_loss_preserves_rejected_captures_and_omitted_denominator(tmp_path):
    frames = [Observation(i, 1. + i/15, lidar=np.array([[0., 0., 1.]], np.float32))
              for i in (0, 2)]
    meta = write_recording(tmp_path / "sensors", frames, source="fixture", boot="test",
                           calibration="wrist", baseline_m=None, T_BL=np.eye(4))
    dest = tmp_path / "comparison"
    row = icp_budget._estimate(tmp_path / "sensors", dest / "lidar",
                               SimpleNamespace(digest="wrist"), "6000")
    assert row["tracked"] == 0 and row["tracked_push"] is None
    assert row["received"] == row["push"]["samples"] == 2
    assert [i for i, reason in row["failures"]] == [0, 2]
    assert not (dest / "lidar/estimate.npz").exists()
    labels = tmp_path / "evaluation"
    labels.mkdir()
    schedule = dict(sensor_digest=meta["sha256"], expected=3, fps=15,
                    skipped=[1], events={}, name="interruptions", laser_returns_in_front=[])
    (labels / "schedule.json").write_text(json.dumps(schedule))
    icp_budget._evaluate(tmp_path, dest, row)
    assert row["expected"] == 3 and row["tracked"] == 0
    json.dumps(row, allow_nan=False)
    schedule["sensor_digest"] = "wrong"
    (labels / "schedule.json").write_text(json.dumps(schedule))
    with pytest.raises(ValueError, match="unrelated"):
        icp_budget._evaluate(tmp_path, dest, row)
