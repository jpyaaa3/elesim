"""Exercise offline constraints on sensor-only LiDAR recordings."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_pilot.slam import lidar_refinement as refine
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.replay import replay, save_result
from elesim_pilot.slam.tracker import Tracker


_WRIST = SimpleNamespace(digest="fixture")


def _scans(n):
    u, v = np.indices((14, 14)).reshape(2, -1) * .1
    face = np.column_stack((u, v, np.full_like(u, 2.)))
    cloud = np.concatenate([np.roll(face, axis, axis=1) for axis in range(3)])
    return [Observation(23+i, 1+i*.10, lidar=cloud-[i*.011, 0, 0]) for i in range(n)]


def _record(root, scans):
    mount = np.eye(4)
    mount[:3, 3] = [.12, -.07, .19]
    write_recording(root, scans, source="fixture", boot="test", calibration=_WRIST.digest,
                    baseline_m=None, T_BL=mount)
    meta, readings = read_recording(root)
    tracker = Tracker(_WRIST, meta, "lidar")
    for reading in readings:
        tracker.push(reading)
    return tracker, meta


def test_real_motion_and_revisits_are_distinct_from_short_links(tmp_path):
    path = tmp_path / "sensors"
    tracker, meta = _record(path, _scans(17))
    assert tracker.loops
    original = tracker.edges.copy()
    raw = np.stack(tracker.poses)
    refine.refine_lidar(tracker, path, meta)
    corrected = tracker.optimized()
    assert original == tracker.edges
    np.testing.assert_array_equal(raw, tracker.poses)
    pairs = [(i, j) for j in range(17) for i in (j-2, j-4, j-8) if i >= 0]
    assert tracker.lidar_refinement["used"] == pairs
    assert tracker.accepted_loops == tracker.loops
    assert tracker.lidar_refinement["sensor_digest"] == meta["sha256"]
    np.testing.assert_allclose(corrected[:, 0, 3], np.arange(17)*.011, atol=1e-5)
    with pytest.raises(ValueError, match="unrefined"):
        refine.refine_lidar(tracker, path, meta)
    with pytest.raises(ValueError, match="finalized"):
        tracker.push(_scans(18)[-1])


def test_optional_replay_and_zero_links(tmp_path):
    path = tmp_path / "sensors"
    _record(path, _scans(1))
    baseline = replay(path, tmp_path / "control", _WRIST, "lidar")
    result = replay(path, tmp_path / "graph", _WRIST, "lidar", refine_lidar=True)
    assert result.pop("lidar_refinement")["used"] == []
    assert baseline == result
    with pytest.raises(ValueError, match="LiDAR tracking"):
        replay(path, tmp_path / "rgbd", _WRIST, "rgbd", refine_lidar=True)


def test_identity_and_failed_second_read_are_atomic(tmp_path):
    path = tmp_path / "sensors"
    tracker, meta = _record(path, _scans(5))
    with pytest.raises(ValueError, match="identity"):
        refine.refine_lidar(tracker, path, dict(meta, sha256="0"*64))
    final = tracker.stamps[-1]
    tracker.stamps[-1] += .01
    with pytest.raises(ValueError, match="scan time"):
        refine.refine_lidar(tracker, path, meta)
    assert tracker.lidar_refinement is None and not tracker.local_lidar_edges
    tracker.stamps[-1] = final
    refine.refine_lidar(tracker, path, meta)
    with pytest.raises(ValueError, match="changed after"):
        save_result(tracker, path, tmp_path / "bad", dict(meta, sha256="0"*64))
    assert not (tmp_path / "bad").exists()


def test_dropped_seq_breaks_window_even_with_continuous_timestamps(tmp_path):
    path = tmp_path / "sensors"
    scans = _scans(6)
    scans[3:] = [replace(s, seq=s.seq+2) for s in scans[3:]]
    tracker, meta = _record(path, scans)
    refine.refine_lidar(tracker, path, meta)
    assert [(e.i, e.j) for e in tracker.local_lidar_edges] == [(0, 2), (3, 5)]


def test_window_cannot_exceed_one_second(tmp_path):
    path = tmp_path / "sensors"
    tracker, meta = _record(path, [replace(s, stamp=1+.6*i) for i, s in enumerate(_scans(4))])
    refine.refine_lidar(tracker, path, meta)
    assert len(tracker.poses) == 4
    assert not tracker.local_lidar_edges


@pytest.mark.parametrize("veto", ["fit", "prior", "overlap"])
def test_link_vetoes(tmp_path, monkeypatch, veto):
    path = tmp_path / "sensors"
    tracker, meta = _record(path, _scans(3))

    def align(a, b, prior):
        delta = prior.copy()
        delta[0, 3] += {"fit": .021, "prior": np.sign(prior[0, 3])*.08, "overlap": 0}[veto]
        return delta

    monkeypatch.setattr(tracker, "_align", align)
    monkeypatch.setattr(tracker, "_overlap", lambda *_: veto != "overlap")
    refine.refine_lidar(tracker, path, meta)
    assert tracker.lidar_refinement["rejected"] == {veto: 1}
    assert not tracker.local_lidar_edges


def test_timed_masked_scan_retains_only_bounded_valid_deskewed_returns():
    scan = _scans(1)[0]
    mask = np.arange(len(scan.lidar)) % 2 == 0
    returns = scan.lidar.copy()
    returns[~mask] = 100
    offsets = np.full(len(mask), .02)
    offsets[~mask] = -.02
    frame = replace(scan, lidar=returns, lidar_valid=mask, point_time_s=offsets)
    tracker = SimpleNamespace(G=np.eye(4), stamps=[1., 1.1], icp_points=230)
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, 0, 3] = .10
    sample = refine._snapshot(frame, tracker, poses, 0)
    assert sample.frame.lidar is None and sample.frame.point_time_s is None
    assert len(sample.cloud) == 230 and not sample.cloud.flags.writeable
    expected = refine.IcpCloud(returns[mask]+[.02, 0, 0], max_points=230)
    np.testing.assert_allclose(sample.cloud, expected.xyz, atol=1e-8)


def test_partial_tracking_cannot_be_mistaken_for_completed_pass(tmp_path):
    path = tmp_path / "sensors"
    scans = _scans(5)
    scans[2] = replace(scans[2], lidar=scans[2].lidar[:2])
    tracker, meta = _record(path, scans)
    assert len(tracker.failures) == 1
    partial = Tracker(_WRIST, meta, "lidar")
    partial.push(scans[0])
    with pytest.raises(ValueError, match="incomplete"):
        refine.refine_lidar(partial, path, meta)
    refine.refine_lidar(tracker, path, meta)
    assert not tracker.local_lidar_edges


def test_cycle_must_close_in_both_coordinate_frames(tmp_path, monkeypatch):
    path = tmp_path / "sensors"
    tracker, _ = _record(path, _scans(3))
    forward, residual = np.eye(4), np.eye(4)
    forward[0, 3] = .44
    residual[:3, :3] = refine.Rotation.from_rotvec([0, 0, .024]).as_matrix()
    residual[1, 3] = .034
    reverse = refine.inverse(forward) @ residual
    solutions = iter((forward, reverse))
    monkeypatch.setattr(tracker, "_align", lambda *_: next(solutions))
    monkeypatch.setattr(tracker, "_overlap", lambda *_: True)
    assert refine._within(forward @ reverse, .035, .025)
    assert not refine._within(reverse @ forward, .035, .025)
    counts = {"fit": 0}
    assert refine._constraint(tracker, None, None, forward, 0, 2, counts) is None
    assert counts["fit"] == 1
