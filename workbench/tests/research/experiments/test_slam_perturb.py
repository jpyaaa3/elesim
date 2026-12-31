"""Development fixture invariants, including failed and omitted captures."""
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording, write_recording, Observation
from elesim_pilot.slam.replay import replay
from workbench.research.experiments.slam import perturb, perturb_rooms as rooms
from workbench.research.experiments.slam.perturb_admission import admission


DATA = Path(__file__).resolve().parents[4] / "payload/data"


def test_reverse_pairs_are_opposite_and_duplicate_assignments_are_false():
    count, events = rooms._schedule("blind_turn")
    poses = np.stack([rooms._poses("blind_turn", i, count)[0] for i in range(count)])
    loops = perturb._loops(dict(events=events), poses, [[0, 55]])
    assert len(loops["exact_reverse_pairs"]) == 6
    assert len(loops["missed_reverse_pairs"]) == 5
    count, events = rooms._schedule("duplicate_room")
    a, _, first = rooms._poses("duplicate_room", 0, count)
    b, _, second = rooms._poses("duplicate_room", 315, count)
    np.testing.assert_allclose(a, b, atol=1e-12)
    assert np.linalg.norm((first @ a - second @ b)[:3, 3]) == pytest.approx(8)
    loops = perturb._loops(dict(events=events), None, [[0, 315], [310, 320]])
    assert loops["cross_room_false_edges"] == [[0, 315]]


def test_availability_preserves_complete_outages_and_terminal_loss():
    stats = perturb._availability(9, 2, np.array([0, 1, 5, 6]), np.arange(9),
                                  {"gap": (2, 5), "tail": (7, 9)})
    assert stats["fraction"] == 4/9 and stats["longest_loss_s"] == 1.5
    assert stats["losses"][0]["first_error_m"] == 5
    assert stats["losses"][1]["first_error_m"] is None
    assert stats["events"]["gap"]["tracked"] == 0
    assert stats["events"]["tail"]["first_after_delay_s"] is None
    assert stats["resumptions"] == 1


def _sparse_trial(root, *, seq=None, camera_seq=None):
    labels, output = root / "evaluation", root / "lidar"
    labels.mkdir()
    output.mkdir()
    poses = np.repeat(np.eye(4)[None], 6, axis=0)
    poses[:, 0, 3] = np.arange(6)
    np.savez(labels / "truth.npz", bodies=poses, cameras=poses)
    schedule = dict(name="interruptions", expected=6, fps=15, sensor_digest="session",
                    skipped=[2], events={}, laser_returns_in_front=[])
    (labels / "schedule.json").write_text(json.dumps(schedule))
    body_indices = [0, 1, 3, 4]
    if seq is None:
        seq = np.array(body_indices, dtype=np.uint64)
    if camera_seq is None:
        camera_seq = np.array([1, 3, 4], dtype=np.uint64)
    report = dict(sensor_digest="session", frames=5, tracked=4,
                  camera_nodes=len(camera_seq), failed=[[5, "lost"]])
    (output / "report.json").write_text(json.dumps(report))
    (output / "accepted_loops.json").write_text("[]")
    # Body and camera have the same offset. The first available camera has
    # a real 3 cm residual which independent camera alignment would hide.
    poses[:, 0, 3] -= 4.
    body = poses[body_indices]
    cameras = poses[[1, 3, 4][:len(camera_seq)]]
    cameras[:, 0, 3] += .03
    np.savez(output / "estimate.npz", seq=seq, bodies=body, uncorrected_bodies=body,
             cameras=cameras, camera_seq=camera_seq)
    return labels, output


def test_sparse_camera_keeps_body_gauge_and_no_rpe_across_gaps(tmp_path):
    row = perturb.evaluate(*_sparse_trial(tmp_path))
    assert row["availability"]["fraction"] == 4/6
    assert row["tracked_of_received"] == 4/5
    assert row["body"]["ate_rmse_m"] == 0
    assert row["body"]["rpe_pairs"] == 2
    camera = row["camera"]
    assert camera["first_seq"] == 1 and camera["tracked"] == 3
    assert camera["coverage"] == .5 and camera["max_gap_frames"] == 1
    assert camera["ate_rmse_m"] == pytest.approx(.03)
    assert camera["rpe_pairs"] == 1 and camera["endpoint_m"] is None


def test_full_camera_loss_does_not_erase_body_trajectory(tmp_path):
    row = perturb.evaluate(*_sparse_trial(tmp_path, camera_seq=np.array([], dtype=np.uint64)))
    assert row["availability"]["tracked"] == 4
    camera = row["camera"]
    assert camera["tracked"] == camera["rpe_pairs"] == 0
    assert camera["ate_rmse_m"] is None and camera["first_seq"] is None
    assert camera["max_gap_frames"] == 6
    json.dumps(row, allow_nan=False)


def test_no_poses_yields_explicit_full_loss_and_no_fabricated_errors(tmp_path):
    labels, output = _sparse_trial(tmp_path)
    report = dict(sensor_digest="session", frames=5, tracked=0,
                  failed=[[i, "lost"] for i in (0, 1, 3, 4, 5)])
    (output / "report.json").write_text(json.dumps(report))
    empty = np.empty((0, 4, 4))
    np.savez(output / "estimate.npz", seq=np.array([], dtype=np.uint64), bodies=empty,
             uncorrected_bodies=empty, cameras=empty)
    row = perturb.evaluate(labels, output)
    assert row["availability"]["longest_loss_s"] == 6/15
    assert row["tracked_of_received"] == 0 and row["availability"]["tracked"] == 0
    assert row["max_position_error_m"] is None and row["max_rotation_error_deg"] is None
    assert row["body"]["ate_rmse_m"] is None and row["camera"]["ate_rmse_m"] is None
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("channel,values", [
    ("seq", [1, 0, 3, 4]), ("seq", [0., 1., 3., 4.]), ("seq", [0, 1, 3, 6]),
    ("camera_seq", [1, 2, 4]), ("camera_seq", [1, 1, 4]), ("camera_seq", [4, 3, 1]),
    ("camera_seq", [-1, 3, 4]), ("camera_seq", [[1, 3, 4]]),
])
def test_invalid_or_untracked_frame_indices_are_rejected(tmp_path, channel, values):
    with pytest.raises(ValueError, match="sequence"):
        perturb.evaluate(*_sparse_trial(tmp_path, **{channel: np.array(values)}))


def test_encoded_admission_runs_before_recording_and_stereo_discards_unpaired_grabs(tmp_path):
    image = np.full((60, 80, 3), 120, dtype=np.uint8)
    frame = Observation(0, 1., np.zeros(4), image, np.eye(3), np.ones((60, 80), np.float32), image)
    write_recording(tmp_path, [frame], source="src", boot="a", calibration="fk",
                    baseline_m=.063, T_BL=None)
    for mode in ["rgbd", "stereo"]:
        results = admission(tmp_path, mode)
        assert results["reboot"]["new_session_accepted"]
        for fault, observed in results.items():
            assert observed["accepted_fault"] is False, fault
            assert observed["next_valid_accepted"] is True, fault
        assert ("eye_sequence_mismatch" in results) == (mode == "stereo")
    assert "unverified" in admission(tmp_path, "lidar")


def test_disjoint_lidar_replay_requires_no_truth_or_sdk_depth(tmp_path):
    wrist = Wrist(DATA / "models/arm/default.json",
                  DATA / "calibration/cameras/zed_mini.hand_eye.json", rooms.PLATE)
    root = tmp_path / "disjoint"
    rooms.generate(root, wrist, "rear_scan", 17)
    meta, stream = read_recording(root / "sensors")
    assert all(np.max(f.lidar[:, 0]) < 0 for f in stream)
    (root / "evaluation").rename(tmp_path / "blind")
    report = perturb.estimate(root / "sensors", root / "result", wrist, "lidar")
    assert report["sensor_digest"] == meta["sha256"] and report["tracked"] >= 2
    metrics = perturb.evaluate(tmp_path / "blind", root / "result")
    assert metrics["laser_returns_in_front"] == [0] * meta["count"]
    _, stream = read_recording(root / "sensors")
    frames = (perturb.select(f, "lidar") for f in stream)
    raw = write_recording(root / "laser", frames, source=meta["source"], boot=meta["boot"],
                          calibration=wrist.digest, baseline_m=None, T_BL=meta["T_BL"])
    assert "depth_m" not in raw["channels"] and "right_bgr" not in raw["channels"]
    replay(root / "laser", root / "replay", wrist, "lidar")
    with (np.load(root / "result/estimate.npz") as full,
          np.load(root / "replay/estimate.npz") as laser):
        np.testing.assert_allclose(full["bodies"], laser["bodies"], atol=1e-9)
    schedule = tmp_path / "blind/schedule.json"
    labels = json.loads(schedule.read_text())
    labels["skipped"] = [0]
    schedule.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="accounting"):
        perturb.evaluate(tmp_path / "blind", root / "result")


def test_terrain_probes_hit_step_ramp_shelf_and_wall():
    fixture = rooms.Terrain(7)
    camera = np.array([[0., 0., 1., .81], [1., 0., 0., -.04],
                       [0., 1., 0., .148], [0., 0., 0., 1.]])
    targets = fixture.targets([camera])
    np.testing.assert_allclose(targets["ramp"][:, 2], fixture.ramp(targets["ramp"][:, 0]))
    np.testing.assert_allclose(targets["step"][:, 2], -.16)
    result = perturb._patch_errors(np.concatenate(list(targets.values())), targets)
    assert all(row["visible_probes"] and row["p95_m"] == 0 for row in result.values())
