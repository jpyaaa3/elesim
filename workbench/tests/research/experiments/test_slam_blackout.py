"""S09 derived recordings, blind LiDAR replay and sparse camera accounting."""
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from workbench.research.experiments.slam import blackout


DATA = Path(__file__).resolve().parents[4] / "payload/data"


def _fixture(root, *, hz=4):
    wrist = Wrist(DATA/"models/arm/default.json", DATA/"calibration/cameras/zed_mini.hand_eye.json",
                  blackout.PLATE)
    count = 11
    bodies = np.repeat(np.eye(4)[None], count, axis=0)
    bodies[:, 0, 3] = np.arange(count)*.012
    rng = np.random.default_rng(17)
    world = rng.uniform(-2., 2., size=(1200, 3))
    world[np.arange(len(world)), rng.integers(0, 3, len(world))] = 2.
    K = np.array([[48., 0., 39.5], [0., 48., 29.5], [0., 0., 1.]])
    cameras = []

    def frames():
        for i, body in enumerate(bodies):
            q = np.array([-.08, .01*i, 0., 0.])
            cameras.append(body @ wrist(q))
            bgr = np.full((60, 80, 3), i, np.uint8)
            points = (world-body[:3, 3]).astype(np.float32)
            yield Observation(i, 1+i/hz, q, bgr, K, np.ones((60, 80), np.float32),
                              bgr, points, right_K=K, image_seq=i+12, image_stamp=1+i/hz)

    meta = write_recording(root/"sensors", frames(), source="synthetic-room", boot="fixture",
                           calibration=wrist.digest, baseline_m=.063, T_BL=np.eye(4),
                           lidar_calibration="laser-17")
    evaluation = root/"evaluation"
    evaluation.mkdir()
    np.savez(evaluation/"truth.npz", bodies=bodies, cameras=cameras,
             boxes=[[[-2., -2., -2.], [2., 2., 2.]]])
    labels = dict(case="S06", count=count, seed=17, noise=False, sensors=meta["sha256"])
    (evaluation/"parameters.json").write_text(json.dumps(labels))


def test_partial_and_complete_image_loss_preserve_the_laser_result(tmp_path):
    source, output = tmp_path/"source", tmp_path/"blackout"
    _fixture(source)
    report = blackout.run(source, output, DATA)
    assert report == json.loads((output/"summary.json").read_text())
    assert len({record["sensors"] for record in report["cases"].values()}) == 3
    for name, indices in (("rgb_all", list(range(11))), ("rgb_gap", [0, 1, 9, 10]),
                          ("rgb_none", [])):
        root = output/name
        params = report["cases"][name]
        assert params["body_nodes"] == 11 and params["camera_nodes"] == len(indices)
        assert params["tracked_camera_seq"] == params["available_camera_seq"] == indices
        meta, frames = read_recording(root/"sensors")
        assert meta["sha256"] == params["sensors"]
        assert meta["lidar_calibration"] == "laser-17"
        for frame in frames:
            assert frame.lidar is not None
            assert frame.depth_m is frame.right_bgr is frame.right_K is None
            if frame.seq not in indices:
                assert frame.q is frame.K is frame.bgr is frame.image_seq is frame.image_stamp is None
            else:
                assert frame.image_seq == frame.seq+12
        with np.load(root/"replay/estimate.npz", allow_pickle=False) as estimate:
            assert estimate["cameras"].shape == (len(indices), 4, 4)
            assert ("camera_seq" in estimate) == (name != "rgb_all")
        if name != "rgb_all":
            same = report["identical_to_baseline"][name]
            assert same["seq"] and same["bodies"] and same["uncorrected_bodies"]
            assert same["points"] and same["loop_candidates"] and same["accepted_loops"]
            assert same["cameras_at_available_seq"] is (True if indices else None)
    partial, empty = report["cases"]["rgb_gap"], report["cases"]["rgb_none"]
    assert partial["missing_first_to_last_s"] == 1.5
    assert partial["camera_rpe_pairs"] == 2 and partial["camera_ate_m"] is not None
    assert empty["camera_ate_m"] is None and empty["camera_rpe_pairs"] == 0
    with pytest.raises(FileExistsError):
        blackout.run(source, output, DATA)


def test_blackout_requires_a_long_gap_and_committed_input_identity(tmp_path):
    source, short = tmp_path/"source", tmp_path/"short"
    _fixture(source, hz=15)
    with pytest.raises(ValueError, match="more than one second"):
        blackout.derive(source/"sensors", short, "rgb_gap")
    laser = tmp_path/"laser"
    params = blackout.derive(source/"sensors", laser, "rgb_none")
    params["base_sensors"] = "wrong"
    with pytest.raises(ValueError, match="schedule"):
        blackout._verify_inputs(source/"sensors", laser, params)
