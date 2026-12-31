"""Development checks for matched Sim beam loss and LiDAR-only Pilot replay."""
import json

import numpy as np
import pytest

from elesim_pilot.slam.recording import read_recording
from workbench.tests.system import measure_slam_sparsity as probe


@pytest.mark.parametrize("stride", (2, 3, 4))
def test_paired_noise_does_not_depend_on_mask_or_frame_order(stride):
    ids = np.arange(5760)
    subset = probe._sparse(ids, stride)
    assert subset.sum() == 5760 // stride
    np.testing.assert_array_equal(subset.reshape(32, 180).sum(axis=1), [180 // stride] * 32)
    points = np.ones((len(ids), 3), np.float32)

    def shot(beams, tick=20):
        empty = np.array([], dtype=int)
        return probe._Shot(tick, np.eye(4), points[beams], beams, np.zeros(len(beams)), empty, empty)

    dense, keep = probe._measure(shot(ids), seed=17)
    other, different = probe._measure(shot(ids, tick=24), seed=17)
    assert not np.array_equal(keep, different) and not np.array_equal(dense, other)
    # An additional simulated obstruction changes the list of returned IDs.
    subset[400:900] = False
    sparse, retained = probe._measure(shot(ids[subset]), seed=17)
    np.testing.assert_array_equal(retained, keep[subset])
    np.testing.assert_array_equal(sparse, dense[subset[keep]])
    assert 0 < len(sparse) < subset.sum()


def test_pose_gaps_do_not_get_interpolated_or_realigned():
    truth = np.repeat(np.eye(4)[None], 27, axis=0)
    truth[:, 0, 3] = np.arange(27) * .012
    truth[:, 2, 3] = .32
    seq = np.delete(np.arange(26), 9)
    poses = np.linalg.inv(truth[0]) @ truth[seq]
    poses[-1, 1, 3] += .05
    metrics = probe._metrics(truth, seq, poses, 25)
    assert metrics["max_m"] == pytest.approx(.05)
    assert metrics["ate_rmse_m"] == pytest.approx(.01)
    assert metrics["endpoint_m"] is None
    assert metrics["rpe_1s"]["possible"] == 2
    assert metrics["rpe_1s"]["valid"] == 0
    assert metrics["rpe_1s"]["rmse_m"] is None


def test_short_real_geometry_and_pilot_roundtrip(tmp_path):
    output = tmp_path / "comparison"
    probe.run(output, seeds=(17,), routes=("straight",), duration_s=1)
    summary = json.loads((output / "summary.json").read_text())
    trials = summary["trials"]
    prefix = "straight/17/"
    sparse_names = ("half25", "third25", "sparse25")
    assert set(trials) == {prefix + name for name in ("dense25", *sparse_names, "dense10")}
    dense = trials[prefix + "dense25"]
    assert dense["calibration"] == trials[prefix + "dense10"]["calibration"]
    assert len({r["calibration"] for r in trials.values()}) == 4
    assert dense["targets"]["box80_near"]["arm_masked"] > 0
    for stride, name in enumerate(sparse_names, 2):
        sparse = trials[prefix + name]
        assert (sparse["stride"], sparse["hz"]) == (stride, 25)
        assert 0 < sparse["arm_masked"] < dense["arm_masked"]
        assert 0 < sparse["kept"] < sparse["clean"] < dense["kept"] < dense["clean"]
        paired = summary["paired"][prefix + name]
        for key, counts in paired.items():
            missing = sparse["targets"][key]["empty_frames"] - dense["targets"][key]["empty_frames"]
            assert counts["sparse_misses"] == missing
            assert counts["dense_visible_frames"] + dense["targets"][key]["empty_frames"] == 26
    original = summary["paired"]["straight/17"]
    assert original == summary["paired"][prefix + "sparse25"]
    assert original["box80_far"]["sparse_misses"] > 0
    common = {}
    for key, report in trials.items():
        meta, frames = read_recording(output / key / "sensors")
        assert meta["channels"] == ["lidar"]
        assert meta["sha256"] == report["sensor_digest"]
        assert meta["count"] == report["frames"] == report["hz"] + 1
        assert report["tracked"] == report["frames"] and report["endpoint_tracked"]
        assert report["longest_loss_frames"] == 0 and not report["failures"]
        assert report["raw"]["rpe_1s"]["valid"] == report["graph"]["rpe_1s"]["valid"] == 1
        assert report["surface_p95_m"] > 0 and report["map_points"] > 0
        for frame in frames:
            assert frame.q is frame.bgr is frame.K is frame.up_body is None
            assert frame.deskewed and frame.point_time_s is None
            assert frame.stamp == frame.lidar_stamp == 1 + frame.seq / report["hz"]
            if report["stride"] == 1 and round((frame.stamp - 1)*100) % 20 == 0:
                common.setdefault(frame.stamp, []).append(frame.lidar)
    assert len(common) == 6
    for a, b in common.values():
        np.testing.assert_array_equal(a, b)
    with pytest.raises(FileExistsError):
        probe.run(output)


def test_reject_invalid_trial_before_creating_directories(tmp_path):
    output = tmp_path / "invalid"
    for params in ({"seeds": (17, 17)}, {"duration_s": 0}, {"routes": ("invalid",)}):
        with pytest.raises(ValueError):
            probe.run(output, **params)
    assert not output.exists()
