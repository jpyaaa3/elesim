"""Rolling ray generation, range witnesses and a paired end-to-end replay."""
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.recording import read_recording
from workbench.research.experiments.slam import rolling
from workbench.research.experiments.slam.room import Room, pose


DATA = Path(__file__).resolve().parents[4]/"payload/data"


def test_every_beam_has_a_moving_lever_arm_and_an_independent_hit():
    room = Room(17)
    directions, times = rolling._beams()
    assert times[0] < 0 < times[-1] and np.all(np.diff(times) > 0)
    rng = np.random.default_rng(19)
    cloud, starts, hits = rolling._scan(room.boxes, .7, directions, times, rng)
    assert len(np.unique(starts, axis=0)) == len(times)
    noise = np.random.default_rng(19).normal(0., rolling.RANGE_SIGMA, len(times))
    # Check representative beams with the ordinary, single-pose room tracer.
    for i in [0, 17, 2048, 3999, -1]:
        angle = (.7+times[i])*rolling.YAW_RATE
        radius = rolling.SPEED/rolling.YAW_RATE
        center = [radius*np.sin(angle), radius*(1-np.cos(angle)), 0.]
        laser = pose(center, (0., 0., angle)) @ rolling.LASER
        target, distance, _ = room.rays(laser, directions[[i]])
        np.testing.assert_allclose(starts[i], laser[:3, 3], atol=1e-12)
        np.testing.assert_allclose(hits[i], target[0], atol=1e-12)
        np.testing.assert_allclose(cloud[i], directions[i]*(distance[0]+noise[i]), atol=3e-7)


def test_witnesses_do_not_choose_the_most_convenient_origin():
    raw = np.array([1., 1., 4., 2.])
    keep, ids = rolling._witnesses(raw, np.array([2., 1., 4.+1e-14]))
    np.testing.assert_array_equal(keep, [True, False, True])
    np.testing.assert_array_equal(ids, [3, 2])
    with pytest.raises(ValueError, match="length"):
        rolling._witnesses(raw, np.array([1.01]))
    with pytest.raises(ValueError, match="repeated"):
        rolling._witnesses(raw, np.array([2., 2.]))


def test_same_cloud_timing_ablation_and_fused_origins(tmp_path):
    output = tmp_path/"moving"
    result = rolling.run(output, DATA, count=4)
    assert result == json.loads((output/"summary.json").read_text())
    assert "profile" not in result["parameters"] and "at_reversal" not in result["untimed"]
    plain, corrected = result["untimed"], result["timed"]
    assert plain["tracked"] == corrected["tracked"] == 4
    assert corrected["deskewed"] == 4 and plain["deskewed"] == 0
    assert result["common_beams"] > 0
    assert corrected["common_origin"]["samples"] == plain["common_hit"]["samples"] == result["common_beams"]
    for key in ("common_origin", "common_hit", "surface"):
        assert corrected[key]["p95_m"] < plain[key]["p95_m"]
    _, no_times = read_recording(output/"untimed/sensors")
    _, timed = read_recording(output/"timed/sensors")
    for a, b in zip(no_times, timed, strict=True):
        assert a.point_time_s is None and b.point_time_s is not None
        assert a.deskewed is b.deskewed is False
        assert a.q is b.q is a.K is b.K is a.bgr is b.bgr is None
        np.testing.assert_array_equal(a.lidar, b.lidar)
    with pytest.raises(FileExistsError):
        rolling.run(output, DATA, count=3)
    path = output/"evaluation/parameters.json"
    labels = json.loads(path.read_text())
    labels["sensors"]["timed"] = labels["sensors"]["untimed"]
    path.write_text(json.dumps(labels))
    with pytest.raises(ValueError, match="provenance"):
        rolling.evaluate(output, "timed")


def test_accelerated_profile_reverses_yaw_within_sweep_and_varies_translation():
    times = np.array([.15, .2, .25, .55, .6, .65])
    bodies = rolling._body(times, accelerated=True)
    yaw = np.arctan2(bodies[:, 1, 0], bodies[:, 0, 0])
    assert yaw[0] < yaw[1] > yaw[2] and yaw[3] > yaw[4] < yaw[5]
    assert np.all(bodies[:, 1:3, 3] == 0.)
    eps = 1e-6
    before = rolling._body(times-eps, accelerated=True)
    after = rolling._body(times+eps, accelerated=True)
    actual_speed = (after[:, 0, 3]-before[:, 0, 3])/(2*eps)
    expected_speed = .45 + .21*np.sin(2*np.pi*1.9*times+.8) + .10*np.sin(2*np.pi*3.7*times-1.3)
    np.testing.assert_allclose(actual_speed, expected_speed, rtol=0., atol=1e-9)
    np.testing.assert_array_equal(rolling._body([0.], accelerated=True)[0], np.eye(4))


def test_local_errors_remove_per_scan_body_drift_only():
    truth = rolling._body([0., .2], accelerated=True)
    estimated = rolling._body([.3, .7], accelerated=True)
    relative = np.array([[1., 2., 1.4], [-.5, .9, 0.]])

    def world(bodies, xyz):
        return np.einsum("nij,nj->ni", bodies[:, :3, :3], xyz)+bodies[:, :3, 3]

    reference = world(truth, relative)
    measured = world(estimated, relative + [[0., 0., 0.], [.03, .04, 0.]])
    errors = rolling._local_error(measured, reference, estimated, truth)
    np.testing.assert_allclose(errors, [0., .05], rtol=0., atol=1e-12)


def test_accelerated_replay_accounts_for_all_common_witnesses(tmp_path):
    result = rolling.run(tmp_path/"reversal", DATA, count=4, accelerated=True)
    common = json.loads((tmp_path/"reversal/common_body.json").read_text())
    assert common["seq"] == list(range(4))
    assert result["parameters"]["reversal_scans"] == [2]
    assert result["parameters"]["profile"] == "yaw_reversal"
    for name in rolling.CONDITIONS:
        metrics = result[name]
        assert metrics["tracked"]+len(metrics["failed"]) == 4
        assert common[name] == metrics["body"]
        for key in ("origin", "hit", "local_origin", "local_hit"):
            reversal = metrics["at_reversal"][key]
            remaining = metrics["between_reversals"][key]
            assert 0 < reversal["samples"] < result["common_beams"]
            assert reversal["samples"] + remaining["samples"] == result["common_beams"]
