"""Offline scan controls and the boundary between observations and the scene."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from workbench.research.experiments.slam import scan_policy as scan


DATA = Path(__file__).resolve().parents[4] / "payload/data"


@pytest.fixture(scope="module")
def guard():
    return scan.Safety(DATA)


@pytest.fixture(scope="module")
def observation(guard):
    room = scan.Room(17)
    pose = guard.wrist(scan.HOME)
    bgr, depth = room.camera(pose, scan.K, scan.SHAPE)
    right, _ = room.camera(pose @ scan.pose((scan.BASELINE, 0., 0.)), scan.K, scan.SHAPE)
    return Observation(0, 1., scan.HOME, bgr, scan.K, depth, right, room.lidar(scan.LIDAR),
                       right_K=scan.K)


def test_home_and_continuous_clearances(guard, monkeypatch):
    np.testing.assert_allclose(np.rad2deg(scan.HOME[2:])*5, [-170., 170.])
    assert guard.reject(scan.HOME, scan.HOME + [-.1, 0., 0., 0.]) == "joint_limit"
    assert guard.reject(scan.HOME, scan.HOME) is None
    tiny = scan.WORKSPACE.copy()
    tiny[1, 2] = .52
    monkeypatch.setattr(scan, "WORKSPACE", tiny)
    assert guard.reject(scan.HOME, scan.HOME) == "outside_clear_workspace"
    monkeypatch.setattr(guard.model, "certify_segment", lambda *_: {"accepted": False})
    assert guard.reject(scan.HOME, scan.HOME) == "arm_self_collision_or_unresolved"


@pytest.mark.parametrize("mode", ["rgbd", "stereo", "lidar"])
def test_only_available_measurements_rank_reachable_views(guard, observation, mode):
    active = scan.Active(guard, mode)
    first = active.next(observation, 30)
    measured = active.map.tracker.last.frame
    assert (measured.depth_m is not None) == (mode == "rgbd")
    assert (measured.lidar is not None) == (mode == "lidar")
    assert (measured.right_bgr is not None) == (mode == "stereo")
    event, = active.log
    assert event["action"] == "view" and event["map_cells"] > 0
    assert event["objective"] == ("texture" if mode == "lidar" else "frontier")
    assert event["score"] > 0 and .5 <= event["overlap"] <= 1
    assert event["travel_ticks"] + event["return_ticks"] + 2*scan.SETTLE <= 30
    goal = np.array(event["goal"])
    assert not guard.reject(scan.HOME, goal) and not guard.reject(goal, scan.HOME)
    path = [scan.HOME, first, *active.pending, *scan._leg(goal, scan.HOME)]
    np.testing.assert_allclose(path[-1], scan.HOME)
    assert np.all(abs(np.diff(path, axis=0))*scan.HZ <= scan.RATES)


def test_fixed_laser_gaps_alone_cannot_justify_a_new_photo(guard, observation):
    for objective in ("auto", "frontier"):
        planner = scan.ViewMap(guard.wrist, "lidar", objective)
        planner.observe(observation)
        planner.colored.update(planner.points)
        usable = [metrics for _, metrics in planner.proposals(scan.HOME, scan._views())
                  if metrics is not None]
        assert usable and all(m["frontier"] > 0 and m["uncolored_cells"] == 0 for m in usable)
        assert all((m["score"] == 0.) == (objective == "auto") for m in usable)


def test_changing_only_measured_depth_support_changes_first_view(guard, observation):
    goals = []
    for missing in (slice(None, 120), slice(120, None)):
        depth = observation.depth_m.copy()
        depth[missing] = 0.
        active = scan.Active(guard, "rgbd")
        active.next(replace(observation, depth_m=depth), 30)
        goals.append(active.log[0]["goal"])
    assert not np.allclose(goals[0], goals[1])


def test_stop_if_tracking_budget_or_return_certificate_is_missing(guard, observation, monkeypatch):
    unavailable = scan.Active(guard, "rgbd")
    lost = replace(observation, depth_m=None)
    np.testing.assert_array_equal(unavailable.next(lost, 30), scan.HOME)
    assert unavailable.log[0]["rejected"]["tracking_unavailable"]
    short = scan.Active(guard, "rgbd")
    np.testing.assert_array_equal(short.next(observation, 5), scan.HOME)
    assert short.log[0]["rejected"]["time_with_return"]

    def no_return(a, b):
        if not np.array_equal(a, scan.HOME) and np.array_equal(b, scan.HOME):
            return "blocked_return"
        return None

    monkeypatch.setattr(guard, "reject", no_return)
    blocked = scan.Active(guard, "rgbd")
    np.testing.assert_array_equal(blocked.next(observation, 30), scan.HOME)
    assert blocked.done and not blocked.pending
    assert blocked.log[0]["rejected"]["blocked_return"] > 0


def test_recorded_joint_replay_is_checked_and_attributed(tmp_path, guard):
    bgr = np.zeros((60, 80, 3), np.uint8)

    def recording(name, *, step=.25, amount=.002):
        samples = [scan.HOME, scan.HOME + [0., amount, 0., 0.], scan.HOME]
        write_recording(tmp_path/name,
                        [Observation(i, 1.+i*step, q, bgr, scan.K) for i, q in enumerate(samples)],
                        source=name, boot="trial", calibration=guard.wrist.digest,
                        T_BL=None, baseline_m=None)
        return scan._manual(tmp_path/name, len(samples), guard)

    with pytest.raises(ValueError, match="nonsynthetic"):
        recording("sim-genesis-scan")
    path, provenance = recording("fixture")
    assert path[1, 1] == .002 and provenance["source"] == "fixture"
    assert "unverified" in provenance["provenance"]
    with pytest.raises(ValueError, match="sample clock"):
        recording("slow", step=.3)
    with pytest.raises(ValueError, match="velocity"):
        recording("fast", amount=.2)
    with pytest.raises(ValueError, match="nonsynthetic"):
        recording("synthetic-room")


def test_common_capture_budget_rerenders_views_and_labels_proxy(tmp_path, monkeypatch):
    class FastRoom(scan.Room):
        """A pose-coded flat image keeps the policy I/O test cheap."""

        def camera(self, T, K, shape):
            color = np.clip(np.rint(T[:3, 2]*100+120), 0, 255).astype(np.uint8)
            return np.broadcast_to(color, (*shape, 3)).copy(), np.ones(shape, np.float32)

    monkeypatch.setattr(scan, "Room", FastRoom)
    root = tmp_path/"comparison"
    reports = scan.generate(root, DATA, count=22)
    assert set(reports) == {"fixed", "sweep", "active", "manual_proxy"}
    assert reports["manual_proxy"]["manual_status"] == "scripted_proxy_only"
    assert reports["manual_proxy"]["manual_recording"] is None
    for name, report in reports.items():
        directory = root/name
        meta, stream = read_recording(directory/"sensors")
        frames = list(stream)
        assert report == json.loads((directory/"policy.json").read_text())
        assert meta["sha256"] == report["sensor_digest"]
        assert len(frames) == report["count"] == 22
        assert report["duration_s"] == frames[-1].stamp - frames[0].stamp == 21/scan.HZ
        assert all(np.array_equal(frame.lidar, frames[0].lidar) for frame in frames)
        path = np.stack([frame.q for frame in frames])
        np.testing.assert_allclose(path[0], scan.HOME)
        np.testing.assert_allclose(path[-1], scan.HOME)
        travel = abs(np.diff(path, axis=0))
        assert np.all(travel*scan.HZ <= scan.RATES)
        np.testing.assert_allclose(travel.sum(axis=0), report["arm_travel_m_rad"])
        with np.load(directory/"evaluation/truth.npz") as truth:
            assert np.all(truth["bodies"] == np.eye(4))
            assert np.all(truth["K"] == scan.K)
            moved = not np.allclose(truth["cameras"], truth["cameras"][0])
        assert moved == (name != "fixed")
        assert any(not np.array_equal(f.bgr, frames[0].bgr) for f in frames) == moved

    monkeypatch.setattr(scan, "WORKSPACE", np.array([[-1., -1., -1.], [1., 1., 1.]]))
    with pytest.raises(ValueError, match="clear workspace"):
        scan.generate(tmp_path/"unsafe", DATA)
