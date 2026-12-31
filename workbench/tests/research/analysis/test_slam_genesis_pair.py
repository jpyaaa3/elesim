"""A deterministic small fixed-base trial, with no ROS, actuator or Genesis calls."""
from hashlib import sha256
import json

import numpy as np
import pytest

from workbench.research.analysis.slam_genesis_pair import validate
from workbench.research.experiments.slam.scan_policy import HOME, K, RATES, SHAPE


_POLICIES = ("fixed", "manual_proxy", "sweep", "active")
_BOUNDS = np.array([[-1., -1., 0.], [1., 1., 2.]])
_STOPS = [5, 12, 17]


def _write(path, data):
    path.write_text(json.dumps(data))


def _trial(folder, *, repeated=False, measured_peak=False):
    room = folder / "room"
    room.mkdir(parents=True)
    mesh = b"v -1 -1 0\nv 1 -1 0\nv 1 1 2\nf 1 2 3\n"
    (room / "room.obj").write_bytes(mesh)
    for i in range(3):
        (room / f"paint{i}.obj").write_bytes(mesh)
    obj = dict(object_id="room", mesh_file="room.obj", label="room", role="obstacle",
               sha256=sha256(mesh).hexdigest(), observed_points=3, predicted_points=0)
    _write(room / "scene.json", dict(schema_version=1, scene_id="room", frame_id="world",
                                     units="m", provenance={}, objects=[obj]))
    pose = np.eye(4)
    pose[2, 3] = .32
    target = np.tile(HOME, (31, 1))
    if folder.name == "reference":
        for i, stop in enumerate(_STOPS):
            target[stop-1:stop+1, 1] = .001 * (i+1)
    elif repeated:
        target[10, 1] = .001
    ticks = np.linspace(target[:-1], target[1:], 26, axis=1)[:, 1:].reshape(-1, 4)
    measured = ticks.copy()
    if measured_peak:
        measured[0, 1] += .0006
    error = abs(measured-ticks)
    np.savez(folder / "servo.npz", targets=target, actual=target,
             bends=np.repeat(target[:, 2:], 5, axis=1), stamps=1.8+np.arange(31)/4,
             tick_q=measured, tick_abs_error=error)
    policy = dict(policy=folder.name, hz=4, count=31, duration_s=7.5, bundle="a"*64,
                  renderer="test", world_from_map=pose.tolist(), home_m_rad=HOME.tolist(),
                  rates_m_rad_s=RATES.tolist(), final_home_within_tolerance=True,
                  max_command_error_m_rad=error.max(0).tolist(), final_error_m_rad=[0.]*4,
                  arm_travel_m_rad=abs(np.diff(target, axis=0)).sum(0).tolist())
    cameras = np.tile(pose, (31, 1, 1))
    cameras[:, 0, 3] = target[:, 1]
    if folder.name == "reference":
        policy["stops"] = _STOPS
        np.savez_compressed(folder / "views.npz", K=K, bounds=_BOUNDS, cameras=cameras[_STOPS],
                            depth_m=np.ones((3, *SHAPE), np.float32),
                            bgr=np.zeros((3, *SHAPE, 3), np.uint8))
    else:
        labels = folder / "evaluation"
        labels.mkdir()
        policy["sensor_digest"] = sha256(folder.name.encode()).hexdigest()
        _write(labels / "parameters.json", dict(case="S02", count=31, sample_hz=4,
                                                sensors=policy["sensor_digest"]))
        np.savez(labels / "truth.npz", bodies=np.tile(pose, (31, 1, 1)),
                 cameras=cameras, boxes=_BOUNDS[None], image_shape=SHAPE, K=K)
    _write(folder / "policy.json", policy)


@pytest.fixture
def root(tmp_path):
    for name in (*_POLICIES, "reference"):
        _trial(tmp_path / name, measured_peak=name == "active")
    return tmp_path


def _alter(path, key, index, amount):
    with np.load(path, allow_pickle=False) as arrays:
        data = dict(arrays)
    data[key][index] += amount
    np.savez(path, **data)


def test_matched_trials_separate_target_limit_from_measured_speed(root):
    data = validate(root, _POLICIES)
    assert data["paired_sha256"] == validate(root, reversed(_POLICIES))["paired_sha256"]
    assert data["settings"]["script_scale"] == 1.
    json.dumps(data, allow_nan=False)
    assert data["reference"]["stops"] == _STOPS and not data["reference"]["known_pose_overlap"]
    active = data["trials"]["active"]
    assert active["peak_target_m_rad_s"] == [0.] * 4
    assert active["peak_measured_m_rad_s"][1] == pytest.approx(.06)
    assert active["ticks_over_command_rate"] == [0, 2, 0, 0]
    assert active["tick_travel_m_rad"][1] == pytest.approx(.0012)


def test_script_scale_is_shared_with_reference_but_does_not_rescale_manual(root):
    _trial(root / "manual")
    original = validate(root, _POLICIES)
    for name in (*_POLICIES, "reference", "manual"):
        path = root / name / "policy.json"
        scale = None if name == "manual" else .45
        _write(path, dict(json.loads(path.read_text()), script_scale=scale))
    result = validate(root, _POLICIES)
    assert result["settings"]["script_scale"] == .45
    assert result["paired_sha256"] != original["paired_sha256"]
    assert validate(root, ["manual", "active"])["settings"]["script_scale"] == .45
    path = root / "active/policy.json"
    _write(path, dict(json.loads(path.read_text()), script_scale=.5))
    with pytest.raises(ValueError, match="script scale"):
        validate(root, _POLICIES)


def test_reference_overlap_is_reported_and_invalid_stops_rejected(tmp_path):
    _trial(tmp_path / "reference")
    _trial(tmp_path / "manual", repeated=True)
    ref = validate(tmp_path, ["manual"])["reference"]
    assert ref["known_pose_overlap"]
    assert {r["field"] for r in ref["repeats"]} == {"camera", "targets", "actual"}
    assert all(r["seq"] == [10] and r["stop"] == 5 for r in ref["repeats"])
    path = tmp_path / "reference/policy.json"
    _write(path, dict(json.loads(path.read_text()), stops=[4, 12, 17]))
    with pytest.raises(ValueError, match="reference stops"):
        validate(tmp_path, ["manual"])


@pytest.mark.parametrize("file,key,index,amount,message", [
    ("servo.npz", "targets", (6, 1), .02, "command speed"),
    ("servo.npz", "actual", (0, 1), .001, "initial measured"),
    ("servo.npz", "actual", (-1, 1), .02, "Home outside"),
    ("servo.npz", "stamps", 3, .01, "clock"),
    ("servo.npz", "tick_q", (24, 0), .001, "servo sample"),
    ("evaluation/truth.npz", "bodies", (2, 2, 3), .01, "fixed body"),
    ("evaluation/truth.npz", "K", (0, 0), 1., "optics"),
    ("evaluation/truth.npz", "boxes", (0, 1, 1), 1., "room bounds"),
])
def test_changed_trial_fails_pairing(root, file, key, index, amount, message):
    _alter(root / "fixed" / file, key, index, amount)
    with pytest.raises(ValueError, match=message):
        validate(root, _POLICIES)


def test_changed_reference_markers_or_robot_reject_pairing(root):
    marker = root / "reference/room/paint2.obj"
    original = marker.read_bytes()
    marker.write_bytes(original+b"\n")
    with pytest.raises(ValueError, match="mismatched scene"):
        validate(root, _POLICIES)
    marker.write_bytes(original)
    policy = root / "fixed/policy.json"
    _write(policy, dict(json.loads(policy.read_text()), bundle="b"*64))
    with pytest.raises(ValueError, match="model"):
        validate(root, _POLICIES)
