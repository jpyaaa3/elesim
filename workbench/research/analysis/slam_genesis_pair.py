"""Pair fixed-base Genesis captures after replay, before comparing policies."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from elesim_protocol.scene_artifact import SceneArtifact, regular_file
from workbench.research.experiments.slam.scan_policy import HOME, HZ, K, RATES, SHAPE
from .slam_genesis_texture import _reference
from .slam_scan_score import _document
from .slam_score import _TRUTH, _load, _poses


_COUNT, _TICK_HZ = 31, 100
_HOME_TOL = np.array([.001, .015, .015, .015])
_SERVO = {"targets", "actual", "stamps", "bends", "tick_q", "tick_abs_error"}


def _hash(path):
    return sha256(regular_file(path, 4 << 20)).hexdigest()


def _match(name, actual, expected, tolerance=1e-9):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if (actual.shape != expected.shape or actual.dtype.kind not in "iuf"
            or not np.allclose(actual, expected, atol=tolerance, rtol=0)):
        raise ValueError(f"inconsistent trial {name}")


def _room(path, bounds):
    room = SceneArtifact.load(path / "scene.json")
    if len(room.objects) != 1 or room.objects[0].object_id != "room":
        raise ValueError("expected one Genesis room")
    obj = room.objects[0]
    vertices = np.array([line.split()[1:] for line in obj.mesh_file.read_bytes().splitlines()
                         if line.startswith(b"v ")], dtype=float)
    _match("room bounds", bounds, [vertices.min(0), vertices.max(0)])
    return dict(manifest_sha256=room.revision, mesh_sha256=obj.sha256,
                paint_sha256=[_hash(path / f"paint{i}.obj") for i in range(3)])


def _motion(policy, servo, scale):
    target, actual, ticks = (servo[key] for key in ("targets", "actual", "tick_q"))
    steps = _TICK_HZ // HZ
    if (target.shape != (_COUNT, 4) or actual.shape != target.shape
            or ticks.shape != ((_COUNT-1)*steps, 4) or servo["bends"].shape != (_COUNT, 10)):
        raise ValueError("unexpected servo dimensions")
    _match("capture clock", np.diff(servo["stamps"]), np.full(_COUNT-1, 1/HZ), 1e-6)
    _match("Home targets", target[[0, -1]], [HOME, HOME])
    if (np.any(abs(actual[[0, -1]] - HOME) > _HOME_TOL)
            or policy["final_home_within_tolerance"] is not True):
        raise ValueError("measured Home outside tolerance")
    _match("Home residual", policy["final_error_m_rad"], abs(actual[-1]-HOME))
    _match("bend means", servo["bends"].reshape(_COUNT, 2, 5).mean(axis=2), actual[:, 2:], 1e-6)
    _match("servo sample", ticks[steps-1::steps], actual[1:], 1e-6)
    travel = abs(np.diff(target, axis=0))
    commanded = travel * HZ
    if np.any(commanded > scale*RATES+1e-9):
        raise ValueError("command speed exceeds scan rate")
    _match("command travel", policy["arm_travel_m_rad"], travel.sum(0))
    # The trial applies 25 linearly interpolated targets between camera ticks.
    commands = np.linspace(target[:-1], target[1:], steps+1, axis=1)[:, 1:].reshape(-1, 4)
    error = abs(ticks-commands)
    _match("servo error", servo["tick_abs_error"], error)
    _match("peak command error", policy["max_command_error_m_rad"], error.max(0))
    motion = abs(np.diff(np.vstack((actual[0], ticks)), axis=0))
    measured = motion / (1/_TICK_HZ)
    excess = (measured > RATES+1e-9).sum(0)
    if "ticks_over_rate" in policy:
        _match("reported tick excursions", policy["ticks_over_rate"], excess)
    if "peak_measured_m_rad_s" in policy:
        _match("reported peak speed", policy["peak_measured_m_rad_s"], measured.max(0))
    return dict(peak_target_m_rad_s=commanded.max(0).tolist(),
                peak_measured_m_rad_s=measured.max(0).tolist(),
                ticks_over_command_rate=excess.tolist(),
                tick_travel_m_rad=motion.sum(0).tolist(),
                final_error_m_rad=abs(actual[-1]-HOME).tolist())


def _repeats(stops, captures):
    # A matching commanded pose alone does not establish duplicate images.
    # Report the actual kind of overlap, including repeated reference views.
    matches = []
    reference = captures["reference"]
    for i, stop in enumerate(stops):
        for name, data in captures.items():
            for field, index in (("camera", i), ("targets", stop), ("actual", stop)):
                other = data[field]
                seq = np.arange(len(other))
                if name == "reference":
                    seq = np.asarray(stops[:i], dtype=int)
                    other = other[:i] if field == "camera" else other[seq]
                same = np.isclose(other, reference[field][index], rtol=0, atol=1e-6)
                hits = seq[same.all(axis=tuple(range(1, same.ndim)))]
                if hits.size:
                    matches.append(dict(stop=stop, trial=name, field=field, seq=hits.tolist()))
    return matches


def validate(root: Path, policies) -> dict:
    """Check the shared fixture, schedule and motion logs without reading sensor streams."""
    root, names = Path(root), tuple(policies)
    if (not names or len(set(names)) != len(names)
            or not set(names) <= {"fixed", "manual", "manual_proxy", "sweep", "active"}):
        raise ValueError("invalid trial names")
    digest, cameras, optics, _, _, bounds = _reference(root / "reference/views.npz")
    _match("reference intrinsics", optics, K)
    trials, captures = {}, {}
    settings = None
    for name in ("reference", *names):
        folder = root / name
        policy = _document(folder / "policy.json")
        if (policy["policy"] != name or policy["hz"] != HZ or policy["count"] != _COUNT
                or not re.fullmatch("[0-9a-f]{64}", policy["bundle"])):
            raise ValueError("invalid trial identity")
        _match("duration", policy["duration_s"], (_COUNT-1)/HZ, 1e-6)
        _match("Home", policy["home_m_rad"], HOME)
        _match("command rates", policy["rates_m_rad_s"], RATES)
        pose = _poses(np.asarray(policy["world_from_map"])[None], 1)[0]
        _match("fixed orientation", pose[:3, :3], np.eye(3))
        servo = _load(folder / "servo.npz", _SERVO)
        # Legacy captures used the full command range. A supplied manual
        # recording retains its original amplitudes and absolute speed cap.
        if name != "manual":
            scale = policy.get("script_scale", 1.)
            if type(scale) not in (int, float) or not 0 < scale <= 1.:
                raise ValueError("invalid script scale")
            if settings is not None and scale != settings["script_scale"]:
                raise ValueError("inconsistent script scale")
        else:
            scale = settings["script_scale"]
        row = trials[name] = _motion(policy, servo, 1. if name == "manual" else scale)
        row.update(servo_sha256=_hash(folder / "servo.npz"), policy_sha256=_hash(folder / "policy.json"))
        current = dict(bundle=policy["bundle"], renderer=policy["renderer"], script_scale=float(scale),
                       room=_room(folder / "room", bounds), world_from_map=pose.tolist())
        if settings is None:
            settings, initial, clock = current, servo["actual"][0], servo["stamps"]
        elif current != settings:
            raise ValueError(f"mismatched scene, placement, model or renderer for {name}")
        _match("initial measured q", servo["actual"][0], initial, 1e-6)
        _match("simulation clock", servo["stamps"], clock, 1e-6)
        if name == "reference":
            stops = policy["stops"]
            target = servo["targets"]
            if (len(stops) != len(cameras) or len(stops) != 3
                    or any(type(i) is not int or not 0 < i < _COUNT-1 for i in stops)
                    or stops != sorted(set(stops))
                    or any(not np.array_equal(target[i], target[i-1])
                           or np.array_equal(target[i], HOME) for i in stops)):
                raise ValueError("invalid reference stops")
            views = cameras
        else:
            labels = folder / "evaluation"
            params = _document(labels / "parameters.json")
            if (params["sensors"] != policy["sensor_digest"] or params["case"] != "S02"
                    or params["sample_hz"] != HZ or params["count"] != _COUNT):
                raise ValueError("inconsistent evaluation source")
            truth = _load(labels / "truth.npz", _TRUTH | {"K", "image_shape"})
            _match("room bounds", truth["boxes"], bounds[None])
            _match("optics", truth["K"], optics)
            _match("image shape", truth["image_shape"], SHAPE)
            _match("fixed body", _poses(truth["bodies"], _COUNT),
                   np.repeat(pose[None], _COUNT, axis=0), 2e-6)
            views = _poses(truth["cameras"], _COUNT)
            row.update(truth_sha256=_hash(labels / "truth.npz"), sensor_digest=params["sensors"])
        captures[name] = dict(camera=views, actual=servo["actual"], targets=servo["targets"])
    repeats = _repeats(stops, captures)
    settings.update(hz=HZ, tick_hz=_TICK_HZ, count=_COUNT, stamps=clock.tolist(),
                    home_m_rad=HOME.tolist(), rates_m_rad_s=RATES.tolist(),
                    initial_m_rad=initial.tolist(), bounds=bounds.tolist(), K=optics.tolist(),
                    image_shape=list(SHAPE), reference_sha256=digest, reference_stops=stops)
    paired = sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(paired_sha256=paired, settings=settings, trials=trials,
                reference=dict(stops=stops, views_sha256=digest, repeats=repeats,
                               known_pose_overlap=bool(repeats)),
                scope="Command rates are gated. Measured rates are 100 Hz finite differences, "
                      "not a continuous-speed or contact certificate.")
