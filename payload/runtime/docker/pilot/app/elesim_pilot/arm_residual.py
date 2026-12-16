"""Read-only implementation of the paper's per-segment state estimator (Eq. 8).

Angles are radians, currents mA, quaternions wxyz. No actuator or transport imports.
The paper indexes joints tip-first; FK arrays are always proximal-first.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.robot.arm.iklib.kinematics import _forward_link_tf


def vector(value, size: int, name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"{name}: expected {size} finite numbers")
    if any(isinstance(v, (bool, str)) for v in value):
        raise ValueError(f"{name}: expected {size} finite numbers")
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name}: expected {size} finite numbers")
    return result


def attitude(wxyz) -> np.ndarray:
    q = vector(wxyz, 4, "quaternion_wxyz")
    if not 0.9 <= np.linalg.norm(q) <= 1.1:
        raise ValueError("invalid quaternion norm")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def _number(value, name: str) -> float:
    if isinstance(value, (bool, str)) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def model_fingerprint(context: Mapping) -> str:
    # Runtime world/base placement deliberately does not change calibration identity.
    keys = ("n_seg", "bend_joint_names", "linear_joint_name", "roll_joint_name",
            "part_pose_root", "part_rot_root", "fk_root_link", "fk_joint_chain",
            "terminal_link_name", "old_tip_local_offset", "grasp_offset_node_local")
    encoded = json.dumps({k: context[k] for k in keys}, sort_keys=True,
                         default=lambda value: value.tolist(), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class Calibration:
    raw: dict
    calibration_id: str

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        path = Path(path)
        if path.stat().st_size > 65536:
            raise ValueError("residual calibration exceeds 64 KiB")
        return cls.from_dict(json.loads(path.read_text()))

    @classmethod
    def from_dict(cls, raw: dict) -> "Calibration":
        expected = {"schema_version", "mode", "link_to_sensor_wxyz", "segments",
                    "max_age_s", "max_pair_skew_s", "max_out_of_plane_rad", "model_sha256",
                    "reference_freshness_verified"}
        if not isinstance(raw, dict) or set(raw) != expected or type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
            raise ValueError("invalid residual calibration schema/fields")
        if raw["mode"] not in {"imu_only", "residual"}:
            raise ValueError("residual mode must be imu_only or residual")
        if type(raw["reference_freshness_verified"]) is not bool:
            raise ValueError("reference_freshness_verified must be boolean")
        digest = raw["model_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(v not in "0123456789abcdef" for v in digest):
            raise ValueError("model_sha256 must identify the calibrated FK geometry")
        if not isinstance(raw["link_to_sensor_wxyz"], list) or len(raw["link_to_sensor_wxyz"]) != 2:
            raise ValueError("two link-to-sensor rotations required")
        for q in raw["link_to_sensor_wxyz"]:
            attitude(q)
        for name, maximum in (("max_age_s", 1.0), ("max_pair_skew_s", .2),
                              ("max_out_of_plane_rad", math.pi)):
            if not 0 < _number(raw[name], name) <= maximum:
                raise ValueError(f"{name} outside supported diagnostic range")
        if not isinstance(raw["segments"], list) or len(raw["segments"]) != 2:
            raise ValueError("two segment calibrations required")
        for segment in raw["segments"]:
            if set(segment) != {"c_paper_rad", "beta"}:
                raise ValueError("invalid segment calibration fields")
            c = segment["c_paper_rad"]
            if not isinstance(c, list) or not 1 <= len(c) <= 16:
                raise ValueError("C requires 1..16 angles in paper tip-first order")
            if abs(sum(vector(c, len(c), "C"))) > 1e-9:
                raise ValueError("C must sum to zero")
            beta = segment["beta"]
            if raw["mode"] == "imu_only":
                if beta is not None or any(c):
                    raise ValueError("imu_only requires beta=null and C=0")
                continue
            if not isinstance(beta, dict) or set(beta) != {
                "load", "brake", "current_to_bend_sign", "power_deadband_ma_rad_s", "hold_max_age_s",
            }:
                raise ValueError("residual mode requires calibrated load/brake beta branches")
            if type(beta["current_to_bend_sign"]) is not int or beta["current_to_bend_sign"] not in {-1, 1}:
                raise ValueError("current_to_bend_sign must be -1 or 1")
            if _number(beta["power_deadband_ma_rad_s"], "power deadband") < 0:
                raise ValueError("power deadband must be nonnegative")
            if _number(beta["hold_max_age_s"], "hold age") <= 0:
                raise ValueError("hold_max_age_s must be positive")
            for name in ("load", "brake"):
                branch = beta[name]
                if not isinstance(branch, dict) or set(branch) != {"intercept_rad", "slope_rad_per_ma"}:
                    raise ValueError("beta branch requires intercept_rad and slope_rad_per_ma")
                for key, val in branch.items():
                    _number(val, key)
        data = json.loads(json.dumps(raw, allow_nan=False))
        digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        return cls(data, digest)


@dataclass
class _CurrentState:
    phase: str = "unknown"
    hold: float | None = None
    hold_at: float = 0.0
    previous: tuple[float, float] | None = None

    def beta(self, cfg: dict, current: float, bend: float, stamp: float) -> tuple[float, str]:
        if self.previous is not None:
            old_stamp, old_bend = self.previous
            if stamp < old_stamp:
                raise ValueError("motor sample time moved backwards")
            if stamp > old_stamp:
                power = cfg["current_to_bend_sign"] * current * (bend-old_bend)/(stamp-old_stamp)
                deadband = cfg["power_deadband_ma_rad_s"]
                if abs(power) > deadband:
                    self.phase = "load" if power > 0 else "brake"
        self.previous = (stamp, bend)
        if self.phase == "load":
            self.hold, self.hold_at = abs(current), stamp
        if self.hold is None:
            raise ValueError("beta awaits a measured load phase (I_hold unavailable)")
        if stamp-self.hold_at > cfg["hold_max_age_s"]:
            raise ValueError("beta I_hold expired; new load phase required")
        branch = cfg[self.phase]
        indexed = abs(current) if self.phase == "load" else self.hold
        value = branch["intercept_rad"] + branch["slope_rad_per_ma"] * indexed
        if not math.isfinite(value):
            raise ValueError("nonfinite beta estimate")
        return value, self.phase


def segment_frames(context: dict) -> list[tuple[str, str, np.ndarray]]:
    names = context["bend_joint_names"]
    n = int(context["n_seg"])
    if not 1 <= n <= 16 or len(names) != 2*n:
        raise ValueError("estimator requires two equal-size segments (1..16 joints)")
    metadata = {m["name"]: m for m in context["fk_joint_chain"]}
    result = []
    neutral = _forward_link_tf(context, [0, 0, 0, 0])
    for offset in (0, n):
        chain = [metadata[name] for name in names[offset:offset+n]]
        start, end = chain[0]["parent"], chain[-1]["child"]
        start_r = neutral[start][1]
        axis = vector(chain[0]["axis_parent"], 3, "bend axis")
        if not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError("bend axis must have unit length")
        for i, meta in enumerate(chain):
            if meta["type"] != "revolute" or (i and meta["parent"] != chain[i-1]["child"]):
                raise ValueError("segment must be a contiguous revolute chain")
            local_axis = start_r.T @ neutral[meta["parent"]][1] @ np.asarray(meta["axis_parent"])
            if not np.allclose(local_axis, axis, atol=1e-8):
                raise ValueError("segment bend axes must be parallel with equal sign")
        result.append((start, end, axis))
    return result


def _sensors(payload: Mapping, max_age: float, max_skew: float) -> tuple[list[dict], bool]:
    reader = payload.get("imu_reader") or {}
    if not reader.get("connected"):
        raise ValueError("IMU serial is disconnected")
    sensors = [(reader.get("sensors") or {}).get(name) for name in ("IMU1", "IMU2")]
    if any(not isinstance(s, dict) for s in sensors):
        raise ValueError("both IMU1 and IMU2 are required")
    ages = [_number(s.get("received_age_s"), "IMU age") for s in sensors]
    if any(not 0 <= age <= max_age for age in ages):
        raise ValueError("IMU orientation/report is stale")
    if abs(ages[0]-ages[1]) > max_skew:
        raise ValueError("IMU samples are not time aligned")
    # Both device counters belong to the same Teensy clock; receive times alone
    # can hide report skew when serial packets are read together.
    stamps = [s.get("device_time_ms") for s in sensors]
    if all(type(s) is int and 0 <= s < 2**32 for s in stamps):
        skew_ms = abs((stamps[0]-stamps[1]+2**31) % 2**32-2**31)
        if skew_ms > max_skew*1000:
            raise ValueError("IMU device timestamps are not time aligned")
    for sensor in sensors:
        attitude(sensor.get("quaternion_wxyz"))
    verified = all(s.get("freshness_verified") is True and s.get("fresh") is True for s in sensors)
    return sensors, verified


class ResidualEstimator:
    def __init__(self, calibration: Calibration):
        self.calibration = calibration
        self.reset()

    def reset(self) -> None:
        self.currents = [_CurrentState(), _CurrentState()]

    def estimate(self, payload: Mapping, context: dict) -> dict:
        cfg = self.calibration.raw
        result: dict[str, Any] = {"schema_version": 1, "valid": False, "reason": "",
            "mode": cfg["mode"], "calibration_id": self.calibration.calibration_id}
        try:
            if model_fingerprint(context) != cfg["model_sha256"]:
                raise ValueError("arm geometry differs from residual calibration; recalibrate mounts/C")
            if payload.get("q_source") != "measured":
                raise ValueError("measured motor q required")
            q = vector(payload.get("q"), 4, "measured q")
            stamp = _number(payload.get("measurement_monotonic_s"), "motor sample time")
            if stamp <= 0:
                raise ValueError("motor sample time must be positive")
            sensors, verified = _sensors(payload, cfg["max_age_s"], cfg["max_pair_skew_s"])
            rotations = [attitude(s["quaternion_wxyz"]) @ attitude(m)
                         for s, m in zip(sensors, cfg["link_to_sensor_wxyz"])]
            frames = segment_frames(context)
            nominal = _forward_link_tf(context, q)
            n = int(context["n_seg"])
            neutral_q = q.copy()
            neutral_q[2:] = 0
            neutral = _forward_link_tf(context, neutral_q)
            segments = []
            all_angles = []
            for k, (start, end, axis) in enumerate(frames):
                segment = cfg["segments"][k]
                c = vector(segment["c_paper_rad"], n, "C")
                base_r = nominal[start][1] if k == 0 else rotations[k-1]
                relative = base_r.T @ rotations[k]
                rest = neutral[start][1].T @ neutral[end][1]
                rotation = relative @ rest.T
                # Swing/twist projection avoids Euler subtraction and pitch singularities.
                quat = Rotation.from_matrix(rotation).as_quat()
                projection = float(quat[:3] @ axis)
                if math.hypot(projection, quat[3]) < 1e-9:
                    raise ValueError("segment rotation has ambiguous bend-axis twist")
                total = 2*math.atan2(projection, quat[3])
                total += 2*math.pi*round((n*q[k+2]-total)/(2*math.pi))
                off_axis = float(Rotation.from_matrix(
                    Rotation.from_rotvec(axis*total).as_matrix().T @ rotation).magnitude())
                beta, phase = 0.0, "not_used"
                beta_reason = ""
                if cfg["mode"] == "residual":
                    current = (payload.get("motor_currents_ma") or {}).get(str(k+3))
                    current = _number(current, f"segment {k+1} motor current")
                    try:
                        beta, phase = self.currents[k].beta(segment["beta"], current, float(q[k+2]), stamp)
                    except ValueError as exc:
                        beta_reason = str(exc)
                        phase = self.currents[k].phase
                # Eq.8 is tip-first. Reverse once to match proximal-first FK.
                paper = total/n + (np.arange(n)-(n-1)/2)*beta + c
                angles = paper[::-1]
                if not np.isfinite(angles).all():
                    raise ValueError("nonfinite internal angle estimate")
                all_angles.extend(map(float, angles))
                segments.append({"total_bend_rad": float(total), "beta_rad": beta if not beta_reason else None,
                    "current_phase": phase, "i_hold_ma": self.currents[k].hold,
                    "angles_proximal_rad": angles.tolist() if not beta_reason else [], "out_of_plane_rad": off_axis,
                    "reason": beta_reason})
            if any(s["reason"] for s in segments):
                # Do not publish an IMU-only pose under a full residual label.
                result["segments"] = segments
                raise ValueError("; ".join(s["reason"] for s in segments if s["reason"]))
            estimated = _forward_link_tf(context, q, bend_angles=all_angles)
            terminal = context["terminal_link_name"]
            offset = np.asarray(context["old_tip_local_offset"]) + np.asarray(context["grasp_offset_node_local"])
            xyz = lambda links: (links[terminal][0]+links[terminal][1]@offset).tolist()
            result.update(segments=segments, nominal_grasp_xyz=xyz(nominal),
                          estimated_grasp_xyz=xyz(estimated), internal_angles_rad=all_angles,
                          terminal_rotation_world=estimated[terminal][1].tolist(), freshness_verified=verified)
            if any(s["out_of_plane_rad"] > cfg["max_out_of_plane_rad"] for s in segments):
                raise ValueError("measured orientation is outside the planar model")
            if not verified:
                raise ValueError("provisional only: IMU orientation freshness unverified")
            if not cfg["reference_freshness_verified"]:
                raise ValueError("provisional only: mounting reference freshness unverified; recalibrate")
            result["valid"] = True
        except (ValueError, KeyError, TypeError) as exc:
            result["reason"] = str(exc)[:512]
        return result


def calibrate_mounts(payload: Mapping, context: dict, reference_q, *, allow_unverified=False) -> dict:
    """One *externally known* pose identifies mounting rotations, not beta or C.

    The operator must place a straight (zero-bend) arm at the reference pose.
    Motor encoders alone cannot establish a straight physical backbone.
    """
    q = vector(reference_q, 4, "reference q")
    if np.any(q[2:] != 0):
        raise ValueError("mount calibration requires an externally verified straight arm")
    sensors, verified = _sensors(payload, .2, .1)
    if not verified and not allow_unverified:
        raise ValueError("mount calibration requires verified rotation-report freshness")
    links = _forward_link_tf(context, q)
    mounts = []
    for sensor, (_start, end, _axis) in zip(sensors, segment_frames(context)):
        rotation = attitude(sensor["quaternion_wxyz"]).T @ links[end][1]
        mounts.append(Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]].tolist())
    n = int(context["n_seg"])
    raw = {"schema_version": 1, "mode": "imu_only", "link_to_sensor_wxyz": mounts,
           "model_sha256": model_fingerprint(context),
           "reference_freshness_verified": verified,
           "segments": [{"c_paper_rad": [0.0]*n, "beta": None} for _ in range(2)],
           "max_age_s": .2, "max_pair_skew_s": .1, "max_out_of_plane_rad": .15}
    return Calibration.from_dict(raw).raw
