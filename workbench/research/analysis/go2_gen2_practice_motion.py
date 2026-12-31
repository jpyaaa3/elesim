"""Audit a signed public G500 training trace against the measured four-axis motion.

The caller supplies the expected runtime row and an independently held v10
checkpoint. The job ledger still owns file hashes and the remaining tick budget.
This check grants neither walking credit nor permission to promote a policy.
"""
from pathlib import Path

import numpy as np

from .go2_gen2_phase_motion import _measure
from .go2_robust_acceptance_registry import digest, parse, require
from ..experiments.go2_gen2_actor import read
from ..experiments.go2_gen2_surface_phase_path import commanded_path
from ..support import go2_gen2_practical_grip as grip
from ..support.go2_gen2_surface_grip_practice import phase_scene_id


def _bind(case, z, parent, phase790):
    require(isinstance(case, dict) and case.get("boot") is True and "training_limit" in case
            and digest(parse(str(z["case"]))) == digest(case)
            and np.asarray(z["boot"]).shape == () and np.asarray(z["boot"]).item() is True,
            "different G500 training record")
    parent = Path(parent)
    source = grip.original(case, phase790=phase790, replay_parent=parent)
    tag = case["branch"]
    pin = grip.V10[tag]
    updates = np.asarray(z["rl_updates"])
    require(parent.is_file() and not parent.is_symlink() and read(parent, pin)[2] == 10
            and str(z["rl_checkpoint"]) == pin and updates.shape == ()
            and updates.dtype.kind in "iu" and updates.item() == 10,
            "different G500 training parent")
    require(source["scene"] == phase_scene_id(source) and source["gen2_probe"]["axes"] == [0, 1, 2, 3]
            and (case["pair_index"] >= 8 or case["training_limit"] == source["n"]+source["tail"]),
            "different G500 motion or primary budget")
    # go2_gen2_run hashes effective.json, including the original mount path.
    # boot and training_limit are applied only after that plan is registered.
    batch = grip._batch(tag, phase790)
    for row in batch:
        row["robust"].update(path=case["robust"]["path"], sha256=pin)
    require(str(z["plan_hash"]) == grip._digest(batch), "different G500 effective plan")
    return source


def _observations(z):
    ticks = len(z["write"])
    sensors = z["rl_sensors"]
    clock = np.arange(ticks)
    # Both phase790 draws have zero delay. At write k the last post-step
    # encoders belong to physics step k-1, before its kinematic restoration.
    require(ticks > 0 and sensors.shape == (ticks, 26) and np.isfinite(sensors).all()
            and np.array_equal(sensors[:, 0], clock) and np.array_equal(sensors[:, 1], clock)
            and z["arm0"].shape == (14,) and z["arm_dq0"].shape == (12,)
            and np.array_equal(sensors[0, 2:14], z["arm0"][:12])
            and np.array_equal(sensors[0, 14:], z["arm_dq0"])
            and np.array_equal(sensors[1:, 2:14], z["arm_measured"][:-1])
            and np.array_equal(sensors[1:, 14:], z["arm_log"][:-1, 0, :12]),
            "different G500 delivered arm observations")


def analyze(case, z, *, parent, phase790):
    """Verify one DR trajectory, retaining faults and time-limited reserves."""
    try:
        source = _bind(case, z, parent, phase790)
        _observations(z)
        result = _measure(case, z, source, commanded_path(source))
        return dict(result, branch=case["branch"], pair_index=case["pair_index"],
                    sign=case["robust"]["sign"], parent=case["robust"]["sha256"],
                    plan_hash=str(z["plan_hash"]), training_only=True,
                    budget_cut=not result["fault"] and not result["complete"],
                    delivered=result["motion_verified"])
    except (AssertionError, AttributeError, IndexError, KeyError, OSError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete G500 training evidence") from exc
