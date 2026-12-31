"""Audit instrumented E2 and its E1-H nominal control independently of replay.

The CLI is restricted to public xd development records. For training, call
delivered(raw, expected_case) after the plan and checkpoint have been pinned.
Physical misses are reported separately from corrupt or incomplete evidence.
"""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_compound_score import commanded, solver_audit
from .go2_robust_acceptance_arm import _CLAWS, _HINGES, _observations
from .go2_robust_acceptance_registry import checked_path, fingerprint, parse, require
from .go2_robust_domain import _agree, domain_checks
from ..experiments.go2_lead_admission import admission
from ..experiments.go2_robust_reserve_cases import _validate_sensors
from ..experiments.go2_robust_routes import CommandHistory


def _schedule(case):
    """Nominal family labels survive even though all four clocks are zero."""
    if case.get("suite") == "E2":
        _validate_sensors(case)
        return
    require(case.get("suite") == "E1" and case.get("group") == "H"
            and case.get("split") == "train" and case.get("branch", "").startswith("nominal-"),
            "unregistered nominal instrumented control")
    p = case["physical"]
    zero = {name: [[0, 0]] for name in ("joints", "loads", "arm", "imu")}
    require(p["delay_ticks"] == zero and case["delay"] == 0 and case["gyro_sigma"] == 0.,
            "nominal delay or gyro noise")
    require(p["upper_mass_kg"] == 4.5 and p["com_mm"] == [0., 0.]
            and p["foot_friction"] == [.8]*4 and p["leg_gain"] == [1.]*4
            and case["mu"] == case["gain"] == 1. and not case.get("push")
            and all(e["type"] == "arm" for e in case["events"]),
            "nominal physics or applied perturbation")


def _actor(z, case, rows, columns, *, off=False):
    """Bind every context row to its actual arm, four clocks and routing."""
    k = len(rows)-1
    required = {"rl_sensors", "rl_clock", "rl_checkpoint", "robust_policy_raw", "route_log",
                "landing_log", "arm_dq0"}
    require(required.issubset(z) and "rl_arm_source" not in z, "missing E2 actor history")
    require(case.get("command_history") and case.get("guarded_landing")
            and case.get("event_stop") and (case.get("ablate") == "off" if off else "ablate" not in case), "unexpected control path")
    require(str(z["rl_checkpoint"]) == case["robust"]["sha256"], "incorrect actor checkpoint")
    clocks = z["sensor_timestamp"]
    observed = z["rl_clock"]
    require(observed.dtype.kind in "iu" and observed.shape == (k, 4)
            and np.array_equal(observed, clocks[:-1]), "policy acquisition clocks")
    arm = _observations(z, case, rows, columns, full=True)
    require(arm["actor_samples"] == k, "missing actor samples")
    route = CommandHistory(admission(z["arm0"])[0])
    for t, (u, stamp) in enumerate(zip(rows[:, 56:59], clocks[:, 0], strict=True)):
        route.update(t, u, int(stamp))
    _agree(z["route_log"], route.log, "unexpected command history")
    return arm


def _servo(z, case, rows, learned, *, off=False):
    k = len(rows)-1
    writes, stages = z["write"], z["stages"]
    require(writes.shape == (k, 19) and np.isfinite(writes).all()
            and np.isin(writes[:, 1], [0, 1]).all() and stages.shape == (k+1,)
            and all(solver_audit(z, case, writes)), "motor writer or independent boot")
    force = np.where(rows[:k, 56:59].any(axis=1), "walk", "decel")
    phase = np.where(writes[:, 1], stages[:k], force)
    require(np.array_equal(phase, z["robust_phase"]), "actuator phase")
    targets = z["robust_targets"]
    require(targets.shape == (k, 50), "incomplete motor targets")
    raw = z["robust_policy_raw"] if learned else np.zeros((k, 12))
    request = np.zeros_like(raw) if off else raw
    _agree(targets[:, 2:14], request, "unrecorded residual request")
    _agree(raw[1::2], raw[:k-1:2], "odd-tick actor change")
    even = targets[::2, 14:26]
    previous = np.vstack((np.zeros((1, 12)), even[:-1]))
    _agree(even, np.clip(np.clip(request[::2], -.04, .04), previous-.01, previous+.01),
           "bad applied residual", 1.e-12)


def _check(z, case, *, learned, off=False):
    if off:
        require(learned and case.get("split") == "development" and case.get("suite") == "E2"
                and "train_block" not in case, "off is restricted to public E2 controls")
    require(case.get("path") == "D2"
            and case.get("boot") is True and case.get("tail", 220) == 220,
            "expected independent D2 instrumented trial")
    require(parse(str(z["case"])) == case, "worker input diverged from expected case")
    _schedule(case)
    require(not case["dynamic"] or (case.get("arm_diagnostics") and case.get("release_arm_servo")),
            "arm diagnostics or servo release")
    rows = z["rows"]
    k, horizon = len(rows)-1, case["n"]+220
    limit = case.get("training_limit", horizon)
    require(type(limit) is int and 0 < k <= limit <= horizon and (str(z["fault"]) or k == limit),
            "missing or excess motor transitions")
    require(rows.shape == (k+1, 59) and np.isfinite(rows).all(), "invalid measured history")
    _agree(rows[:, 56:59], commanded(case, k), "operator command", 1.e-10)
    names = z["arm_joint_names"].tolist()
    columns = [i for i, name in enumerate(names) if "claw" not in name]
    arm_shape = (k, 3, 14) if case.get("arm_diagnostics") else (0,)
    require(len(names) == 14 and tuple(names[i] for i in columns) == _HINGES
            and set(names)-set(_HINGES) == _CLAWS and z["arm0"].shape == (14,)
            and z["arm_log"].shape == arm_shape and np.isfinite(z["arm_log"]).all(),
            "arm order or measurement history")
    if learned:
        arm = _actor(z, case, rows, columns, off=off)
    else:
        require(not any(key.startswith("rl_") for key in z) and "robust_policy_raw" not in z,
                "actor fields in zero control")
        arm = _observations(z, case, rows, columns, full=True)
    _servo(z, case, rows, learned, off=off)
    # This also reconstructs independent delay schedules and gyro draws,
    # the physical PD with per-leg gains, each force and material transition,
    # the actual assembly mass, plate offset, arm motion and contact history.
    physical, issues = domain_checks(z, case)
    if str(z["fault"]):
        issues.append((k, str(z["fault"])))
    cut = not str(z["fault"]) and k < horizon
    return dict(name=case["name"], motor_ticks=k, truncated=cut, issues=issues,
                actor_samples=arm["actor_samples"], physical=physical)


def delivered(z, case):
    """Check a pinned training case on the instrumented physical path."""
    require(case.get("split") == "train" and case.get("robust", {}).get("mode") == "context"
            and "train_block" in case and "training_limit" in case and "evidence" not in case,
            "expected E2 context training record")
    return _check(z, case, learned=True)


def development(root):
    """Read only the existing public xd01..03 zero controls and their manifests."""
    out = []
    for batch in ("xd01", "xd02", "xd03"):
        folder = root/batch
        plan = folder/"plans"/(batch+".json")
        digest = fingerprint(plan)
        registered = parse(plan.read_text())
        manifest = parse((folder/"checks/domain.json").read_text())
        by_name = {row["name"]: row for row in manifest}
        require(len(registered) == len(by_name) == len(manifest), "missing public xd metadata")
        for case in registered:
            require(case["split"] == "development" and case["robust"] == {"mode": "zero"},
                    "unexpected public control")
            record = by_name.pop(case["name"])
            require(record["plan"] == digest, "changed development plan")
            path = checked_path(folder, "results/"+case["name"]+".npz", record["sha256"])
            with np.load(path, allow_pickle=False) as data:
                raw = dict(data)
            require(str(raw["plan_hash"]) == digest, "trajectory from another plan")
            info = _check(raw, dict(case, boot=True), learned=False)
            out.append(dict(batch=batch, sha256=record["sha256"], **info))
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(development(parser.parse_args().root), indent=2, allow_nan=False))
