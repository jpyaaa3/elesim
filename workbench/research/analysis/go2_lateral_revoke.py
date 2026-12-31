"""Trace a revoked Stand and replay commands on the *unchanged* sensor stream.

This is a diagnostic of controller inputs and outputs. It cannot certify the
closed-loop motion of a changed controller. No candidate or registry is written.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_lateral_support import describe, registered_inputs
from ..experiments.go2_lateral_damping import (
    LoadedFinish, LateralDamping, LateralSupport, _conservative_rate,
)


def sample(row):
    """The 52-channel delivered observation already includes noise and delay."""
    if row.shape != (52,) or not np.isfinite(row).all():
        raise ValueError("Incomplete delivered sample")
    return SimpleNamespace(
        pos=row[None, :3], rpy=row[None, 3:6],
        rot=Rotation.from_euler("xyz", row[None, 3:6]).inv(),
        loads=row[None, 6:10], world_velocity=row[None, 10:13],
        omega=row[None, 13:16], q=row[None, 16:28], dq=row[None, 28:40],
        feet=row[40:].reshape(1, 4, 3),
    )


def replay(file, ref):
    with np.load(file, allow_pickle=False) as z:
        n = json.loads(str(z["case"]))["n"]
        stand = z["stand"]
        sensed = z["domain_sensed"][n:]
        trace = z["trace"][n:]
        writes = z["write"][n:]
    if len(writes) != 220 or len(sensed) != 221:
        raise ValueError("Replay requires a complete lateral release")

    methods = [LoadedFinish(ref, stand), LateralSupport(ref, stand, {"mode": "load"}),
               LateralSupport(ref, stand, {"mode": "landing"}),
               LateralDamping(ref, stand, {"mode": "landing", "damp": True})]
    damper = methods[-1]
    errors, active, rates = [], [], []
    for t in range(24, 220):
        s = sample(sensed[t])
        previous = damper.previous_rate
        goals = [m.command(s, trace[t, 15:27]) for m in methods]
        if all(goal is None for goal in goals) and not writes[t, 1]:
            continue
        if any(goal is None for goal in goals) or not writes[t, 1]:
            raise ValueError("Different command owner or catch time")
        base, load, landing, damped = goals
        errors.append([np.max(abs(diff)) for diff in (
            base - writes[t, 7:], load - base, landing - load, damped - landing)])
        if not np.array_equal(damped, landing):
            active.append(t)
            rates.append(_conservative_rate(previous, damper.previous_rate, s.omega[0]))
    peaks = np.max(errors, axis=0)
    if peaks[0] > 1.e-5:
        raise ValueError("Baseline reconstruction disagrees with original leg writes")
    return peaks, active, rates


def run(root):
    registry, _ = registered_inputs(root, None)
    with np.load(root/"src/home_gait/loaded_stand.npz") as z:
        ref = dict(z)
    cases = [c for c in registry.values() if c.get("condition", "").startswith("N-random-")
             and c["key"] in ("AQ", "AE", "DQ", "DE") and c["path"] == "D2"
             and "lateral_support" not in c]
    if len(cases) != 16:
        raise ValueError("Incomplete frozen input inventory")
    for case in cases:
        file = root/"results"/(case["name"] + ".npz")
        summary, ticks = describe(file, ref, case)
        peaks, active, rates = replay(file, ref)
        print(case["condition"], "reconstruction/load/landing/damping", peaks,
              "nonzero damping ticks", len(active), active[:1], active[-1:])
        if case["condition"] != "N-random-H4-AQ":
            continue
        with np.load(file, allow_pickle=False) as z:
            n = case["n"]
            rows, sensed = z["rows"][n:], z["domain_sensed"][n:]
        print(summary["order"], "sustained from", summary["stable_from"])
        correction = dict(zip(active, rates))
        for t in range(86, 97):
            print(t, ticks[t]["failed"] or "Stand", ticks[t]["speed_mm_s"],
                  ticks[t]["omega_rad_s"], "actual", rows[t, 17:20],
                  "delivered", sensed[t, 13:16], "used", correction.get(t))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
