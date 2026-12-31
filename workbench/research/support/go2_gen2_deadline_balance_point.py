"""Estimate stationary fore-aft load bias using delivered contacts only.

Public flat-ground contrast. Change the existing temporary trunk reserve,
never the capture footprint, touchdown conditions, clock or Stand pose.
"""
from pathlib import Path

import numpy as np


def estimate(s):
    load = np.asarray(s.loads[0], dtype=float)
    if (not np.all(load > 5.) or np.linalg.norm(s.world_velocity[0]) > .025
            or np.linalg.norm(s.omega[0]) > .12):
        return 0.
    yaw = s.rpy[0, 2]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    points = np.asarray(s.feet[0, :, :2], dtype=float) - s.pos[0, :2]
    return float((load / load.sum()) @ points @ axis)


def reserve(brake, sample, bias):
    # Keep the original 10 mm allowance and one toe radius for uncertainty.
    # Never stack on top of an existing reserve. Use the same 30 mm limit.
    axis = np.array([np.cos(brake.attitude[2]), np.sin(brake.attitude[2])])
    original = float(getattr(brake, "trunk_reserve", np.zeros(2)) @ axis)
    rear = sample.loads[0, 2:].sum() / max(1., sample.loads[0].sum())
    extra = np.clip(bias - .010 - .022, 0., .030)
    if rear >= .25 or extra <= original + 1.e-9:
        return None
    brake.trunk_reserve = extra * axis
    return np.array([bias, rear, original, extra])


def command(brake, sample, tau, k, bias, log):
    if (not getattr(brake, "guarded", False) or brake.age >= 0 or bias <= .032):
        return brake.command(sample, tau)
    original = brake._advance
    if "_advance" in vars(brake):
        raise ValueError("unexpected advance override")

    def advance(s):
        original(s)
        if brake.age == 0:
            effect = reserve(brake, s, bias)
            if effect is not None:
                log.append(np.r_[k, effect])

    brake._advance = advance
    try:
        return brake.command(sample, tau)
    finally:
        del brake._advance


def overlay(expected, entries, donors):
    if not donors or any(r["scene"] not in donors or "gen2_terrain" in r for r in entries):
        raise ValueError("unexpected flat-ground scene")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    data = files[key].decode()
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_balance_point as bp
    bp_log=[]"""),
        ("        projected = lead.estimate(k,domain.sensor.capture_tick,sensed,n) if lead else sensed",
         """        if k == 0:
            bp_bias = bp.estimate(sensed)
        projected = lead.estimate(k,domain.sensor.capture_tick,sensed,n) if lead else sensed"""),
        ("landing = finish.command(sensed,tau) if finish and age>=24 else None",
         "landing = bp.command(finish,sensed,tau,k,bp_bias,bp_log) if finish and age>=24 else None"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["bp_bias"] = bp_bias
    evidence["bp_log"] = np.asarray(bp_log).reshape(-1,5)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if data.count(old) != 1:
            raise ValueError("changed phase entry")
        data = data.replace(old, new)
    compile(data, key, "exec")
    files[key] = data.encode()
    return files


def worker_sources(template, pins, rows, donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, donors)


def score(case, z, donors, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    a = z["bp_log"]
    bias = float(z["bp_bias"])
    if (case["scene"] not in donors or not np.isfinite(bias)
            or a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0) or np.any(a[:, 1] != bias)
            or np.any(a[:, 2] >= .25) or np.any(a[:, 3] >= a[:, 4])
            or not np.allclose(a[:, 4], np.clip(bias-.032, 0., .030), rtol=0, atol=1.e-12)):
        raise ValueError("invalid bias compensation")
    return bare.score(case, z, stand)
