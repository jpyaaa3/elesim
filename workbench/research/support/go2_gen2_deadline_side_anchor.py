"""Public probe of the lateral landing reference during the first front swing."""
from pathlib import Path

import numpy as np


def align(brake, sample):
    leg = brake.leg
    previous = getattr(brake, "_anchor_load", None)
    loads = sample.loads[0]
    brake._anchor_load = loads.copy()
    if (leg not in (0, 1) or brake.done != [3-leg] or previous is None
            or brake.step != brake.swing_ticks//2):
        return None
    z = sample.feet[0, :, 2]
    gap = z[leg] - np.median(np.delete(z, leg))
    shift = brake.targets[leg, :2] - brake.anchors[leg, :2]
    if (not 0. <= previous[leg] <= 5. or not 0. <= loads[leg] <= 5.
            or gap <= .005 or np.max(abs(shift)) <= .05):
        return None
    # The original swing has unit weight at its midpoint. Its trajectory and
    # destination stay fixed. Avoid blending back toward the takeoff point.
    brake.anchors[leg, :2] = brake.targets[leg, :2]
    return np.r_[leg, previous[leg], loads[leg], gap, shift]


def command(brake, sample, tau, k, last, trace):
    if last[0] or not last[1] or not last[2] or not hasattr(brake, "floor_return"):
        return brake.command(sample, tau)
    original = brake._place
    if "_place" in vars(brake):
        raise ValueError("unexpected landing override")

    def place(s):
        decision = align(brake, s)
        if decision is not None:
            trace.append(np.r_[k, decision])
        return original(s)

    brake._place = place
    try:
        return brake.command(sample, tau)
    finally:
        del brake._place


def overlay(expected, entries, donors):
    from . import go2_gen2_deadline_release_window as release
    if not donors or any(r["scene"] not in donors or "gen2_terrain" in r for r in entries):
        raise ValueError("unexpected lateral trial")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    data = files[key].decode()
    release.check_namespace(data, {"cts_anchor_probe", "cts_anchor_rows"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_side_anchor as cts_anchor_probe
    cts_anchor_rows=[]"""),
        ("landing = finish.command(sensed,tau) if finish and age>=24 else None",
         "landing = cts_anchor_probe.command(finish,sensed,tau,k,last,cts_anchor_rows) if finish and age>=24 else None"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["cts_anchor_log"] = np.asarray(cts_anchor_rows).reshape(-1,7)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if data.count(old) != 1:
            raise ValueError("changed lateral path")
        data = data.replace(old, new)
    compile(data, key, "exec")
    files[key] = data.encode()
    return files


def worker_sources(template, pins, rows, donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, donors)


def score(case, z, donors, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    a = z["cts_anchor_log"]
    if (case["scene"] not in donors or a.ndim != 2 or a.shape[1] != 7
            or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0)
            or not np.isin(a[:, 1], [0,1]).all() or np.any(a[:, 2:4] < 0.)
            or np.any(a[:, 2:4] > 5.) or np.any(a[:, 4] <= .005)
            or np.any(np.abs(a[:, 5:]).max(axis=1) <= .05)):
        raise ValueError("invalid anchor switch")
    return bare.score(case, z, stand)
