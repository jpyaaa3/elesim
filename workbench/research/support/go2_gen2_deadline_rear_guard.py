"""Public bilateral hind support test during the return to Stand."""
from pathlib import Path
import numpy as np


def guard(brake, sample, k, log):
    leg = brake.leg
    if leg not in (2, 3) or brake.step != 0:
        return
    pitch = float(sample.rpy[0,1] - brake.level[1])
    load = float(sample.loads[0,leg ^ 1])
    # Step zero still commands a planted toe. Never revoke a swing in flight.
    # Use the established preload threshold when the nose is below level.
    if pitch > .035 and load <= 15.:
        log.append([k, leg, load, pitch, brake.level[1]])
        brake.leg = None
        brake.phase = "transfer"
        brake.held_transfers += 1


def command(brake, sample, tau, k, log):
    if not getattr(brake, "guarded", False):
        return brake.command(sample, tau)
    original = brake._advance
    if "_advance" in vars(brake):
        raise ValueError("unexpected advance override")

    def advance(s):
        original(s)
        guard(brake, s, k, log)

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
    import go2_gen2_deadline_rear_guard as rg
    rear_holds=[]"""),
        ("landing = finish.command(sensed,tau) if finish and age>=24 else None",
         "landing = rg.command(finish,sensed,tau,k,rear_holds) if finish and age>=24 else None"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["rear_holds"] = np.asarray(rear_holds).reshape(-1,5)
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
    a = z["rear_holds"]
    if (case["scene"] not in donors or a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all()
            or np.any(np.diff(a[:,0]) <= 0) or not np.isin(a[:,1], [2,3]).all()
            or np.any(a[:,2] > 15.) or np.any(a[:,3] <= .035)):
        raise ValueError("invalid rear transfer")
    return bare.score(case, z, stand)
