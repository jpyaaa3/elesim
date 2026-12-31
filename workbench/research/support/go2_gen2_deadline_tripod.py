"""Compare two legal support triangles before committing to the second swing."""
from pathlib import Path

import numpy as np


def permitted(first, front, rear, pitch, old, new, loads):
    return (first in (2, 3) and front in (0, 1) and rear == (first ^ 1)
            and np.all(np.isfinite(loads)) and np.isfinite(old) and np.isfinite(new)
            and np.min(loads) > 5. and pitch > np.deg2rad(4.)
            and loads[2:].sum() < .25*loads.sum() and loads[rear] < loads[front]
            and new > old >= 0.)


def choose(brake, sample):
    if (not brake.guarded or len(brake.done) != 1 or brake.done[0] not in (2, 3)
            or brake.leg not in (0, 1) or brake.step != 0):
        return None
    first, front = brake.done[0], brake.leg
    rear = first ^ 1
    pitch = sample.rpy[0, 1]
    loads = sample.loads[0]
    old, new = (brake._support(sample, i) for i in (front, rear))
    if permitted(first, front, rear, pitch, old, new, loads):
        return rear, np.r_[first, front, rear, pitch, old, new, loads]
    return None


def command(brake, sample, tau, k, history, forward_turn):
    # The original transfer owns the touchdown count and vetoes. Select a
    # different legal leg only before the remaining speed/roll checks run.
    if not forward_turn or not hasattr(brake, '_transfer') or not hasattr(brake, '_redirect'):
        return brake.command(sample, tau)
    original = brake._transfer
    if '_transfer' in vars(brake):
        raise ValueError("unexpected instance override")

    def transfer(s):
        original(s)
        change = choose(brake, s)
        if change is not None:
            leg, fields = change
            brake._redirect(s, leg)
            history.append(np.r_[k, fields])

    brake._transfer = transfer
    try:
        return brake.command(sample, tau)
    finally:
        del brake._transfer


def overlay(expected, entries, donors):
    if (len(donors) != 16 or any(r["scene"] not in donors or "gen2_terrain" in r for r in entries)):
        raise ValueError("unregistered flat controls")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    source = expected[key].decode()
    from . import go2_gen2_deadline_release_window as release
    release.check_namespace(source, {"cts_tripod", "cts_leg_log", "cts_forward_turn"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_tripod as cts_tripod
    cts_leg_log=[]
    cts_forward_turn=False"""),
        ("            if event_stop:\n                if not np.any(u) and release is None:", """            if event_stop:
                if np.any(u):
                    cts_forward_turn = bool(u[0] > 0 and not u[1] and u[2])
                if not np.any(u) and release is None:"""),
        ("landing = finish.command(sensed,tau) if finish and age>=24 else None",
         "landing = cts_tripod.command(finish,sensed,tau,k,cts_leg_log,cts_forward_turn) if finish and age>=24 else None"),
        ("    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_leg_order"] = np.asarray(cts_leg_log).reshape(-1,11)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if source.count(old) != 1:
            raise ValueError("unexpected transfer path")
        source = source.replace(old, new)
    compile(source, key, "exec")
    files[key] = source.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, donors, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    log = z['cts_leg_order']
    if (case["scene"] not in donors or log.ndim != 2 or log.shape[1] != 11
            or not np.isfinite(log).all() or np.any(np.diff(log[:, 0]) <= 0)):
        raise ValueError("invalid placement history")
    for tick, first, front, rear, pitch, old, new, *loads in log:
        if (not 0 <= tick < len(z["robust_phase"]) or tick != int(tick)
                or first not in (2, 3) or front not in (0, 1) or rear not in (2, 3)
                or not permitted(int(first), int(front), int(rear), pitch, old, new, np.array(loads))
                or not np.array_equal(loads, z["robust_feedback"][int(tick), 12:16])):
            raise ValueError("unsupported redirect")
    return bare.score(case, z, stand)
