"""Public M2 control contrast. Preserve rear support and prefer the shorter forefoot."""
from pathlib import Path
import numpy as np


def choose(brake, s):
    if (not brake.guarded or brake.leg is None or brake.step != 0 or
            len(brake.done) > 1 or any(i < 2 for i in brake.done)):
        return None
    yaw = brake.attitude[2]
    reach = (s.feet[0, :2, :2] - s.pos[0, :2]) @ [np.cos(yaw), np.sin(yaw)]
    leg = int(np.argmin(reach))
    neutral = float(brake.ref['feet'][:2, 0].mean())
    # Keep the longer toe planted when at least a quarter of the nominal
    # forward span is missing and the trunk is pitching toward the toes.
    if (brake.leg == leg or neutral <= 0. or reach[leg] >= .75*neutral
            or reach[1-leg] < .75*neutral or s.rpy[0, 1] <= brake.level[1]):
        return None
    margin = brake._support(s, leg)
    if not np.isfinite(margin) or margin < 0. or min(np.delete(s.loads[0], leg)) <= 5.:
        return None
    return leg, np.r_[brake.leg, leg, reach, neutral, margin, s.loads[0]]


def command(brake, sample, tau, k, history):
    # Scope to one update. The parent's verification and swing timing still
    # execute after the tripod decision. Never replace a deferred transfer.
    if not hasattr(brake, '_transfer') or not hasattr(brake, '_redirect'):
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
    if not donors or any(row["scene"] not in donors for row in entries):
        raise ValueError("unknown public M2 scene")
    result = expected.copy()
    result[Path(__file__).name] = Path(__file__).read_bytes()
    name = 'go2_compound_trial.py'
    source = expected[name].decode()
    for old, new in (
        ('    roll_log=[]', '    roll_log=[]\n    import go2_gen2_deadline_foothold as footing\n    footing_log=[]'),
        ('landing = finish.command(sensed,tau) if finish and age>=24 else None',
         'landing = footing.command(finish,sensed,tau,k,footing_log) if finish and age>=24 else None'),
        ('    if replay:\n        evidence.update(replay.finish())',
         '    evidence["footing"] = np.asarray(footing_log).reshape(-1,11)\n    if replay:\n        evidence.update(replay.finish())'),
    ):
        if source.count(old) != 1:
            raise ValueError("unexpected transfer path")
        source = source.replace(old, new)
    compile(source,name,"exec")
    result[name] = source.encode()
    return result


def worker_sources(template, pins, rows, donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, donors)


def score(case, z, donors, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    log = z['footing']
    if (case["scene"] not in donors or log.ndim != 2 or log.shape[1] != 11
            or not np.isfinite(log).all() or np.any(np.diff(log[:,0]) <= 0)):
        raise ValueError("invalid placement history")
    for tick, old, leg, left, right, neutral, margin, *loads in log:
        if (leg not in (0, 1) or old == leg or old not in range(4)
                or not 0 <= tick < len(z["robust_phase"]) or margin < 0
                or not (left,right)[int(leg)] < .75*neutral <= (right,left)[int(leg)]
                or min(np.delete(loads,int(leg))) <= 5.):
            raise ValueError("unsupported redirect")
    return bare.score(case,z,stand)
