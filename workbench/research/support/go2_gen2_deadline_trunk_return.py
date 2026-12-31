"""Flat public controls for temporary trunk retraction at the CTS handoff."""
from pathlib import Path
import numpy as np


def reserve(brake, sample):
    axis = np.array([np.cos(brake.attitude[2]), np.sin(brake.attitude[2])])
    speed = float(sample.world_velocity[0, :2] @ axis)
    loads = sample.loads[0]
    if speed <= .10 or loads[:2].min() <= 5. or loads[2:].sum() >= .25 * loads.sum():
        return None
    reach = (sample.feet[0, :2, :2] - sample.pos[0, :2]) @ axis
    # Both toes must be behind neutral. Use the 160 ms settling window
    # already assumed in LoadedFinish, never move a landing target.
    deficit = float(np.min(brake.ref["feet"][:2, 0] - reach))
    previous = float(getattr(brake, "trunk_reserve", np.zeros(2)) @ axis)
    amount = min(.030, deficit, .16 * speed)
    if amount <= previous + 1.e-9:
        return None
    brake.trunk_reserve = amount * axis
    return np.array([speed, deficit, previous, amount])


def command(brake, sample, tau, k, trace):
    if not getattr(brake, "guarded", False) or brake.age >= 0:
        return brake.command(sample, tau)
    original = brake._advance
    if "_advance" in vars(brake):
        raise ValueError("unexpected advance override")

    def advance(s):
        original(s)
        if brake.age == 0:
            effect = reserve(brake, s)
            if effect is not None:
                trace.append(np.r_[k, effect])

    brake._advance = advance
    try:
        return brake.command(sample, tau)
    finally:
        del brake._advance


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    mode, donors = config
    if mode == "trunk-restart":
        from . import go2_gen2_deadline_contact_probe as probe
        probe.overlay(expected, entries, donors)
    elif mode not in ("trunk-m2", "trunk-impact") or not donors:
        raise ValueError("invalid trunk study")
    if any(row["scene"] not in donors or "gen2_terrain" in row for row in entries):
        raise ValueError("unexpected physical scenario")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    data = files[key].decode()
    release.check_namespace(data, {"cts_trunk_probe", "cts_trunk_log"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_trunk_return as cts_trunk_probe
    cts_trunk_log=[]"""),
        ("landing = finish.command(sensed,tau) if finish and age>=24 else None",
         "landing = (cts_trunk_probe.command(finish,sensed,tau,k,cts_trunk_log) if last[0] > 0 and not last[1] and last[2] else finish.command(sensed,tau)) if finish and age>=24 else None"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["cts_trunk_log"] = np.asarray(cts_trunk_log).reshape(-1,5)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if data.count(old) != 1:
            raise ValueError("changed landing path")
        data = data.replace(old, new)
    compile(data, key, "exec")
    files[key] = data.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    mode, donors = config
    a = z["cts_trunk_log"]
    if (case["scene"] not in donors or a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0) or np.any(a[:, 1] <= .10) or np.any(a[:, 3] >= a[:, 4])
            or not np.allclose(a[:, 4], np.minimum(.030, np.minimum(.16*a[:, 1], a[:, 2])),
                               rtol=0., atol=1.e-12)):
        raise ValueError("invalid temporary reserve")
    if mode == "trunk-restart":
        from . import go2_gen2_deadline_contact_probe as probe
        return probe.score(case, z, donors, stand)
    return bare.score(case, z, stand)
