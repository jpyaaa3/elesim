"""Keep the downward component until a second hind contact is confirmed."""
from hashlib import sha256
from pathlib import Path

import numpy as np


def retry(brake, s, previous, active, delta, adjust):
    """Use the delivered sample. Only defer retraction after a missed confirmation."""
    leg = brake.leg
    if len(brake.done) != 2 or leg not in (2, 3) or brake.step < brake.swing_ticks:
        return adjust
    loaded = s.loads[0, leg] > 5.
    if not loaded and getattr(brake, "cts_first_seen", False):
        brake.cts_retry = True
    if loaded and brake.bearing == 1:
        brake.cts_first_seen = True
        if getattr(brake, "cts_retry", False):
            return defer(brake, s, previous, active, delta, adjust)
    return adjust


def confirm(brake, s, previous, active, delta, adjust):
    leg = brake.leg
    if (not hasattr(brake, "release_tick") or leg not in (2, 3)
            or brake.done != [leg ^ 1] or brake.step < brake.swing_ticks
            or brake.bearing != 1 or s.loads[0, leg] <= 5.):
        return adjust
    return defer(brake, s, previous, active, delta, adjust)


def defer(brake, s, previous, active, delta, adjust):
    leg = brake.leg
    # Restore only the missed component normal to the flat ground. The
    # original decayed weight, swing state and two-reading check remain live.
    up = s.rot[0].apply([0., 0., 1.])
    row = active.index(leg)
    amount = float((adjust[row] - previous[leg]*delta[leg]) @ up)
    if previous[leg] <= brake.floor_weight[leg] or amount <= 0.:
        return adjust
    amount = min(.010, amount)
    out = adjust.copy()
    out[row] -= amount * up
    brake.contact_debit = [leg, brake.step, s.loads[0, leg], previous[leg],
                           brake.floor_weight[leg], amount]
    return out


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_rear_floor as floor
    from . import go2_gen2_deadline_release_window as release
    mode, donors, source = config
    if mode == "touchdown":
        from . import go2_gen2_deadline_contact_probe as probe
        probe.overlay(expected, entries, donors)
    elif mode not in ("touchdown-m2", "third-m2", "third-impact"):
        raise ValueError("unregistered cohort")
    if not donors or any(r["scene"] not in donors or "gen2_terrain" in r for r in entries):
        raise ValueError("invalid flat controls")
    files = expected.copy()
    landing, trial = "go2_compound_finish.py", "go2_compound_trial.py"
    if landing not in files:
        files[landing] = source.read_bytes()
    if sha256(files[landing]).hexdigest() != floor.PHYSICAL_FINISH:
        raise ValueError("unexpected landing code")
    files[Path(__file__).name] = Path(__file__).read_bytes()
    release.check_namespace(files[landing].decode(), {"cts_contact_probe"})
    release.check_namespace(files[trial].decode(), {"cts_contact_rows", "ContactFinish"})
    for key, old, new in (
        (landing, "            adjust = self.floor_weight[active, None]*delta[active]",
         """            adjust = self.floor_weight[active, None]*delta[active]
            import go2_gen2_deadline_touchdown as cts_contact_probe
            adjust = cts_contact_probe.confirm(self, s, previous_weight, active, delta, adjust)"""),
        (trial, "    roll_log=[]", """    roll_log=[]
    from go2_compound_finish import LoadedFinish as ContactFinish
    if "confirm" not in ContactFinish._place.__code__.co_names:
        raise ValueError("missing touchdown correction")
    cts_contact_rows=[]"""),
        (trial, "            landing = finish.command(sensed,tau) if finish and age>=24 else None",
         """            landing = finish.command(sensed,tau) if finish and age>=24 else None
            if finish is not None and hasattr(finish, "contact_debit"):
                cts_contact_rows.append(np.r_[k,finish.contact_debit])
                del finish.contact_debit"""),
        (trial, "    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_touchdown"] = np.asarray(cts_contact_rows).reshape(-1,7)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if mode.startswith("third-"):
            new = new.replace("cts_contact_probe.confirm(", "cts_contact_probe.retry(")
            new = new.replace('if "confirm" not in ContactFinish', 'if "retry" not in ContactFinish')
        text = files[key].decode()
        if text.count(old) != 1:
            raise ValueError("changed touchdown path")
        text = text.replace(old, new)
        compile(text, key, "exec")
        files[key] = text.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    a = z["cts_touchdown"]
    if (case["scene"] not in config[1] or a.ndim != 2 or a.shape[1] != 7
            or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0)
            or not np.isin(a[:, 1], [2,3]).all() or np.any(a[:, 3] <= 5.)
            or np.any(a[:, 4] <= a[:, 5]) or np.any(a[:, 6] <= 0.)
            or np.any(a[:, 6] > .010)):
        raise ValueError("invalid single-contact correction")
    if config[0] == "touchdown":
        from . import go2_gen2_deadline_contact_probe as probe
        return probe.score(case, z, config[1], stand)
    return bare.score(case, z, stand)
