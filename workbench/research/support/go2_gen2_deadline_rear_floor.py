"""Public flat-ground diagnostic for lost rear stance during Stand return."""
from hashlib import sha256
from pathlib import Path

import numpy as np


def restore(brake, sample, now, nxt):
    # Work after the stock floor blend. Correct only its remaining vertical
    # error. A stance toe has a world anchor even before its first swing.
    up = sample.rot[0].apply([0., 0., 1.])
    gap = sample.pos[0, 2] + now @ up - brake.anchors[:, 2]
    previous = getattr(brake, "rear_extension", np.zeros(4))
    extra = np.zeros(4)
    for i in (2, 3):
        if i == brake.leg and brake.step < brake.swing_ticks:
            continue
        if sample.loads[0, i] <= 5.:
            extent = previous[i] + .003
        else:
            extent = previous[i] - .002
        extra[i] = max(0., min(.020, gap[i], extent))
    brake.rear_extension = extra
    brake.rear_log = np.r_[gap[2:], sample.loads[0, 2:], extra[2:]]
    if extra.any():
        # Share the displacement so the finite difference has no step kick.
        shift = extra[:, None] * up
        now[2:] -= shift[2:]
        nxt[2:] -= shift[2:]


PHYSICAL_FINISH = "af056e8933fa303be71daa79974747c1cd3f3e32da483b332de3e0a5cd68582a"


def overlay(expected, entries, config):
    donors, source = config
    if not donors or any(row["scene"] not in donors or "gen2_terrain" in row for row in entries):
        raise ValueError("unregistered flat input")
    result = expected.copy()
    key = "go2_compound_finish.py"
    # The original worker inherits this module from its frozen Sim source.
    # Bind the complete file explicitly before inserting the stance hook.
    if key not in result:
        result[key] = source.read_bytes()
    if sha256(result[key]).hexdigest() != PHYSICAL_FINISH:
        raise ValueError("changed floor controller")
    result[Path(__file__).name] = Path(__file__).read_bytes()
    for key, old, replacement in (
        ("go2_compound_finish.py", "        q = leg_angles(now)", """        from go2_gen2_deadline_rear_floor import restore
        restore(self, s, now, nxt)
        q = leg_angles(now)"""),
        ("go2_compound_trial.py", "    roll_log=[]", """    roll_log=[]
    from go2_compound_finish import LoadedFinish as RearFloorFinish
    if "restore" not in RearFloorFinish._place.__code__.co_names:
        raise ValueError("rear floor hook absent")
    rear_log=[]"""),
        ("go2_compound_trial.py", "            landing = finish.command(sensed,tau) if finish and age>=24 else None",
         """            landing = finish.command(sensed,tau) if finish and age>=24 else None
            if finish is not None and hasattr(finish, 'rear_log'):
                rear_log.append(np.r_[k,finish.rear_log])
                del finish.rear_log"""),
        ("go2_compound_trial.py", "    if replay:\n        evidence.update(replay.finish())",
         """    evidence["rear_floor"] = np.asarray(rear_log).reshape(-1,7)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        text = result[key].decode()
        if text.count(old) != 1:
            raise ValueError("unknown landing control")
        text = text.replace(old, replacement)
        compile(text, key, "exec")
        result[key] = text.encode()
    return result


def worker_sources(template, pins, rows, donors):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, donors)


def score(case, z, config, stand):
    donors, _ = config
    from ..analysis import go2_gen2_deadline_bare as bare
    a = z["rear_floor"]
    if (case["scene"] not in donors or a.ndim != 2 or a.shape[1] != 7
            or not np.isfinite(a).all() or np.any(np.diff(a[:, 0]) <= 0)
            or np.any(a[:, 5:] < 0.) or np.any(a[:, 5:] > .02000001)
            or np.any(a[:, 5:] > np.maximum(0., a[:, 1:3]) + 1.e-8)):
        raise ValueError("invalid floor extension")
    return bare.score(case, z, stand)
