"""Public M2 comparison of the existing horizontal placement damper."""
from pathlib import Path
from hashlib import sha256

import numpy as np


def initial(s):
    w = s.loads[0]
    if (min(w) <= 5. or np.linalg.norm(s.world_velocity[0]) >= .025
            or np.linalg.norm(s.omega[0]) >= .12):
        return None
    return (w @ s.feet[0, :, :2] / w.sum() - s.pos[0, :2], s.rpy[0, 2], w.sum())


def limit(s, calibration, force, ramp):
    """Limit the existing damper by a quasi-static moment estimate, no reversal."""
    if calibration is None or s.rpy[0, 1] <= .035 or ramp <= 0.:
        return None
    w = s.loads[0]
    if min(w[:2]) <= 5. or w[2:].sum() >= 30.:
        return None
    offset, yaw, weight = calibration
    a = s.rpy[0, 2] - yaw
    c, d = np.cos(a), np.sin(a)
    center = s.pos[0, :2] + np.array([[c, -d], [d, c]]) @ offset
    f = s.feet[0]
    edge = f[1, :2] - f[0, :2]
    width = np.linalg.norm(edge)
    if width <= .001:
        return None
    normal = np.array([-edge[1], edge[0]]) / width
    if np.any((f[2:, :2] - f[0, :2]) @ normal >= 0.):
        return None
    margin = (f[0, :2] - center) @ normal
    height = s.pos[0, 2] - f[:2, 2].mean()
    braking = ramp * (force[:, :2].sum(0) @ normal)
    if height <= .15 or braking <= 0. or braking * height <= weight * margin:
        return None
    scale = max(0., weight * margin / (braking * height))
    force[:, :2] *= scale
    return [weight, margin, height, braking, scale]


PHYSICAL = "8545460cf1262488ac632629b53c2827d6b31e323931b1854abe7850ded93381"


def overlay(expected, entries, config):
    donors, source = config
    if not donors or any(r["scene"] not in donors or "gen2_terrain" in r for r in entries):
        raise ValueError("unregistered flat input")
    result = expected.copy()
    key = "go2_repair_finish.py"
    if key not in result:
        result[key] = source.read_bytes()
    if sha256(result[key]).hexdigest() != PHYSICAL:
        raise ValueError("changed placement damper")
    result[Path(__file__).name] = Path(__file__).read_bytes()
    for key, old, new in (
        (key, "        joints = s.q[0, LEG_ORDER].reshape(4, 3)\n        correction = _reaction_torque",
         """        from go2_gen2_deadline_moment import limit
        self.damper_log = limit(s, getattr(self, 'calibration', None), force, _ease(self.age/6.))
        joints = s.q[0, LEG_ORDER].reshape(4, 3)
        correction = _reaction_torque"""),
        ("go2_compound_trial.py", "    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_moment import initial
    from go2_repair_finish import RepairFinish as CheckFinish
    if 'damper_log' not in CheckFinish._place.__code__.co_names:
        raise ValueError("damper hook missing")
    damper_log=[]"""),
        ("go2_compound_trial.py", "            landing = finish.command(sensed,tau) if finish and age>=24 else None",
         """            if k == 0:
                calibration = initial(sensed)
            if finish is not None and age>=24:
                finish.calibration = calibration
                finish.damper_log = None
            landing = finish.command(sensed,tau) if finish and age>=24 else None
            if finish is not None and age>=24 and finish.damper_log is not None:
                damper_log.append(np.r_[k,finish.damper_log])"""),
        ("go2_compound_trial.py", "write=writes,", "write=writes,damper_log=np.asarray(damper_log).reshape(-1,6),"),
    ):
        text = result[key].decode()
        if text.count(old) != 1:
            raise ValueError("changed actuator path")
        text = text.replace(old, new)
        compile(text, key, "exec")
        result[key] = text.encode()
    return result


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    log = z["damper_log"]
    if (case["scene"] not in config[0] or log.ndim != 2 or log.shape[1] != 6
            or not np.isfinite(log).all() or np.any(np.diff(log[:, 0]) <= 0)
            or np.any(log[:, 3] <= .15) or np.any(log[:, 4] <= 0.)
            or np.any(log[:, 5] < 0.) or np.any(log[:, 5] >= 1.)
            or not np.allclose(log[:, 3]*log[:, 4]*log[:, 5], np.maximum(0., log[:, 1]*log[:, 2]))):
        raise ValueError("incorrect moment log")
    return bare.score(case, z, stand)

