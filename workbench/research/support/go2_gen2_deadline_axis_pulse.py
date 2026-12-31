"""One signed 20 ms pulse in the first deceleration. Public simulation only."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SIGNS = {"axis-plus": 1., "axis-minus": -1.}


def proposal(rpy, gyro, q, loads, previous):
    """Unit damping, using delivered sensors only. No world velocity input."""
    none = np.zeros(12), np.zeros(4)
    for a, size in ((rpy, 3), (gyro, 3), (q, 12), (loads, 4), (previous, 4)):
        if a.shape != (size,) or not np.isfinite(a).all():
            raise ValueError("invalid pulse input")
    rot = Rotation.from_euler("xyz", rpy)
    xrate, yrate, _ = rot.apply(gyro)
    # d(world vertical component of body up)/dt < 0 as total tilt grows.
    xup, yup, _ = rot.apply([0., 0., 1.])
    if xrate*yup - yrate*xup >= 0.:
        return none
    # Require load at both observed ticks, and margin for one more tick
    # under linear extrapolation. A forecast cannot guarantee contact.
    w = np.maximum(0., np.minimum(np.minimum(loads, previous), 2.*loads-previous)-7.)
    active = w > 0.
    if active.sum() < 2:
        return none
    hip, thigh, calf = q.reshape(3, 4)
    s, c = np.sin(hip), np.cos(hip)
    a = thigh+calf
    side = np.array([1., -1., 1., -1.])
    front = np.array([1., 1., -1., -1.])
    # Include the 2 mm foot-sphere offset in both FK and its derivative.
    toe_x = -.213*np.sin(a)-.002*np.cos(a)
    toe_h = .213*np.cos(a)-.002*np.sin(a)
    x, h = toe_x-.213*np.sin(thigh), toe_h+.213*np.cos(thigh)
    y, z = side*.0955*c + h*s, side*.0955*s - h*c
    r = rot.apply(np.column_stack((x+.1934*front, y+.0465*side, z)))
    r -= np.average(r, axis=0, weights=w)
    speed = xrate*r[:, 1]-yrate*r[:, 0]
    force = w*speed*(.06/max(.2, np.max(abs(speed[active]))))
    ux, uy, uz = rot.inv().apply([0., 0., 1.])
    dh = s*uy-c*uz
    jac = np.stack((-z*uy+y*uz, -h*ux+x*dh, -toe_h*ux+toe_x*dh))
    delta = (jac*force).ravel()/20.
    peak = np.max(abs(delta))
    if peak <= 1.e-10:
        return none
    scale = .005/max(.005, peak)
    return scale*delta, scale*force


class AxisPulse:
    """No stop number, score, environment, next command or future time as input."""

    def __init__(self, study):
        self.sign = SIGNS[study]
        self.start = self.first = None
        self.loads = None
        self.previous = np.zeros(12)
        self.extra = np.zeros(12)
        self.force = np.zeros(4)
        self.log, self.bases, self.forces = [], [], []

    def apply(self, k, phase, position, obs, base, learned):
        if k != len(self.log):
            raise ValueError("pulse clock")
        if self.start is None and phase == "decel":
            self.start = k
        if not k % 2:
            self.force = np.zeros(4)
            self.extra = np.zeros(12)
            if (self.first is None and self.start is not None and self.loads is not None
                    and 0 <= k-self.start < 22 and phase == "decel" and not position
                    and not obs[:3].any()):
                delta, force = proposal(obs[3:6], obs[9:12], obs[16:28], obs[12:16], self.loads)
                if (delta.any() and np.max(abs(learned)+abs(delta)) <= .04
                        and np.max(abs(learned-self.previous)+abs(delta)) <= .01):
                    self.first = k
                    self.extra = self.sign*delta
                    self.force = self.sign*force
        total = learned+self.extra
        if (np.max(abs(total-self.previous)) > .010000000001 or np.max(abs(total)) > .040000000001
                or (k % 2 and not np.array_equal(total, self.previous))
                or (self.extra.any() and (position or phase != "decel" or obs[:3].any()))):
            raise ValueError("invalid signed impulse or return")
        self.log.append(self.extra.copy())
        self.bases.append(base.copy())
        self.forces.append(self.force.copy())
        self.loads = obs[12:16].copy()
        self.previous = total
        return self.extra


def overlay(expected, entries, config):
    from .go2_gen2_deadline_release_window import check_namespace
    study, scenes = config
    if (study not in SIGNS or len(scenes) != 16 or len(entries) != 16
            or {r["scene"] for r in entries} != scenes
            or any("ablate" in r or not r["name"].startswith("actor-") or "gen2_terrain" in r
                   or r["split"] != "screen" for r in entries)):
        raise ValueError("signed probe requires original public v10 only")
    files = expected.copy()
    own = Path(__file__)
    if own.name in files:
        raise ValueError("unexpected probe source")
    files[own.name] = own.read_bytes()
    trial, actor = "go2_compound_trial.py", "go2_robust_control.py"
    for name in (trial, actor):
        check_namespace(files[name].decode(), {"cts_axis", "cts_axis_extra", "AxisPulse"})
    for name, old, new in (
        (trial, "    roll_log=[]", f"""    roll_log=[]
    from go2_gen2_deadline_axis_pulse import AxisPulse
    robust.cts_axis = AxisPulse({study!r})"""),
        (actor, "        offset = self.delta[LEG_ORDER] if position else self.delta",
         """        offset = self.delta[LEG_ORDER] if position else self.delta
        cts_axis_extra = self.cts_axis.apply(k, phase, position, obs, q, self.delta)
        if cts_axis_extra.any():
            q = q + cts_axis_extra"""),
        (trial, "    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_axis_extra"] = np.asarray(robust.cts_axis.log).reshape(-1,12)
    evidence["cts_axis_base"] = np.asarray(robust.cts_axis.bases).reshape(-1,12)
    evidence["cts_axis_force"] = np.asarray(robust.cts_axis.forces).reshape(-1,4)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        source = files[name].decode()
        if source.count(old) != 1:
            raise ValueError("unrecognized pulse interface " + name)
        source = source.replace(old, new)
        compile(source, name, "exec")
        files[name] = source.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    study, scenes = config
    if (study not in SIGNS or case["scene"] not in scenes or "ablate" in case
            or "gen2_terrain" in case or "physical" in case or case.get("gain", 1.) != 1.):
        raise ValueError("unregistered pulse")
    extra, base, force = z["cts_axis_extra"], z["cts_axis_base"], z["cts_axis_force"]
    y, phases, obs = z["robust_targets"], z["robust_phase"], z["robust_feedback"]
    n = len(phases)
    if (not n or y.shape != (n, 50) or obs.shape != (n, 52) or extra.shape != (n, 12)
            or base.shape != extra.shape or force.shape != (n, 4) or phases.shape != (n,)
            or not all(np.isfinite(v).all() for v in (y, obs, base, extra, force))
            or not np.array_equal(y[:, 0], np.arange(n)) or not np.isin(y[:, 1], [0., 1.]).all()):
        raise ValueError("invalid pulse records")
    replay = AxisPulse(study)
    for k, row in enumerate(y):
        replay.apply(k, phases[k], bool(row[1]), obs[k], base[k], row[14:26])
    expected = np.flatnonzero(extra.any(1))
    if (not np.allclose(replay.log, extra, rtol=0., atol=1.e-12)
            or not np.allclose(replay.forces, force, rtol=0., atol=1.e-10)
            or not np.array_equal(base+extra, y[:, 26:38]) or np.max(abs(force.sum(1))) > 1.e-9
            or (len(expected) and (len(expected) != 2 or expected[0] % 2 or expected[1] != expected[0]+1))):
        raise ValueError("unverified pulse")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
