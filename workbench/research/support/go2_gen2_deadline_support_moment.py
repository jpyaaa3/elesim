"""Repeated, signed support effort during public turn stops, simulator only."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import go2_gen2_deadline_swing_pulse as hook
else:
    import go2_gen2_deadline_swing_pulse as hook


SIGNS = {"moment-damp": 1., "moment-reverse": -1.}
LOOKAHEAD = .08
MAX_STEP = .005


def geometry(rp, q):
    """Heading frame toe positions and d(height)/dq with the 2 mm toe offset."""
    pose = Rotation.from_euler("xyz", [*rp, 0.])
    hip, thigh, calf = q.reshape(3, 4)
    s, c = np.sin(hip), np.cos(hip)
    a = thigh + calf
    side = np.array([1., -1., 1., -1.])
    front = np.array([1., 1., -1., -1.])
    toe_x = -.213*np.sin(a)-.002*np.cos(a)
    toe_h = .213*np.cos(a)-.002*np.sin(a)
    x, h = toe_x-.213*np.sin(thigh), toe_h+.213*np.cos(thigh)
    y, z = side*.0955*c+h*s, side*.0955*s-h*c
    r = pose.apply(np.column_stack((x+.1934*front, y+.0465*side, z)))
    ux, uy, uz = pose.inv().apply([0., 0., 1.])
    dh = s*uy-c*uz
    jac = np.stack((-z*uy+y*uz, -h*ux+x*dh, -toe_h*ux+toe_x*dh))
    return pose, r, jac


def eligible(u):
    return u[2] != 0. and ((u[0] > 0. and u[1] == 0.) or (u[0] == 0. and u[1] != 0.))


def effort(obs, prior, learned, previous, sign):
    """Project tilt correction onto currently available support moment axes."""
    zero = np.zeros(12), np.zeros(4), np.zeros(2)
    loads = obs[12:16]
    reserve = np.maximum(0., np.minimum(np.minimum(loads, prior), 2.*loads-prior)-7.)
    active = reserve > 0.
    if active.sum() < 2:
        return zero
    pose, feet, jac = geometry(obs[3:5], obs[16:28])
    up = pose.apply([0., 0., 1.])
    # Horizontal rotation error of body up plus the next 80 ms of rotation.
    error = pose.apply(obs[9:12])[:2] + np.array([-up[1], up[0]])/LOOKAHEAD
    lever = np.column_stack((feet[:, 1], -feet[:, 0]))
    lever -= np.average(lever, axis=0, weights=reserve)
    speed = lever @ error
    # Force is exerted on the ground. Body reaction therefore has opposite sign.
    # With just two contacts only one component of the request can be delivered.
    ground = reserve*speed*(sign*.06/max(.2, np.max(np.abs(speed[active]))))
    candidate = (jac*ground).ravel()/20.
    used = np.abs(candidate) > 1.e-12
    if not used.any():
        return zero
    # One scale for all active joints. Separate component clipping would
    # destroy zero net force and could rotate the intended moment.
    room = np.minimum(MAX_STEP, np.minimum(.04-np.abs(learned), .01-np.abs(learned-previous)))
    scale = np.clip(np.min(room[used]/np.abs(candidate[used])), 0., 1.)
    if scale*np.abs(candidate).max() < 1.e-10:
        return zero
    return scale*candidate, scale*ground, -scale*(ground @ lever)


class SupportMoment:
    def __init__(self, study):
        self.sign = SIGNS[study]
        self.extra, self.ground, self.moment = np.zeros(12), np.zeros(4), np.zeros(2)
        self.previous = np.zeros(12)
        self.last = np.zeros(3)
        self.release = self.loads = None
        self.log, self.bases, self.steps, self.forces = [], [], [], []

    def apply(self, k, phase, position, obs, base, learned):
        if k != len(self.log):
            raise ValueError("non-contiguous moment samples")
        if phase == "walk" and obs[:3].any():
            self.last = obs[:3].copy()
        if phase != "decel" or position or obs[:3].any():
            self.release = None
        elif self.release is None:
            self.release = k
        age = k-self.release if self.release is not None else -1
        if k % 2 == 0:
            if 0 <= age < 22 and eligible(self.last) and self.loads is not None:
                self.extra, self.ground, self.moment = effort(
                    obs, self.loads, learned, self.previous, self.sign)
            else:
                self.extra, self.ground, self.moment = np.zeros(12), np.zeros(4), np.zeros(2)
        combined = learned+self.extra
        if (not np.isfinite(combined).all() or np.max(abs(combined)) > .040000000001
                or np.max(abs(combined-self.previous)) > .010000000001
                or (k%2 and not np.array_equal(combined, self.previous))
                or (self.extra.any() and not 0 <= age < 23)):
            raise ValueError("invalid moment limit or phase")
        self.previous = combined
        self.loads = obs[12:16].copy()
        self.log.append(self.extra.copy())
        self.steps.append(self.moment.copy())
        self.forces.append(self.ground.copy())
        self.bases.append(base.copy())
        return self.extra.copy()


def overlay(expected, entries, config):
    study, scenes = config
    sign = "swing-plus" if SIGNS[study] > 0 else "swing-minus"
    files = hook.overlay(expected, entries, (sign, scenes))
    trial, own = "go2_compound_trial.py", Path(__file__)
    before = f"from go2_gen2_deadline_swing_pulse import SwingPulse\n    robust.cts_swing = SwingPulse({sign!r})"
    after = f"from go2_gen2_deadline_support_moment import SupportMoment\n    robust.cts_swing = SupportMoment({study!r})"
    out = '    evidence["cts_swing_step"]'
    if (own.name in files or files[trial].count(before.encode()) != 1
            or files[trial].count(out.encode()) != 1 or b"cts_moment_ground" in files[trial]):
        raise ValueError("unexpected support effort overlay")
    extra = '    evidence["cts_moment_ground"] = np.asarray(robust.cts_swing.forces).reshape(-1,4)\n'
    files[trial] = files[trial].replace(before.encode(), after.encode()).replace(
        out.encode(), (extra+out).encode())
    compile(files[trial], trial, "exec")
    files[own.name] = own.read_bytes()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    study, scenes = config
    if (study not in SIGNS or len(scenes) != 16 or case["scene"] not in scenes
            or case["split"] != "screen" or case.get("gain", 1.) != 1.
            or any(k in case for k in ("ablate", "gen2_terrain", "physical"))):
        raise ValueError("unregistered support moment panel")
    extra, base, step = (z["cts_swing_"+key] for key in ("extra", "base", "step"))
    ground = z["cts_moment_ground"]
    y, phases, obs = z["robust_targets"], z["robust_phase"], z["robust_feedback"]
    n = len(phases)
    if (not n or y.shape != (n, 50) or obs.shape != (n, 52) or extra.shape != (n, 12)
            or base.shape != extra.shape or step.shape != (n, 2) or phases.shape != (n,)
            or ground.shape != (n, 4) or np.abs(ground.sum(axis=1)).max() > 1.e-10
            or not all(np.isfinite(a).all() for a in (y, obs, extra, base, step, ground))
            or not np.array_equal(y[:, 0], np.arange(n)) or not np.isin(y[:, 1], [0., 1.]).all()):
        raise ValueError("invalid support effort records")
    replay = SupportMoment(study)
    for k, row in enumerate(y):
        replay.apply(k, phases[k], bool(row[1]), obs[k], base[k], row[14:26])
    if (any(not np.allclose(a, b, atol=1.e-12, rtol=0.)
            for a,b in ((replay.log, extra), (replay.steps, step), (replay.forces, ground)))
            or not np.array_equal(base+extra, y[:, 26:38])):
        raise ValueError("support effort replay mismatch")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
