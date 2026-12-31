"""Test signed vertical damping on the first public forward-turn stop only."""
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_gen2_deadline_swing_pulse as hook
else:
    import go2_gen2_deadline_swing_pulse as hook


SIGNS = {"compress-plus": 1, "compress-minus": -1}


def vertical_jacobian(obs):
    """Toe sphere centre height derivatives in joint-major order, including the 2 mm offset."""
    roll, pitch = obs[3:5]
    ux, uy, uz = -np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)
    hip, thigh, calf = obs[16:28].reshape(3,4)
    side = .0955*np.array([1., -1., 1., -1.])
    c, s = np.cos(hip), np.sin(hip)
    angle = thigh+calf
    calf_z = .213*np.cos(angle)-.002*np.sin(angle)
    calf_x = -.213*np.sin(angle)-.002*np.cos(angle)
    depth = .213*np.cos(thigh)+calf_z
    reach = -.213*np.sin(thigh)+calf_x
    dz = uy*s-uz*c
    return np.stack((uy*(depth*c-side*s)+uz*(side*c+depth*s),
                     -ux*depth+dz*reach, -ux*calf_z+dz*calf_x))


def request(prior, obs, sign, jac):
    """J^T times a signed reduction of upward support, converted by the actual torque-mode Kp."""
    speed = min(prior[8],obs[8])
    weight = np.minimum(prior[12:16],obs[12:16])
    support = weight > 7.
    if speed <= 0. or not support[:2].any() or not support[2:].any():
        return np.zeros(12)
    # No requested force on a leg that has just lost contact. Keep the
    # direction of each leg's vertical effort as its joint budget binds.
    strength = min(1.,speed/.12)
    force = np.where(support,.20*(weight-5.),0.)
    bound = .032*20./np.maximum(np.max(np.abs(jac),axis=0),1.e-12)
    return (sign*strength*jac*np.minimum(force,bound)/20.).ravel()


def advance(previous, learned, desired, prior_total):
    """Interpolate per leg, not per joint. Use the remaining slew after the actor."""
    start = learned+previous
    delta = (desired-previous).reshape(3,4)
    # Actor and extra are individually rate-limited. Protect their sum too.
    up = np.minimum(.04,prior_total+.01)-start
    down = np.maximum(-.04,prior_total-.01)-start
    room = np.where(delta>0.,up.reshape(3,4),down.reshape(3,4))
    ratio = np.divide(room,delta,out=np.ones_like(delta),where=delta!=0.)
    rate = .008/np.maximum(np.abs(delta).max(axis=0),1.e-12)
    scale = np.clip(np.minimum(np.min(ratio,axis=0),rate),0.,1.)
    return np.where(scale >= 1.-1.e-12,desired.reshape(3,4),
                    previous.reshape(3,4)+delta*scale).ravel()


class Compress:
    def __init__(self, study):
        self.sign = SIGNS[study]
        self.start = self.prior = None
        self.active = self.closed = False
        self.previous = self.extra = np.zeros(12)
        self.step = np.zeros(2)
        self.log, self.bases, self.steps = [], [], []

    def apply(self, k, phase, position, obs, base, learned):
        if k != len(self.log):
            raise ValueError("wrong compression clock")
        if phase == "decel" and self.start is None:
            self.start = k
            self.closed = (self.prior is None or self.prior[0] <= 0. or
                           self.prior[1] != 0. or self.prior[2] == 0.)
        age = -1 if self.start is None else k-self.start
        if age >= 0 and (phase != "decel" or position or obs[:3].any() or age >= 24):
            self.closed = True
        if not k%2 and not self.closed and age >= 0:
            jac = vertical_jacobian(obs)
            desired = request(self.prior,obs,self.sign,jac) if age < 14 else np.zeros(12)
            if not self.active and age <= 8 and desired.any():
                self.active = True
            if self.active:
                self.extra = advance(self.extra, learned, desired, self.previous)
                self.step = (jac*self.extra.reshape(3,4)).sum(axis=0).reshape(2,2).sum(axis=1)
        total = self.extra+learned
        if (not np.isfinite(total).all() or np.max(np.abs(total)) > .040000000001
                or np.max(np.abs(total-self.previous)) > .010000000001
                or (k%2 and not np.array_equal(total,self.previous))
                or (self.extra.any() and (self.closed or not 0 <= age < 24))):
            raise ValueError("invalid combined correction or release outside first stop")
        self.previous = total
        self.prior = obs.copy()
        self.log.append(self.extra.copy())
        self.steps.append(self.step.copy())
        self.bases.append(base.copy())
        return self.extra


def overlay(expected,entries,config):
    study, scenes = config
    if study not in SIGNS:
        raise ValueError("unknown compression sign")
    sign = "swing-plus" if SIGNS[study]>0 else "swing-minus"
    files = hook.overlay(expected,entries,(sign,scenes))
    trial, own = "go2_compound_trial.py", Path(__file__)
    before = f"from go2_gen2_deadline_swing_pulse import SwingPulse\n    robust.cts_swing = SwingPulse({sign!r})"
    after = f"from go2_gen2_deadline_compress import Compress\n    robust.cts_swing = Compress({study!r})"
    if own.name in files or files[trial].count(before.encode()) != 1:
        raise ValueError("unexpected 1206 trial")
    files[trial] = files[trial].replace(before.encode(),after.encode())
    compile(files[trial],trial,"exec")
    files[own.name] = own.read_bytes()
    return files


def worker_sources(template,pins,rows,config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template,pins),rows,config)


def verify(case,z,config):
    study, scenes = config
    if (study not in SIGNS or len(scenes)!=16 or case["scene"] not in scenes
            or case["split"]!="screen" or "ablate" in case or "gen2_terrain" in case
            or "physical" in case or case.get("gain",1.)!=1.):
        raise ValueError("unregistered compression")
    extra, base, step = (z["cts_swing_"+key] for key in ("extra","base","step"))
    y, phases, obs = z["robust_targets"],z["robust_phase"],z["robust_feedback"]
    n = len(phases)
    if (not n or y.shape!=(n,50) or obs.shape!=(n,52) or extra.shape!=(n,12)
            or base.shape!=extra.shape or step.shape!=(n,2) or phases.shape!=(n,)
            or not all(np.isfinite(v).all() for v in (y,obs,base,extra,step))
            or not np.array_equal(y[:,0],np.arange(n)) or not np.isin(y[:,1],[0.,1.]).all()):
        raise ValueError("invalid compression records")
    replay = Compress(study)
    for k,row in enumerate(y):
        replay.apply(k,phases[k],bool(row[1]),obs[k],base[k],row[14:26])
    if (not np.allclose(replay.log,extra,atol=1.e-12,rtol=0.)
            or not np.allclose(replay.steps,step,atol=1.e-12,rtol=0.)
            or not np.array_equal(base+extra,y[:,26:38])):
        raise ValueError("unverified compression")


def score(case,z,config,stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case,z,config)
    return bare.score(case,z,stand)
