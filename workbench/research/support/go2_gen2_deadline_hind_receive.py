"""Signed touchdown effort on the lighter rear leg in the first public turn stop."""
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_gen2_deadline_swing_pulse as hook
else:
    import go2_gen2_deadline_swing_pulse as hook


SIGNS = {"receive-down": 1, "receive-up": -1}


def receiver(before, now):
    """Identify the weak rear toe opposite a loaded diagonal, including initial unloading."""
    for leg in (2, 3):
        support = 5-leg
        front = 3-support
        if min(before[support],now[support],before[front],now[front]) <= 7.:
            continue
        if now[leg] <= 5. or (now[leg] < before[leg] < before[support]
                              and now[leg] < now[support]):
            return leg
    return None


def height_gradient(obs,leg):
    """Height derivative of the rear collision sphere with the actual 2 mm toe offset."""
    roll,pitch=obs[3:5]
    x,y,z=-np.sin(pitch),np.sin(roll)*np.cos(pitch),np.cos(roll)*np.cos(pitch)
    hip,knee,calf=obs[16+leg:28:4]
    side=.0955 if leg==2 else -.0955
    a=knee+calf
    s,c=np.sin(hip),np.cos(hip)
    dx=-.213*np.sin(a)-.002*np.cos(a)
    depth=.213*np.cos(a)-.002*np.sin(a)
    reach=dx-.213*np.sin(knee)
    total=depth+.213*np.cos(knee)
    vertical=y*s-z*c
    return np.array([y*(total*c-side*s)+z*(side*c+total*s),
                     -x*total+vertical*reach, -x*depth+vertical*dx])


def within_budget(extra, learned, previous, desired):
    """Keep both the learned and the injected effort inside the shared command limits."""
    lo=np.maximum.reduce([np.full(3,-.036),extra-.009,-.04-learned,previous-.01-learned])
    hi=np.minimum.reduce([np.full(3,.036),extra+.009,.04-learned,previous+.01-learned])
    if (lo>hi+1.e-12).any():
        raise ValueError("infeasible receive effort")
    limited=np.clip(desired,lo,hi)
    return np.where(np.abs(limited)<1.e-13,0.,limited)


class HindReceive:
    def __init__(self,study):
        self.sign=SIGNS[study]
        self.start=self.prior=self.leg=None
        self.closed=self.light=self.fading=False
        self.extra=np.zeros(12)
        self.previous=np.zeros(12)
        self.log,self.bases,self.steps=[],[],[]

    def apply(self,k,phase,position,obs,base,learned):
        if k!=len(self.log):
            raise ValueError("discontinuous receive clock")
        if self.start is None and phase=="decel":
            self.start=k
            self.closed=(self.prior is None or self.prior[0]<=0.
                         or self.prior[1]!=0. or self.prior[2]==0.)
        age=-1 if self.start is None else k-self.start
        if age>=0 and (phase!="decel" or position or obs[:3].any() or age>=24):
            self.closed=True
        if not self.closed and age>=0:
            if self.leg is None and age<=8 and k%2==0:
                self.leg=receiver(self.prior[12:16],obs[12:16])
            if self.leg is not None:
                # Latch contact on the 100 Hz clock, even between actor updates.
                load=obs[12+self.leg]
                if load<=5.:
                    self.light=True
                elif self.light or load>=self.prior[12+self.leg]:
                    self.fading=True
                if age>=14:
                    self.fading=True
                if not k%2:
                    idx=slice(self.leg,12,4)
                    jac=height_gradient(obs,self.leg)
                    peak=np.max(abs(jac))
                    # J transpose times a vertical effort with the largest joint at its budget.
                    desired=(np.zeros(3) if self.fading or peak<1.e-8 else
                             -self.sign*.036*jac/peak)
                    self.extra[idx]=within_budget(self.extra[idx],learned[idx],self.previous[idx],desired)
        total=self.extra+learned
        if (not np.isfinite(total).all() or np.max(abs(total))>.040000000001
                or np.max(abs(total-self.previous))>.010000000001
                or (k%2 and not np.array_equal(total,self.previous))
                or (self.extra.any() and (self.closed or not 0<=age<24))):
            raise ValueError("receive command violates combined limits or phase")
        self.previous=total
        self.prior=obs.copy()
        self.log.append(self.extra.copy())
        self.bases.append(base.copy())
        self.steps.append(self.extra[10:12].copy())
        return self.extra.copy()

def overlay(expected, entries, config):
    study, scenes = config
    sign = "swing-plus" if SIGNS[study] > 0 else "swing-minus"
    files = hook.overlay(expected, entries, (sign, scenes))
    trial, own = "go2_compound_trial.py", Path(__file__)
    before = f"from go2_gen2_deadline_swing_pulse import SwingPulse\n    robust.cts_swing = SwingPulse({sign!r})"
    after = f"from go2_gen2_deadline_hind_receive import HindReceive\n    robust.cts_swing = HindReceive({study!r})"
    if own.name in files or files[trial].count(before.encode())!=1:
        raise ValueError("unexpected CTS study overlay")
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
        raise ValueError("unregistered receive panel")
    extra,base,step = (z["cts_swing_"+key] for key in ("extra","base","step"))
    y,phases,obs = z["robust_targets"],z["robust_phase"],z["robust_feedback"]
    n=len(phases)
    if (not n or y.shape!=(n,50) or obs.shape!=(n,52) or extra.shape!=(n,12)
            or base.shape!=extra.shape or step.shape!=(n,2) or phases.shape!=(n,)
            or not all(np.isfinite(a).all() for a in (y,obs,extra,base,step))
            or not np.array_equal(y[:,0],np.arange(n)) or not np.isin(y[:,1],[0.,1.]).all()):
        raise ValueError("invalid receive records")
    replay = HindReceive(study)
    for k,row in enumerate(y):
        replay.apply(k,phases[k],bool(row[1]),obs[k],base[k],row[14:26])
    if (not np.allclose(replay.log,extra,atol=1.e-12,rtol=0.)
            or not np.array_equal(step,extra[:,10:12])
            or not np.array_equal(base+extra,y[:,26:38])):
        raise ValueError("receive replay mismatch")


def score(case,z,config,stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case,z,config)
    return bare.score(case,z,stand)
