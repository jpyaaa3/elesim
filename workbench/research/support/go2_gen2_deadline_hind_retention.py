"""Causal rear calf torque-loss probe, limited to a first, public CTS turn stop."""
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_gen2_deadline_swing_pulse as hook
else:
    import go2_gen2_deadline_swing_pulse as hook


SIGNS = {"retention-plus": 1, "retention-minus": -1}


def calf_demand(obs, base):
    """Pre-limit CTS effort using the delivered joint state, before the learned residual."""
    return 20.*(base[10:12] - obs[26:28]) - .5*obs[38:40]


def next_extra(previous, learned, prior_total, desired):
    """Reserve 0.001 rad per update for simultaneous motion of the learned channel."""
    low = max(-.036, previous-.009, -.04-learned, prior_total-.01-learned)
    high = min(.036, previous+.009, .04-learned, prior_total+.01-learned)
    if low > high+1.e-12:
        raise ValueError("infeasible retention update")
    return float(np.clip(desired, low, high))


class HindRetention:
    def __init__(self, study):
        self.sign = SIGNS[study]
        self.prior = self.effort = self.start = self.leg = None
        self.anchor = 0.
        self.closed = self.fading = False
        self.previous = np.zeros(12)
        self.extra = np.zeros(12)
        self.log, self.bases, self.steps = [], [], []

    def _update(self, age, load, effort, learned):
        if self.leg is None and age <= 10:
            for leg in (0, 1):
                if (min(self.prior[14+leg],load[leg]) > 7. and load[1-leg] <= 5.
                        and self.effort[leg] > max(0.,effort[leg])):
                    self.leg = leg
                    self.anchor = self.effort[leg]
                    break
        if self.leg is None:
            return
        leg = self.leg
        # No new force request after a transfer or a lost support. Decay
        # through the same joint envelope, without selecting a second leg.
        if age >= 14:
            self.fading = True
        target = 0. if self.fading else self.sign*max(0.,self.anchor-effort[leg])/20.
        j = 10+leg
        self.extra[j] = next_extra(self.extra[j],learned[j],self.previous[j],target)

    def apply(self, k, phase, position, obs, base, learned):
        if k != len(self.log):
            raise ValueError("out of order retention sample")
        if self.start is None and phase=="decel":
            self.start = k
            self.closed = (self.prior is None or self.prior[0] <= 0.
                           or self.prior[1] != 0. or self.prior[2] == 0.)
        age = -1 if self.start is None else k-self.start
        if age>=0 and (phase!="decel" or position or obs[:3].any() or age>=24):
            self.closed = True
        effort = calf_demand(obs,base)
        if self.leg is not None and (obs[14+self.leg] <= 7. or obs[15-self.leg] > 5.):
            self.fading = True
        if age>=0 and not self.closed and not k%2:
            self._update(age,obs[14:16],effort,learned)
        total = self.extra+learned
        if (not np.isfinite(total).all() or np.max(np.abs(total)) > .040000000001
                or np.max(np.abs(total-self.previous)) > .010000000001
                or (k%2 and not np.array_equal(total,self.previous))
                or (self.extra.any() and (self.closed or not 0<=age<24))):
            raise ValueError("retention exceeded published residual or timing bounds")
        self.previous = total
        self.prior, self.effort = obs.copy(), effort
        self.log.append(self.extra.copy())
        self.bases.append(base.copy())
        self.steps.append(self.extra[10:12].copy())
        return self.extra


def overlay(expected, entries, config):
    study, scenes = config
    sign = "swing-plus" if SIGNS[study] > 0 else "swing-minus"
    files = hook.overlay(expected, entries, (sign, scenes))
    trial, own = "go2_compound_trial.py", Path(__file__)
    before = f"from go2_gen2_deadline_swing_pulse import SwingPulse\n    robust.cts_swing = SwingPulse({sign!r})"
    after = f"from go2_gen2_deadline_hind_retention import HindRetention\n    robust.cts_swing = HindRetention({study!r})"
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
        raise ValueError("unregistered retention panel")
    extra,base,step = (z["cts_swing_"+key] for key in ("extra","base","step"))
    y,phases,obs = z["robust_targets"],z["robust_phase"],z["robust_feedback"]
    n=len(phases)
    if (not n or y.shape!=(n,50) or obs.shape!=(n,52) or extra.shape!=(n,12)
            or base.shape!=extra.shape or step.shape!=(n,2) or phases.shape!=(n,)
            or not all(np.isfinite(a).all() for a in (y,obs,extra,base,step))
            or not np.array_equal(y[:,0],np.arange(n)) or not np.isin(y[:,1],[0.,1.]).all()):
        raise ValueError("invalid retention records")
    replay = HindRetention(study)
    for k,row in enumerate(y):
        replay.apply(k,phases[k],bool(row[1]),obs[k],base[k],row[14:26])
    if (not np.allclose(replay.log,extra,atol=1.e-12,rtol=0.)
            or not np.array_equal(step,extra[:,10:12])
            or not np.array_equal(base+extra,y[:,26:38])):
        raise ValueError("retention replay mismatch")


def score(case,z,config,stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case,z,config)
    return bare.score(case,z,stand)
