"""One signed front-foot command during the first stop, public Sim only."""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


SIGNS = {"swing-plus": 1, "swing-minus": -1}


def toe_goal(q, rpy, foot, sign, budget):
    """Maximum tested horizontal reach preserving both lateral and vertical goals.

    q is the currently requested pose in joint-major order. The bisection
    stays in the continuous inverse-kinematic branch near the original pose.
    """
    if foot not in (0,1) or sign not in (-1,1) or not 0. < budget <= .04:
        raise ValueError("invalid front offset")
    from elesim_sim.robot.go2.home_gait.equations import leg_angles
    from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
    angles = q.reshape(3,4).T
    original = foot_offsets(angles)
    rotation = Rotation.from_euler("xyz", (*rpy[:2], 0.))
    axis = rotation.inv().apply([sign, 0., 0.])
    start, end = 0., .426
    delta = np.zeros_like(angles)
    for _ in range(34):
        distance = (start+end)/2
        moved = original.copy()
        moved[foot] += distance*axis
        change = leg_angles(moved)[foot]-angles[foot]
        if np.max(abs(change)) <= budget:
            delta[foot] = change
            start = distance
        else:
            end = distance
    actual = rotation.apply(foot_offsets(angles+delta)-original)
    expected = np.zeros_like(angles)
    expected[foot,0] = sign*start
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-8)
    return delta.T.ravel(), sign*start


def relative_height(obs):
    from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
    feet = foot_offsets(obs[16:28].reshape(3, 4).T)
    return Rotation.from_euler("xyz", obs[3:6]).apply(feet[:2])[:, 2]


class SwingPulse:
    """Use two consecutive delivered loads and a 20 ms toe-height difference."""
    def __init__(self, study):
        self.sign = SIGNS[study]
        self.start = self.first = None
        self.closed = False
        self.last = np.zeros(3)
        self.previous = np.zeros(12)
        self.extra = np.zeros(12)
        self.step = np.zeros(2)
        self.history = []
        self.log, self.bases, self.steps = [], [], []

    def apply(self, k, phase, position, obs, base, learned):
        if k != len(self.log):
            raise ValueError("swing clock")
        if phase == "walk" and obs[:3].any():
            self.last = obs[:3].copy()
        if self.start is None and phase == "decel":
            self.start = k
        if self.start is not None and (phase != "decel" or position or obs[:3].any()):
            self.closed = True
        if not k%2:
            self.extra = np.zeros(12)
            self.step = np.zeros(2)
            if (self.start is not None and not self.closed and self.first is None and k >= 2
                    and 0 <= k-self.start < 22 and phase == "decel" and not position
                    and not obs[:3].any() and self.last[0] > 0.
                    and self.last[1] == 0. and self.last[2] != 0.):
                force = np.stack((self.history[-1][12:14], obs[12:14]))
                drop = relative_height(self.history[0])-relative_height(obs)
                for i in (0,1):
                    if (np.max(force[:,i]) > 5. or np.min(force[:,1-i]) <= 7.
                            or drop[i] <= .002 or learned[i::4].any()):
                        continue
                    delta, step = toe_goal(base, obs[3:6], i, self.sign, .008)
                    if step and np.max(abs(learned+delta-self.previous)) <= .01:
                        self.first = k
                        self.extra = delta
                        self.step[i] = step
                        break
        total = learned+self.extra
        if (np.max(abs(total)) > .040000000001 or np.max(abs(total-self.previous)) > .010000000001
                or (k%2 and not np.array_equal(total, self.previous))
                or (self.extra.any() and (position or phase != "decel" or obs[:3].any()))):
            raise ValueError("invalid swing pulse or release")
        self.previous = total
        self.history = self.history[-1:] + [obs.copy()]
        self.log.append(self.extra.copy())
        self.bases.append(base.copy())
        self.steps.append(self.step.copy())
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
        check_namespace(files[name].decode(), {"cts_swing", "cts_swing_extra", "SwingPulse"})
    for name, old, new in (
        (trial, "    roll_log=[]", f"""    roll_log=[]
    from go2_gen2_deadline_swing_pulse import SwingPulse
    robust.cts_swing = SwingPulse({study!r})"""),
        (actor, "        offset = self.delta[LEG_ORDER] if position else self.delta",
         """        offset = self.delta[LEG_ORDER] if position else self.delta
        cts_swing_extra = self.cts_swing.apply(k, phase, position, obs, q, self.delta)
        if cts_swing_extra.any():
            q = q + cts_swing_extra"""),
        (trial, "                    if np.any(robust.delta):",
         "                    if np.any(robust.delta) or np.any(robust.cts_swing.extra):"),
        (trial, "    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_swing_extra"] = np.asarray(robust.cts_swing.log).reshape(-1,12)
    evidence["cts_swing_base"] = np.asarray(robust.cts_swing.bases).reshape(-1,12)
    evidence["cts_swing_step"] = np.asarray(robust.cts_swing.steps).reshape(-1,2)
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
        raise ValueError("unregistered swing probe")
    extra, base, step = (z["cts_swing_"+field] for field in ("extra", "base", "step"))
    y, phases, obs = z["robust_targets"], z["robust_phase"], z["robust_feedback"]
    n = len(phases)
    if (not n or y.shape != (n,50) or obs.shape != (n,52) or extra.shape != (n,12)
            or base.shape != extra.shape or step.shape != (n,2) or phases.shape != (n,)
            or not all(np.isfinite(v).all() for v in (y, obs, base, extra, step))
            or not np.array_equal(y[:,0], np.arange(n)) or not np.isin(y[:,1], [0.,1.]).all()):
        raise ValueError("invalid swing records")
    replay = SwingPulse(study)
    for k, row in enumerate(y):
        replay.apply(k, phases[k], bool(row[1]), obs[k], base[k], row[14:26])
    ticks = np.flatnonzero(extra.any(axis=1))
    if (not np.allclose(replay.log, extra, atol=1.e-12, rtol=0.)
            or not np.allclose(replay.steps, step, atol=1.e-12, rtol=0.)
            or not np.array_equal(base+extra, y[:,26:38])
            or (len(ticks) and (len(ticks) != 2 or ticks[0]%2 or ticks[1] != ticks[0]+1))):
        raise ValueError("unverified swing pulse")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
