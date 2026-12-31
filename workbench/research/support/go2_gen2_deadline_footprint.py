"""Offline turning pitch bias correction. No access to future commands."""
from collections import deque
from pathlib import Path

import numpy as np


def _vertical_slew(previous, desired, bound):
    # Independent clipping of knee and thigh can turn a downward extension
    # into fore-aft motion. Keep each leg on its IK ray when the slew permits.
    out = np.zeros((3, 4))
    old = previous.reshape(3, 4)
    move = desired.reshape(3, 4)
    for leg in range(2):
        last, step = old[:, leg], move[:, leg]
        peak = np.max(abs(step))
        if peak:
            active = step != 0.
            limits = (last[active] * np.sign(step[active]) + .005) / abs(step[active])
            candidate = step * max(0., min(1., bound / peak, min(limits)))
            if np.max(abs(candidate - last)) <= .005 + 1.e-12:
                out[:, leg] = candidate
                continue
        # A new CTS target may put the entire ray outside the reachable box.
        # Withdraw the old correction along its own ray for this one tick.
        out[:, leg] = last * (1. - .005 / max(.005, np.max(abs(last))))
    return out.ravel()


class Footprint:
    def __init__(self, *, lateral=False, level=False):
        if lateral and level:
            raise ValueError("separate public controls")
        self.lateral = lateral
        self.level = level
        self.history = deque(maxlen=48)
        self.reach = 0.
        self.delta = np.zeros(12)
        self.previous = None
        self.release = 0
        self.trace = []

    def apply(self, k, sample, command, target):
        if self.previous != k - 1:
            self.history.clear()
            self.reach = 0.
            self.delta.fill(0.)
            self.release = 0
        self.previous = k
        eligible = ((not command[0] and command[1]) if self.lateral
                    else (command[0] > 0. and not command[1]))
        if eligible and command[2]:
            self.release = 0
            self.history.append(float(sample.rpy[0, 1]))
        else:
            self.history.clear()
            self.release += 1
        mean = np.mean(self.history) if len(self.history) == 48 else 0.
        height = float(sample.pos[0, 2])
        # The level trace reports displacement at the front hip station.
        lever = .1934 if self.level else height
        goal = np.clip(lever * np.sin(max(0., mean - np.deg2rad(4.))), 0., .012)
        self.reach += np.clip(goal - self.reach, -.0005, .0005)
        if self.reach < 1.e-12:
            self.reach = 0.
        desired = np.zeros(12)
        if self.reach:
            from elesim_sim.robot.go2.home_gait.equations import leg_angles
            from elesim_sim.robot.go2.home_gait.straight_tracking import foot_offsets
            local = foot_offsets(target.reshape(3, 4).T)
            if self.level:
                # Extend the front legs under a sustained nose-down bias.
                # Leave rear clearance and the horizontal IK goal unchanged.
                moved = local.copy()
                moved[:2, 2] -= np.clip(local[:2, 0] * self.reach / lever, 0., .012)
                shift = leg_angles(moved) - leg_angles(local)
            else:
                shift = leg_angles(local + [self.reach, 0., 0.]) - leg_angles(local)
            desired = shift.T.flatten()
        bound = max(0., 24 - self.release) * .005
        if self.level:
            self.delta = _vertical_slew(self.delta, desired, min(.04, bound))
        else:
            desired *= .04 / max(.04, np.max(abs(desired)))
            desired = np.clip(desired, -bound, bound)
            self.delta += np.clip(desired - self.delta, -.005, .005)
        if not self.delta.any():
            return target
        self.trace.append(np.r_[k, mean, height, self.reach, self.delta])
        return target + self.delta


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    mode, donors = config
    if mode in ("footprint-restart", "sidefoot-restart", "level-restart"):
        from . import go2_gen2_deadline_contact_probe as probe
        probe.overlay(expected, entries, donors)
    elif mode not in ("footprint-m2", "footprint-impact", "sidefoot-m2", "sidefoot-impact",
                      "level-m2", "level-impact") or not donors:
        raise ValueError("invalid footprint study")
    if any(row["scene"] not in donors or "gen2_terrain" in row for row in entries):
        raise ValueError("unexpected physical scenario")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    data = files[key].decode()
    release.check_namespace(data, {"cts_footprint", "cts_bias_goal", "Footprint"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_footprint import Footprint
    cts_footprint = Footprint()"""),
        ("            demand = 20*(gait.cts[0]-s.q[0])-.5*dq", """            cts_bias_goal = gait.cts[0]
            if event_stop and entry is None and age < 24:
                cts_bias_goal = cts_footprint.apply(k,sensed,u,cts_bias_goal)
            demand = 20*(cts_bias_goal-s.q[0])-.5*dq"""),
        ("goal=robust.target(k,sensed,u,gait.cts[0],False,",
         "goal=robust.target(k,sensed,u,cts_bias_goal,False,"),
        ("    if replay:\n        evidence.update(replay.finish())", """    evidence["cts_footprint"] = np.asarray(cts_footprint.trace).reshape(-1,16)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if data.count(old) != 1:
            raise ValueError("changed CTS path")
        data = data.replace(old, new)
    if mode.startswith("sidefoot-"):
        data = data.replace("cts_footprint = Footprint()", "cts_footprint = Footprint(lateral=True)")
    if mode.startswith("level-"):
        data = data.replace("cts_footprint = Footprint()", "cts_footprint = Footprint(level=True)")
    compile(data, key, "exec")
    files[key] = data.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    mode, donors = config
    a = z["cts_footprint"]
    if (case["scene"] not in donors or a.ndim != 2 or a.shape[1] != 16 or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0) or np.any(abs(a[:, 4:]) > .04000001)
            or np.any(a[:, 3] < 0.) or np.any(a[:, 3] > .01200001)):
        raise ValueError("invalid footprint correction")
    if mode.startswith("level-") and np.any(a[:, 4:].reshape(-1, 3, 4)[:, :, 2:]):
        raise ValueError("front extension changed hind targets")
    if mode in ("footprint-restart", "sidefoot-restart", "level-restart"):
        from . import go2_gen2_deadline_contact_probe as probe
        return probe.score(case, z, donors, stand)
    return bare.score(case, z, stand)
