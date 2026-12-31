"""Public v10 diagnostic. Bound the longitudinal tracker by measured support."""
from collections import deque
from pathlib import Path

import numpy as np


MODES = ("track", "reserve", "coupled", "front", "deficit", "support")


class SpeedGuard:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown speed guard")
        self.mode = mode
        self.history = deque(maxlen=40)
        self.previous = None
        self.bias = 0.
        self.trace = []

    def apply(self, tick, u, sample, nominal):
        if self.previous != (tick-1, tuple(u)):
            self.history.clear()
            self.slow_ticks = 0
            self.bias = 0.
        self.previous = tick, tuple(u)
        if not u[0] or u[1] or not u[2]:
            return nominal
        yaw = sample.rpy[0, 2]
        speed = sample.world_velocity[0, :2] @ [np.cos(yaw), np.sin(yaw)]
        load = np.maximum(0., sample.loads[0])
        self.history.append((speed, load[2:].sum(), load.sum(), sample.rpy[0, 1]))
        if len(self.history) < self.history.maxlen:
            return nominal
        vx, rear, total, pitch = np.mean(self.history, axis=0)
        share = rear / max(1., total)
        # Avoid double integration with TurnTracker. Cancel a fraction of
        # measured speed error, with a slow slew over multiple CTS calls.
        correction = 0.
        if self.mode != "reserve":
            correction = np.clip(.6*(u[0]-vx), -.05, .05)
        if self.mode != "track" and u[0] > 0:
            risk = np.clip((.31-share)/.15, 0., 1.) * np.clip((pitch-.065)/.07, 0., 1.)
            correction -= .07*risk
        if u[0] < 0 and self.mode in ("front", "deficit", "support"):
            # Do not perturb a well-tracked reverse turn. Require sustained
            # underspeed after the launch window before adding rearward demand.
            self.slow_ticks = self.slow_ticks + 1 if vx > .90*u[0] else 0
            if self.mode == "front" or self.slow_ticks < 10:
                correction = 0.
            else:
                correction = min(0., correction)
        if self.mode == "support" and u[0] > 0:
            correction = -.07*risk
        target = np.clip(correction, -.08, .05)
        self.bias += np.clip(target-self.bias, -.002, .002)
        result = nominal.copy()
        result[0] += self.bias
        self.trace.append(np.r_[tick, vx, share, pitch, nominal[0], self.bias, result[0]])
        return result


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_contact_probe as probe
    mode, donors = config
    if mode not in MODES:
        raise ValueError("unregistered longitudinal guard")
    probe.overlay(expected, entries, donors)
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    key = "go2_compound_trial.py"
    text = files[key].decode()
    for anchor, extra in (
        ("    roll_log=[]", f"\n    from go2_gen2_deadline_speed import SpeedGuard\n    guard_vx = SpeedGuard({mode!r})"),
        ("                last = tracker.command(u,sensed)*gain", "\n                last = guard_vx.apply(k,u,sensed,last)"),
        ("    if replay:\n        evidence.update(replay.finish())", '\n    evidence["guard_vx"] = np.asarray(guard_vx.trace).reshape(-1,7)'),
    ):
        if text.count(anchor) != 1:
            raise ValueError("changed longitudinal path")
        text = text.replace(anchor, anchor+extra)
    compile(text, key, "exec")
    files[key] = text.encode()
    return files


def score(case, z, config, stand):
    from . import go2_gen2_deadline_contact_probe as probe
    rows = z["guard_vx"]
    if (rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all()
            or (not len(rows) and not str(z["fault"]))
            or np.any(rows[:, 5] < -.080001) or np.any(rows[:, 5] > .050001)
            or np.any(np.diff(rows[:, 0]) <= 0)
            or not np.allclose(rows[:, 4]+rows[:, 5], rows[:, 6], rtol=0, atol=1e-7)):
        raise ValueError("invalid speed guard trace")
    return probe.score(case, z, config[1], stand)


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)
