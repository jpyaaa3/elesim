"""Public stop probe. Redistribute a committed ramp before rear unloading."""
from pathlib import Path

import numpy as np


def at_risk(pitch, loads, previous):
    rear = float(loads[2] + loads[3])
    front = float(loads[0] + loads[1])
    total = front + rear
    return (pitch > 0. and front > 7. and 7. <= rear < .30*total and rear < previous
            and 2.*rear-previous < .10*total)


def interpolate(low, high, target):
    span = float((high-low).sum())
    if span < 1.e-12:
        return low
    return low + np.clip((target-low.sum())/span, 0., 1.)*(high-low)


def reshape(previous_cts, previous_tick, tail):
    """Reduce the worst remaining CTS drop at fixed area on both clocks.

    The first sample is consumed by CTS. The last is zero at age 24.
    Only the committed time law is used. No later states are sampled.
    """
    old = np.asarray(tail, dtype=float)
    if (old.ndim != 1 or not 3 <= len(old) <= 23 or old[-1] != 0.
            or not 0. < previous_tick <= previous_cts + 1.e-10 <= 1.+2.e-10
            or not np.isfinite(old).all() or old[0] > previous_tick + 1.e-10
            or (np.diff(old) > 0.).any()):
        return None
    even = old[:-1:2]
    area = even.sum()
    limit = -np.diff(np.r_[previous_tick, old]).min()
    peak = -np.diff(np.r_[previous_cts, even, 0.]).min()
    # For a given drop bound, decrease immediately or as late as possible.
    # Between these envelopes every intermediate sum is attainable.
    start, end = 0., peak
    i = np.arange(len(even))
    for _ in range(42):
        d = (start+end)/2
        step = min(d, 2*limit)
        low = np.maximum(0., max(previous_cts-d, previous_tick-limit)-i*step)
        high = np.minimum(previous_tick, np.minimum((len(even)-i)*step, (len(old)-1-2*i)*limit))
        if (low <= high).all() and low.sum() <= area <= high.sum():
            end = d
            solution = interpolate(low, high, area)
        else:
            start = d
    if peak-end < 1.e-7:
        return None
    # Move halfway toward the minimax solution. Intervening 100 Hz
    # samples must also reach zero without a harder late brake.
    new = np.zeros_like(old)
    new[:-1:2] = (even+solution)/2
    left, right = new[:-2:2], new[2::2]
    lo = np.maximum(right, left-limit)
    hi = np.minimum(left, right+limit)
    other = old[1::2].sum()
    if (lo > hi+1.e-10).any() or other < lo.sum()-1.e-10 or other > hi.sum()+1.e-10:
        return None
    new[1:-1:2] = interpolate(lo, hi, other)
    if (abs(new[0]-old[0]) < 1.e-8 or abs(new.sum()-old.sum()) > 1.e-9
            or abs(new[::2].sum()-area) > 1.e-9
            or np.diff(np.r_[previous_tick, new]).max() > 1.e-9
            or -np.diff(np.r_[previous_tick, new]).min() > limit+1.e-9
            or -np.diff(np.r_[previous_cts, new[::2], 0.]).min() >= peak):
        return None
    return new


class LoadRamp:
    def __init__(self):
        self.rows = []
        self.history = []
        self.start = -1

    def apply(self, k, age, clock, brake, sample, last, actual):
        if k != len(self.rows):
            raise ValueError("discontinuous load ramp clock")
        if age <= 0:
            self.start = -1
        loads = sample.loads[0]
        if (self.start < 0 and clock and 2 <= age <= 12 and k >= 2
                and last[0] > 0. and last[1] == 0. and last[2] != 0.
                and hasattr(brake, "ramp_factor") and getattr(brake, "departing", None) is None
                and at_risk(sample.rpy[0, 1], loads, self.history[0])):
            tail = [brake.ramp_factor(j) for j in range(age, 25)]
            new = reshape(self.rows[-2][7]/last[0], self.rows[-1][7]/last[0], tail)
            if new is not None:
                self.start = k
                self.plan = np.outer(new, last)
        output = actual
        if self.start >= 0 and age < 24:
            output = self.plan[k-self.start]
        self.rows.append((k, age, int(clock), self.start, *actual, *output))
        self.history = self.history[-1:] + [float(loads[2]+loads[3])]
        return output


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    mode, scenes = config
    if (mode != "load-ramp" or len(scenes) != 16 or not entries
            or any(r["scene"] not in scenes or "gen2_terrain" in r for r in entries)):
        raise ValueError("unregistered load ramp panel")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    trial = "go2_compound_trial.py"
    text = files[trial].decode()
    release.check_namespace(text, {"cts_load_ramp", "cts_ramp_probe"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_load_ramp as cts_ramp_probe
    cts_load_ramp = cts_ramp_probe.LoadRamp()"""),
        ("            if restart_mode:\n                dispatch.append",
         """            actual = cts_load_ramp.apply(k,age,not k%2 and entry is None,finish,sensed,last,actual)
            if restart_mode:
                dispatch.append"""),
        ("    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_load_ramp"] = np.asarray(cts_load_ramp.rows).reshape(-1,10)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(old) != 1:
            raise ValueError("changed CTS load ramp integration")
        text = text.replace(old, new)
    compile(text, trial, "exec")
    files[trial] = text.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    mode, scenes = config
    if mode != "load-ramp" or case["scene"] not in scenes or "gen2_terrain" in case:
        raise ValueError("unknown load ramp trial")
    log = z["cts_load_ramp"]
    n = len(z["robust_phase"])
    if (not n or log.shape != (n, 10) or not np.isfinite(log).all()
            or not np.array_equal(log[:, 0], np.arange(n)) or log[1::2, 2].any()
            or not np.isin(log[:, 2], [0, 1]).all()
            or not np.allclose(log[:, 7:10], z["trace"][:, :3], rtol=0., atol=1.e-7)
            or "gen2_dispatch" in z and not np.array_equal(log[:, [0,1,2,7,8,9]], z["gen2_dispatch"])):
        raise ValueError("load ramp command provenance")
    before, after = log[:, 4:7], log[:, 7:10]
    changed = (before != after).any(axis=1)
    covered = np.zeros(n, dtype=bool)
    stamps = np.full(n, -1)
    for k in np.flatnonzero(log[:, 3] == log[:, 0]):
        age = int(log[k, 1])
        release = k-age
        if (k%2 or not 2 <= age <= 12 or release < 0 or not changed[k] or not log[k, 2]
                or not np.array_equal(log[release:k+1, 1], np.arange(age+1))
                or stamps[k] != -1):
            raise ValueError("wrong ramp trigger")
        o = z["robust_feedback"]
        if not at_risk(o[k, 4], o[k, 12:16], o[k-2, 14:16].sum()):
            raise ValueError("wrong load observation")
        resets = np.flatnonzero(log[k:, 1] <= 0.)
        restart = k+resets[0] if len(resets) else n
        end = min(release+24, restart)
        stamps[k:restart] = k
        covered[k:end] = True
        initial = before[release]
        if (initial[0] <= 0. or initial[1] != 0. or not initial[2]
                or not np.all(log[k:end:2, 2] == 1)
                or not np.array_equal(log[k:end, 1], np.arange(age, end-release))):
            raise ValueError("wrong load ramp window")
        if end == release+24:
            tail = np.r_[before[k:end, 0]/initial[0], 0.]
            new = reshape(before[k-2, 0]/initial[0], before[k-1, 0]/initial[0], tail)
            if (new is None or not np.allclose(after[k:end], np.outer(new[:-1], initial), rtol=0., atol=1.e-7)
                    or any(not np.allclose(before[k:end:i].sum(0), after[k:end:i].sum(0),
                                           rtol=0., atol=1.e-7) for i in (1, 2))):
                raise ValueError("changed load ramp shape or area")
    if np.any(changed & ~covered) or not np.array_equal(log[:, 3], stamps):
        raise ValueError("unregistered load ramp change")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
