"""Public brake probe. Reduce peak speed-request drop at fixed sampled area."""
from pathlib import Path

import numpy as np


STUDIES = {"taper-m2", "taper-impact"}


def at_risk(rpy, omega, loads):
    """Observe the forward transfer before both rear contacts disappear."""
    return (rpy[1] > np.deg2rad(6.) and omega[1] > 0. and min(loads[:2]) > 5.
            and sum(loads[2:]) < .20 * sum(loads))


def reshape(factors, previous):
    """Sample the decreasing quadratic with the original 50 Hz command sum.

    factors[0] is the preceding 100 Hz request. The first adjusted tick is
    factors[1], then [3], etc. No observation after the trigger is needed.
    """
    old = np.asarray(factors, dtype=float)
    if (old.ndim != 1 or not 3 <= len(old) <= 25 or not np.isfinite(old).all()
            or not np.isfinite(previous) or previous < old[0] or previous > 1.
            or old[-1] != 0. or np.max(np.diff(old)) > 0.):
        return None
    if old[1] < .04 or old[0] <= old[1]:
        return None
    target = old[1::2].sum()
    t = np.arange(1, len(old), dtype=float)
    lo, hi = 0., float(t[-1])
    # Solve once. A shorter taper with zero terminal slope is preferable
    # to postponing braking until the last one or two controller updates.
    for _ in range(45):
        duration = (lo + hi)*.5
        new = old[0]*np.maximum(0., 1. - t/duration)**2
        if new[::2].sum() < target:
            lo = duration
        else:
            hi = duration
    drops = -np.diff(np.r_[previous, old[1::2], 0.])
    fresh = -np.diff(np.r_[previous, new[::2], 0.])
    if (abs(new[::2].sum() - target) > 1.e-10 or new[-1] != 0.
            or new[0] - old[1] < .001 or fresh.max() >= drops.max()
            or np.max(-np.diff(np.r_[old[0], new])) > np.max(-np.diff(old))):
        return None
    return new


class Taper:
    def __init__(self, release):
        self.release = release
        self.start = -1
        self.rows = []

    def apply(self, k, age, clock, brake, sample, last, actual):
        if k != len(self.rows):
            raise ValueError("discontinuous taper clock")
        output = actual
        if (self.start < 0 and clock and 1 <= age <= 12 and k == self.release + age
                and last[0] > 0. and last[1] == 0. and last[2] != 0.
                and hasattr(brake, "ramp_factor") and getattr(brake, "departing", None) is None
                and at_risk(sample.rpy[0], sample.omega[0], sample.loads[0])):
            # Only sample the fixed, already committed time law. Do not call
            # observe_release again or infer any future foot contact.
            scales = np.array([brake.ramp_factor(j) for j in range(age-1, 25)])
            previous = brake.ramp_factor(max(0, age-2))
            adjusted = reshape(scales, previous)
            if adjusted is not None:
                self.start = k
                self.plan = np.outer(adjusted, np.asarray(last, dtype=float))
        if self.start >= 0 and k-self.start < len(self.plan):
            output = self.plan[k-self.start]
        self.rows.append((k, age, int(clock), self.start, *actual, *output))
        return output


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    mode, scenes = config
    if (mode not in STUDIES or len(scenes) != 16 or not entries
            or any(r["scene"] not in scenes or "gen2_terrain" in r for r in entries)):
        raise ValueError("unregistered taper panel")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    trial = "go2_compound_trial.py"
    text = files[trial].decode()
    release.check_namespace(text, {"cts_taper", "cts_taper_probe"})
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    import go2_gen2_deadline_taper as cts_taper_probe
    cts_taper = cts_taper_probe.Taper(n)"""),
        ("            if restart_mode:\n                dispatch.append",
         """            actual = cts_taper.apply(k,age,not k%2 and entry is None,finish,sensed,last,actual)
            if restart_mode:
                dispatch.append"""),
        ("    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_taper"] = np.asarray(cts_taper.rows).reshape(-1,10)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if text.count(old) != 1:
            raise ValueError("changed CTS taper integration")
        text = text.replace(old, new)
    compile(text, trial, "exec")
    files[trial] = text.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    mode, scenes = config
    if mode not in STUDIES or case["scene"] not in scenes or "gen2_terrain" in case:
        raise ValueError("unknown taper trial")
    log = z["cts_taper"]
    n, release = len(z["robust_phase"]), case["n"]
    if (not n or log.shape != (n, 10) or not np.isfinite(log).all()
            or not np.array_equal(log[:, 0], np.arange(n)) or log[1::2, 2].any()
            or not np.isin(log[:, 2], [0, 1]).all()
            or not np.allclose(log[:, 7:10], z["trace"][:, :3], rtol=0., atol=1.e-7)
            or "gen2_dispatch" in z and not np.array_equal(log[:, [0,1,2,7,8,9]], z["gen2_dispatch"])):
        raise ValueError("taper command provenance")
    before, after = log[:, 4:7], log[:, 7:10]
    changed = np.flatnonzero((before != after).any(axis=1))
    if not len(changed):
        if np.any(log[:, 3] != -1):
            raise ValueError("spurious taper trigger")
        return
    k = int(changed[0])
    end = release + 24
    if (k % 2 or not 1 <= k-release <= 12 or changed[-1] >= end
            or not log[k, 2] or log[k, 1] != k-release or after[k,0] <= before[k,0]
            or np.any(log[:k,3] != -1) or np.any(log[k:,3] != k)
            or np.any(log[k:min(end,n):2,2] != 1)):
        raise ValueError("wrong taper clock")
    o = z["robust_feedback"][k]
    if not at_risk(o[3:6], o[9:12], o[12:16]):
        raise ValueError("wrong taper observation")
    if n > end:
        initial = before[release]
        if initial[0] <= 0. or initial[1] != 0. or not initial[2]:
            raise ValueError("unexpected tapered command")
        previous = before[max(release,k-2),0]/initial[0]
        scaled = reshape(before[k-1:end+1,0]/initial[0], previous)
        if (scaled is None or not np.allclose(after[k:end+1], np.outer(scaled, initial),
                                              rtol=0., atol=2.e-6)
                or not np.allclose(before[k:end:2].sum(0), after[k:end:2].sum(0),
                                   rtol=0., atol=2.e-6)):
            raise ValueError("changed sampled command area")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
