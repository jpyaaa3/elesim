"""Public flat-ground probe of persistent correction after the fourth landing."""
from collections import deque
from pathlib import Path

import numpy as np


class SettleGap:
    """Bound stale anchor chasing. Never certify contact or advance to hold."""

    def __init__(self):
        self.samples = deque(maxlen=24)
        self.previous = None
        self.elapsed = 0
        self.active = 0
        self.simultaneous = False

    def apply(self, age, sample, adjust):
        if self.previous is not None and self.previous + 1 != age:
            self.__init__()
        self.previous = age
        self.elapsed += 1
        contact = sample.loads[0] > 5.
        if self.samples and contact.all() and self.samples[-1].all():
            self.simultaneous = True
        self.samples.append(contact)
        if self.simultaneous or len(self.samples) < self.samples.maxlen:
            return adjust, None
        gap = float(np.ptp(sample.feet[0, :, 2]))
        if not self.active:
            history = np.asarray(self.samples)
            repeated = (history[1:] & history[:-1]).any(axis=0)
            if not repeated.all() or not contact[:2].all() or gap >= .01:
                return adjust, None
        self.active += 1
        # The normal FloorReturn limit includes 2 mm for contact compliance.
        # Ramp towards it instead of applying a large one-tick change.
        radius = float(np.linalg.norm(adjust, axis=1).max())
        limit = max(gap + .002, radius - .002 * self.active)
        if radius <= limit:
            return adjust, None
        return adjust * (limit / radius), [self.elapsed, gap, radius, limit, self.active]


def settle(brake, sample, adjust):
    from go2_floor_return import FloorReturn
    if (brake.phase != "settle" or len(brake.done) != 4 or brake.leg is not None
            or brake.hold or not isinstance(brake.floor_return, FloorReturn)
            or brake.floor_return.rebound):
        return adjust
    if not hasattr(brake, "cts_settle_gap"):
        brake.cts_settle_gap = SettleGap()
    result, log = brake.cts_settle_gap.apply(brake.age, sample, adjust)
    if log is not None:
        brake.cts_gap_trace = log
    return result


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    from . import go2_gen2_deadline_touchdown as touchdown
    mode, donors, source = config
    if mode not in ("settle-gap-m2", "settle-gap-impact"):
        raise ValueError("unregistered gap study")
    parent = ("third-" + mode.rsplit("-", 1)[1], donors, source)
    files = touchdown.overlay(expected, entries, parent)
    files[Path(__file__).name] = Path(__file__).read_bytes()
    landing, trial = "go2_compound_finish.py", "go2_compound_trial.py"
    release.check_namespace(files[landing].decode(), {"cts_gap_probe", "cts_gap_trace"})
    release.check_namespace(files[trial].decode(), {"cts_gap_rows", "cts_gap_trace"})
    for key, old, new in (
        (landing, "                adjust = self.floor_return.apply(s,adjust)",
         """                adjust = self.floor_return.apply(s,adjust)
                import go2_gen2_deadline_settle_gap as cts_gap_probe
                adjust = cts_gap_probe.settle(self, s, adjust)"""),
        (trial, "    cts_contact_rows=[]", """    cts_contact_rows=[]
    if "settle" not in ContactFinish._place.__code__.co_names:
        raise ValueError("missing settle correction")
    cts_gap_rows=[]"""),
        (trial, '            if finish is not None and hasattr(finish, "contact_debit"):',
         """            if finish is not None and hasattr(finish, "cts_gap_trace"):
                cts_gap_rows.append(np.r_[k,finish.cts_gap_trace])
                del finish.cts_gap_trace
            if finish is not None and hasattr(finish, "contact_debit"):"""),
        (trial, '    evidence["cts_touchdown"] = np.asarray(cts_contact_rows).reshape(-1,7)',
         """    evidence["cts_settle_gap"] = np.asarray(cts_gap_rows).reshape(-1,6)
    evidence["cts_touchdown"] = np.asarray(cts_contact_rows).reshape(-1,7)"""),
    ):
        data = files[key].decode()
        if data.count(old) != 1:
            raise ValueError("unrecognized settle path")
        data = data.replace(old, new)
        compile(data, key, "exec")
        files[key] = data.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def score(case, z, config, stand):
    from . import go2_gen2_deadline_touchdown as touchdown
    a = z["cts_settle_gap"]
    if (a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all()
            or np.any(np.diff(a[:, 0]) <= 0) or np.any(a[:, 0] < 0)
            or np.any(a[:, 0] >= len(z["robust_phase"])) or np.any(a[:, 1] < 24)
            or np.any(a[:, 5] < 1) or np.any(a[:, 2] < 0.) or np.any(a[:, 4] >= a[:, 3])
            or np.any(a[:, [0, 1, 5]] % 1)
            or not np.allclose(a[:, 4], np.maximum(a[:, 2]+.002, a[:, 3]-.002*a[:, 5]),
                               rtol=0., atol=1.e-10)
            or np.any(z["robust_phase"][a[:, 0].astype(int)] != "settle")):
        raise ValueError("invalid late settle intervention")
    return touchdown.score(case, z, config, stand)
