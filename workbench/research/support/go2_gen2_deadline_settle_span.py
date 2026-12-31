"""Public Sim diagnostic for a rebounding footprint after a reverse stop."""
from pathlib import Path

import numpy as np

# Bind the same phase worker bytes as the original unmodified 1206 controls.
PRESERVE_BINDING_ORDER = True


class Reach:
    """A new instance for every reverse stop. Input rows follow landing order."""

    def __init__(self):
        self.bearing = 0
        self.confirmed = self.rebound = False
        self.previous = None

    def limit(self, load, gap, raw):
        if load > 5.:
            self.bearing += 1
            self.confirmed |= self.bearing >= 2
        else:
            self.bearing = 0
            self.rebound |= self.confirmed and gap < .010
        limited = raw
        if self.rebound:
            # The original anchor can be centimetres away in XY. Do not
            # restore that reach on one low sample after all four feet landed.
            # Spring back towards the measured floor span at 2 mm per tick.
            limited = np.minimum(raw, np.maximum(gap + .002, self.previous - .002))
        self.previous = limited.copy()
        return limited


class SettleSpan:
    def __init__(self, trace, norms):
        self.trace, self.norms = trace, norms
        self.rule = Reach()

    def attach(self, brake, k):
        # A hind search or a paired launch has its own floor correction.
        # Never shadow that correction. No more such searches can begin
        # after the third confirmed placement on this route.
        if (len(brake.done) >= 3 and getattr(brake, "floor_return", None) is None
                and getattr(brake, "launch_pair", None) is None
                and getattr(brake, "search_hind", None) is None):
            brake.floor_return = self
        self.tick = k

    def apply(self, sample, adjust):
        k = self.tick
        if self.norms[k, 0] or adjust.shape != (4, 3) or not np.isfinite(adjust).all():
            raise ValueError("unexpected settle correction")
        gap = float(np.ptp(np.asarray(sample.feet[0, :, 2], dtype=float)))
        low = float(sample.loads[0].min())
        raw = np.linalg.norm(adjust, axis=1)
        limit = self.rule.limit(low, gap, raw)
        active = limit < raw
        self.trace[k, 1:] = active.any(), gap, raw.max(), limit.max(), self.rule.bearing
        self.norms[k] = np.r_[1., raw, limit]
        if not active.any():
            return adjust
        out = adjust.copy()
        out[active] *= (limit[active]/raw[active])[:, None]
        return out


def scope(case, config):
    study, scenes = config
    if (study != "settle-span" or len(scenes) != 16 or case["scene"] not in scenes
            or case["split"] != "screen" or "gen2_terrain" in case or "physical" in case
            or case.get("gain", 1.) != 1. or case.get("floor_return")
            or (case["name"].split("-", 1)[0], case.get("ablate"))
            not in (("actor", None), ("off", "off"))):
        raise ValueError("unregistered settle-span control")


def overlay(expected, entries, config):
    from .go2_gen2_deadline_release_window import check_namespace
    for item in entries:
        scope(item, config)
    roles = {(x["scene"], x.get("ablate")) for x in entries}
    trial, own = "go2_compound_trial.py", Path(__file__)
    if len(entries) != 32 or len(roles) != 32 or own.name in expected:
        raise ValueError("incomplete settle-span pairing")
    source = expected[trial].decode()
    names = {"SettleSpan", "cts_settle_span", "cts_settle_norms", "cts_reverse_span"}
    check_namespace(source, names)
    for old, new in (
        ("    roll_log=[]", """    roll_log=[]
    from go2_gen2_deadline_settle_span import SettleSpan
    cts_settle_span = np.zeros((n+tail+1, 6))
    cts_settle_span[:, 0] = np.arange(n+tail+1)
    cts_settle_norms = np.zeros((n+tail+1, 9))"""),
        ("                        finish=RepairFinish(gait.ref,stand,case['reverse_stop'])",
         """                        finish=RepairFinish(gait.ref,stand,case['reverse_stop'])
                        finish.cts_reverse_span = SettleSpan(cts_settle_span, cts_settle_norms)"""),
        ("            landing = finish.command(sensed,tau) if finish and age>=24 else None",
         """            if age>=24 and hasattr(finish, 'cts_reverse_span'):
                finish.cts_reverse_span.attach(finish, k)
            landing = finish.command(sensed,tau) if finish and age>=24 else None"""),
        ("    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_settle_span"] = cts_settle_span[:len(writes)]
    evidence["cts_settle_norms"] = cts_settle_norms[:len(writes)]
    if replay:
        evidence.update(replay.finish())"""),
    ):
        if source.count(old) != 1:
            raise ValueError("unrecognized reverse-stop worker")
        source = source.replace(old, new)
    compile(source, trial, "exec")
    return {**expected, trial: source.encode(), own.name: own.read_bytes()}


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    scope(case, config)
    phase, obs = z["robust_phase"], z["robust_feedback"]
    trace, norms = z["cts_settle_span"], z["cts_settle_norms"]
    n = len(phase)
    if (not n or phase.shape != (n,) or obs.shape != (n, 52)
            or trace.shape != (n, 6) or norms.shape != (n, 9)
            or not all(np.isfinite(a).all() for a in (obs, trace, norms))
            or np.any(norms < 0.) or not np.isin(norms[:, 0], [0, 1]).all()
            or not np.array_equal(trace[:, 0], np.arange(n))):
        raise ValueError("invalid settle telemetry")
    last = 0.
    rule = None
    for k, row in enumerate(obs):
        if phase[k] == "walk" and row[:3].any():
            last = row[0]
        if not norms[k, 0]:
            if trace[k, 1:].any() or norms[k].any():
                raise ValueError("unrecorded correction")
            rule = None
            continue
        if last >= 0 or phase[k] != "settle" or row[:3].any():
            raise ValueError("outside reverse settlement")
        if rule is None:
            rule = Reach()
        raw = norms[k, 1:5]
        gap = float(np.ptp(row[42:52:3]))
        limit = rule.limit(float(min(row[12:16])), gap, raw)
        expected = [(limit < raw).any(), gap, raw.max(), limit.max(), rule.bearing]
        np.testing.assert_allclose(trace[k, 1:], expected, rtol=0., atol=1.e-10)
        np.testing.assert_allclose(norms[k, 5:], limit, rtol=0., atol=1.e-10)


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
