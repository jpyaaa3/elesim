"""Compare functional stopping and precise v2 Stand on one physical timeline.

This diagnostic has no promotion authority. Use the registered case and a
separately authenticated trial. A row k records the command to be written at
k, so the first physical response to release n is row n+1.
"""
from hashlib import sha256
from io import BytesIO

import numpy as np

from .go2_compound_audit import measured_stop
from .go2_compound_score import commanded
from .go2_gen2_disturbance import impact, intervals
from .go2_gen2_dynamics import STAND, STAND_FILE
from .go2_robust_acceptance_registry import parse, require
from .go2_robust_acceptance_trials import reference, training_stop
from ..support.go2_gen2_criteria import criteria


def _violations(mask, offset):
    hits = np.flatnonzero(mask)
    return dict(first_tick=offset+int(hits[0]) if hits.size else None, ticks=len(hits))


def _dynamics(rows, release, rules):
    """Keep the five simultaneous conditions and their separate limiting values."""
    values = dict(min_load_N=rows[:, 10:14].min(axis=1),
                  height_range_m=np.ptp(rows[:, 46:56:3], axis=1),
                  tilt_rad=abs(np.deg2rad(rows[:, 4:6])).max(axis=1),
                  speed_mps=np.linalg.norm(rows[:, 14:17], axis=1),
                  angular_radps=np.linalg.norm(rows[:, 17:20], axis=1))
    ok = dict(min_load_N=values["min_load_N"] > 5.,
              height_range_m=values["height_range_m"] < .01,
              tilt_rad=values["tilt_rad"] <= .06,
              speed_mps=values["speed_mps"] < .02,
              angular_radps=values["angular_radps"] < .08)
    first = release+1
    hold = rules.tail-rules.hold
    metrics = {}
    for name, signal in values.items():
        post = signal[first:]
        bad = ~ok[name][first:]
        worst = (np.argmin if name == "min_load_N" else np.argmax)(post) if post.size else None
        metrics[name] = dict(**_violations(bad, first),
                             worst=float(post[worst]) if post.size else None,
                             worst_tick=first+int(worst) if post.size else None,
                             required_hold=_violations(bad[hold:rules.tail], first+hold))
    return np.logical_and.reduce(list(ok.values())), metrics


def _stop(mask, release, rules, complete):
    observed = mask[release+1:release+1+rules.tail]
    tail = int(np.logical_and.accumulate(observed[::-1]).sum())
    confirmed = revoked = None
    if len(observed) >= 5:
        streaks = np.lib.stride_tricks.sliding_window_view(observed, 5).all(axis=1)
        if streaks.any():
            confirmed = int(streaks.argmax())+5
            revoked = _violations(~mask[release+confirmed+1:], release+confirmed+1)["first_tick"]
    errors = []
    if complete:
        # The registered nominal training guard cannot rescue a late flat stop.
        info, errors = training_stop(rules, mask, release)
        require(info["confirmed_tick"] == confirmed and info["final_hold"] == tail,
                "different v2 Stand clock")
    return dict(tail=tail, observed=len(observed), required=rules.hold, margin=tail-rules.hold,
                confirmed_tick=confirmed, revoked_tick=revoked, relapse=revoked is not None,
                first_violation=min((k for k, _ in errors), default=revoked),
                ok=complete and not errors)


def _writer(z, ticks):
    """Preserve unknown writer identity in reduced traces without a source log."""
    if not ticks or "write" not in z:
        return None
    writes = z["write"]
    require(writes.shape == (ticks, 19) and np.isfinite(writes).all()
            and np.isin(writes[:, 1], (0, 1)).all(), "invalid final leg writes")
    owner = None
    if "source" in z:
        source = z["source"]
        require(source.shape == (ticks, 7) and np.isfinite(source).all()
                and np.isin(source[:, 0], (0, 1, 2, 3)).all(), "invalid writer history")
        owner = int(source[-1, 0])
    return dict(tick=ticks-1, owner=owner, mode="position" if writes[-1, 1] else "force",
                non_single=_violations(writes[:, 0] != 1, 0))


def analyze(case, z, stand=None):
    """Read all rows, including partial runs. Times are physical ticks.

    confirmed_tick is relative to release as in Criteria.stand. Other event
    ticks are absolute. The two stop verdicts are independent of the tilt
    diagnostic and do not establish command tracking or control ownership.
    """
    rules = criteria(case)
    release, tail = case["n"], case.get("tail", rules.tail)
    paired = case.get("split") == "train" and rules.name == "flat" and tail == 300
    require(type(release) is int and release > 0 and type(tail) is int
            and (tail == rules.tail or paired), "invalid v2 release or tail")
    if "case" in z:
        logged = parse(str(z["case"]))
        require(logged == case or logged == dict(case, boot=True), "different registered case")
    rows, fault = z["rows"], str(z["fault"])
    ticks = len(rows)-1
    limit = case.get("training_limit", release+tail)
    require(type(limit) is int and 0 <= ticks <= limit <= release+tail
            and rows.shape == (ticks+1, 59)
            and rows.dtype.kind == "f" and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], np.arange(ticks+1))
            and np.array_equal(rows[:, 56:], commanded(case, ticks))
            and (ticks < release or rows[release-1, 56:].any()), "invalid physical timeline")
    if stand is None:
        raw = STAND_FILE.read_bytes()
        require(sha256(raw).hexdigest() == STAND, "changed Stand reference")
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            stand = dict(data)
    strict = measured_stop(rows, reference(z, case, stand))
    require(np.array_equal(strict, rows[:, 9]), "reported Stand disagrees with measured state")
    functional, metrics = _dynamics(rows, release, rules)
    require(not np.any(strict & ~functional), "inconsistent functional stop")

    tilt = abs(rows[:, 4:6]).max(axis=1)
    limits = np.full(len(rows), rules.tilt)
    for onset, deadline in intervals(impact(case, z, ticks)):
        limits[onset+1:deadline] = 20
    excess = _violations(tilt > limits, 0)
    # The existing v2 monitor flags the tenth consecutive sample below 1 N.
    flight = rows[:, 10:14].sum(axis=1) < 1.
    lost = np.lib.stride_tricks.sliding_window_view(flight, 10).all(axis=1) if ticks >= 9 else []
    complete = ticks == release+tail and not fault
    return dict(profile=rules.name, release=release, ticks=ticks, complete=complete, fault=fault,
                strict=_stop(strict, release, rules, complete),
                functional=_stop(functional, release, rules, complete), metrics=metrics,
                tilt=float(tilt.max()), worst_tilt_tick=int(tilt.argmax()),
                first_excess_tick=excess["first_tick"], excess_ticks=excess["ticks"],
                recovery=_violations(rows[:, 7] != 0, 0), reposition=_violations(rows[:, 8] != 0, 0),
                low_body=_violations(rows[:, 3] < .20, 0), support_loss=_violations(lost, 9),
                final_writer=_writer(z, ticks),
                analysis_only=True, promote=False)
