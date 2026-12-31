"""Reconstruct all three D2 brake requests from a phase790 trial and its plan.

The trace holds a 100 Hz request even between CTS dispatches. Position mode
owns the actuators starting at entry. No motor or trajectory credit is granted.
"""
import numpy as np

from .go2_compound_score import commanded
from .go2_gen2_landing_replay import inputs
from .go2_gen2_stage_two_transport import tracking
from .go2_gen2_stand_trim import brake, prepare_forward_release, sample
from .go2_robust_acceptance_registry import digest, parse, require
from ..experiments.go2_repair_finish import RepairFinish


def _requests(case, ref, stand, rows, last, count):
    # The worker selects on the scaled final request, not the unscaled key.
    # Suppress the second scaling inside the landing replay's selector.
    n = case["n"]
    finish = brake(dict(case, scales=[1., 1., 1.]), ref, stand, last)
    # Plain LoadedFinish has no ramp_factor. Its worker fallback is the same
    # linear taper as RepairFinish in landing-only mode.
    linear = RepairFinish(ref, stand, "landing")
    if last[0] > 0:
        law = "event_stop"
        prepare_forward_release(finish, sample(rows[n]), n)
    elif hasattr(finish, "ramp_factor"):
        law = "reverse_stop" if last[0] < 0 else "lateral_stop"
    else:
        law, finish = "linear", linear
    expected = np.zeros((count, 3))
    for age in range(count):
        if finish.departing is not None:
            finish.observe_release(age, sample(rows[n+age]))
        expected[age] = last*finish.ramp_factor(age)
        if linear.ramp_factor(age) == 0.:
            break
    return law, expected, finish.release_offset


def check(z, case, ref, *, profile):
    """Check an opened NPZ against its expanded d2.json row and pinned Stand.

    Use alongside phase_review for authentication, actor and placement replay.
    Interrupted trials retain only the observed prefix. Mismatches raise with
    the first differing physical tick, command axis and selected law.
    """
    require("switch" not in case, "expected the registered single-release D2 command")
    return _check_ramp(z, case, ref, profile=profile)


def _check_ramp(z, case, ref, *, profile):
    """Apply the same taper audit after the caller validates the drive schedule."""
    logged = parse(str(z["case"]))
    require(digest(logged) == digest(dict(case, boot=True)) and logged["path"] == "D2"
            and logged.get("gen2_stage_two") is True and logged.get("gen2_bound308", True) is True
            and not {"gen2_restart", "probe", "gen2_route", "lateral_support"} & logged.keys(),
            "expected the registered single-release D2 command")
    options = parse(inputs({"case": z["case"]}, profile=profile)["case"])
    n, fault = case["n"], str(z["fault"])
    rows, writes, timing = z["rows"], z["write"], z["timing"]
    ticks = len(writes)
    require(0 < n and ticks <= n+case["tail"] and (ticks == n+case["tail"] or fault)
            and rows.shape == (ticks+1, 59) and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], np.arange(ticks+1))
            and np.array_equal(rows[:, 56:], commanded(case, ticks))
            and writes.shape == (ticks, 19) and (writes[:, 0] == 1).all()
            and timing.shape == (ticks, 4) and np.isfinite(timing).all() and (timing >= 0).all(),
            "invalid D2 brake history")
    tracking(z, case)
    entry = int(z["entry"])
    end = ticks if entry == -1 else entry
    require(((entry == -1 and fault) or n < entry < ticks)
            and np.array_equal(writes[:, 1], np.arange(ticks) >= end),
            "different position handoff")
    proof = dict(release=n, entry=None if entry == -1 else entry, physical_ticks=ticks,
                 fault=fault, complete=not fault, checked_ticks=max(0, ticks-n),
                 analysis_only=True, promote=False)
    if ticks <= n:
        return dict(proof, law=None, maximum_error=None, dispatch_ticks=0)

    requests = z["trace"][:, :3]
    last = requests[n-1]
    law, expected, offset = _requests(dict(options, gen2_bound308=True), ref,
                                      z["stand"].reshape(12), rows, last, ticks-n)
    delta = np.abs(requests[n:] - expected)
    bad = np.argwhere(delta > 2.e-7)
    if len(bad):
        age, axis = bad[0]
        raise ValueError(f"{case['name']} {law} tick {n+age} age {age} "
                         f"{('vx', 'vy', 'yaw_rate')[axis]} expected {expected[age, axis]} "
                         f"observed {requests[n+age, axis]}")
    require(z["release_offset"].item() == offset, f"{law} release offset differs from observed unloading")
    require(entry == -1 or not expected[entry-n].any(), f"{law} position control before taper ended")
    dispatched = timing[n:end, 0] > 0
    require(np.array_equal(dispatched, np.arange(n, end) % 2 == 0), f"{law} missing or extra CTS dispatch")
    return dict(proof, law=law, maximum_error=float(delta.max()), release_offset=int(offset),
                dispatch_ticks=int(dispatched.sum()))
