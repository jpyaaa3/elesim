"""Physical timing diagnostics for stage-three D2 friction and reversal trials.

Tick k is the input row. Its command, motor write and world material apply
to [k, k+1). The load in reaction[k] and the velocity from that interval
are observations available at row k+1. All signed delays are event minus
reference, in physical milliseconds. No new acceptance rule is applied.
"""

import numpy as np

from .go2_compound_score import commanded, velocity
from .go2_gen2_surface import DT, FEET, LOAD_N, _trace, exposure
from .go2_robust_acceptance_registry import require


def _ms(event, reference):
    return None if event is None or reference is None else round((event-reference)*DT*1000)


def _loads(trace, i, at, start, end):
    """Bracket an input tick with the closest loaded outputs on each side."""
    ticks = np.flatnonzero(trace.loaded[start:end, i]) + start
    cut = np.searchsorted(ticks, at)

    def sample(k):
        k = int(k)
        return dict(step=k, tick=k+1, delay_ms=_ms(k+1, at),
                    mu=float(trace.material[k, i]), normal_n=float(trace.reaction[k, i, 2]))

    before = sample(ticks[cut-1]) if cut else None
    after = sample(ticks[cut]) if cut < len(ticks) else None
    gap = after["tick"] - before["tick"] - 1 if before and after else None
    return dict(before=before, after=after, unloaded_ticks=gap)


def _crossings(trace, ground, switch):
    """Keep all material changes, even those in flight or after release."""
    spec = ground["surface"]
    changes, transfers = [], []
    for i, foot in enumerate(FEET):
        info = ground["feet"][foot]
        ticks = info["crossing_ticks"]
        bounds = [0, *ticks, len(trace.write)]
        for j, k in enumerate(ticks):
            # Do not borrow a contact from beyond a recrossing. A swing can
            # change material several times before touching down.
            loads = _loads(trace, i, k, bounds[j], bounds[j+2])
            signed = trace.xy[k-1:k+1, i] @ spec["normal"] - spec["offset_m"]
            changes.append(dict(foot=foot, tick=k, active=k < trace.case["n"],
                                from_switch_ms=_ms(k, switch), signed_distance_m=signed.tolist(),
                                mu=trace.material[k-1:k+1, i].tolist(), **loads))
        # Use only transitions already qualified by the walking exposure
        # audit. These can span multiple material changes during one swing.
        for pair in info["transitions"]:
            a, b = pair["from_tick"], pair["loaded_tick"]
            crossed = [k for k in ticks if a < k <= b]
            require(crossed, "loaded sides changed without a material change")
            transfers.append(dict(foot=foot, material_ticks=crossed,
                                  from_switch_ms=_ms(b+1, switch),
                                  **_loads(trace, i, crossed[-1], a, b+1)))
    changes.sort(key=lambda x: x["tick"])
    transfers.sort(key=lambda x: x["after"]["tick"])
    return changes, transfers


def _dispatch(z, trace, at, end, target):
    """Find a fresh CTS call using the new signed target and a leg write."""
    n = len(trace.write)
    require("trace" in z and "timing" in z, "missing D2 dispatch timeline")
    commands, costs = np.asarray(z["trace"]), np.asarray(z["timing"])
    require(commands.shape == (n, 39) and costs.shape == (n, 4)
            and all(a.dtype.kind == "f" and np.isfinite(a).all() for a in (commands, costs))
            and (costs >= 0).all() and not costs[1:end:2, 0].any()
            and np.all(trace.write[:end, :2] == [1., 0.]), "invalid D2 dispatch timeline")
    # trace[:,:3] contains the scaled, possibly feedback-adjusted input even
    # on odd ticks where the previous CTS output is still held.
    same = np.all(np.sign(commands[at:end, :3]) == np.sign(target), axis=1)
    calls = np.flatnonzero(same & (costs[at:end, 0] > 0))
    if not len(calls):
        return None, None
    k = at + int(calls[0])
    return k, commands[k, :3].tolist()


def _reverse(z, trace, at):
    case = trace.case
    n = case["n"]
    end = min(n, len(trace.write))
    u = commanded(case, n)
    old, new = u[at-1], u[at]
    changed = np.flatnonzero(old != new)
    require(len(changed) == 1 and old[changed[0]] == -new[changed[0]]
            and np.isfinite([old, new]).all(), "expected a single-axis reversal")
    axis = int(changed[0])
    observed = at < end
    dispatch, actual = _dispatch(z, trace, at, end, new) if observed else (None, None)
    speed = velocity(trace.rows[:end+1])
    require(np.isfinite(speed).all(), "invalid measured body velocity")
    signed = speed[:, axis]*np.sign(new[axis])

    def last_nonzero(stop):
        hits = np.flatnonzero(signed[:stop])
        return int(hits[-1]) if len(hits) else None

    def sample(k):
        return None if k is None else dict(step=k, tick=k+1, velocity=speed[k].tolist())

    def window(b):
        if b > end or b-50 < (0 if b == at else at):
            return None
        return dict(start=b-50, end=b, mean=speed[b-50:b].mean(0).tolist())

    # Preserve transient sign changes. An axis already moving in the new
    # direction before dispatch cannot credit that movement to the request.
    # The terminal row and braking interval never count as a new command.
    before = last_nonzero(at) if observed else None
    prior = last_nonzero(dispatch) if dispatch is not None else None
    hits = np.flatnonzero(signed[at:] > 0)
    first = at + int(hits[0]) if len(hits) else None
    response = None
    if before is not None and signed[before] < 0 and prior is not None and signed[prior] < 0:
        fresh = np.flatnonzero(signed[dispatch:] > 0)
        if len(fresh):
            response = dispatch + int(fresh[0])
    tick = response + 1 if response is not None else None
    runs = np.flatnonzero(np.diff(np.r_[False, signed[at:] > 0, False])).reshape(-1, 2)
    return dict(axis=("vx", "vy", "yaw")[axis], switch_tick=at,
                command_observed=observed, command_before=old.tolist(), command_after=new.tolist(),
                dispatch_tick=dispatch, dispatch_target=actual, dispatch_ms=_ms(dispatch, at),
                last_before_switch=sample(before), last_before_dispatch=sample(prior),
                first_new_sign=sample(first), response=sample(response), response_tick=tick,
                latency_ms=_ms(tick, at), from_dispatch_ms=_ms(tick, dispatch),
                new_sign_steps=(runs+at).tolist(), before_window=window(at), after_window=window(n),
                feet={f: _loads(trace, i, at, 0, end) for i, f in enumerate(FEET)} if observed else {})


def timing(z, case):
    """Measure a predeclared surface case without changing its verdict.

    All intervals, including new_sign_steps, use half-open physics steps.
    Ground retains the existing exposure audit. A physical abort, absent
    dispatch or absent body response leaves its measurements unavailable.
    Inconsistent command, sensor or reaction evidence raises ValueError.
    """
    switches = case.get("switch", [])
    require(isinstance(switches, list) and len(switches) <= 1, "expected at most one reversal")
    at = None
    if switches:
        item = switches[0]
        require(isinstance(item, list) and len(item) == 2 and type(item[0]) is int
                and 0 < item[0] < case["n"] and isinstance(item[1], list) and len(item[1]) == 3
                and all(type(x) in (int, float) and np.isfinite(x) for x in item[1]),
                "invalid reversal schedule")
        at = item[0]
    ground = exposure(z, case)
    trace = _trace(z, case)
    reverse = _reverse(z, trace, at) if at is not None else None
    switch = at if reverse and reverse["command_observed"] else None
    changes, transfers = _crossings(trace, ground, switch)
    return dict(dt_s=DT, load_threshold_n=LOAD_N, release_tick=case["n"],
                ground=ground, crossings=changes, transitions=transfers, reverse=reverse,
                analysis_only=True, promote=False)
