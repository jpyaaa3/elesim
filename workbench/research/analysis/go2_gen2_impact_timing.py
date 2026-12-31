"""Physical overlap diagnostics for verified Go2 impacts, without promotion authority.

Row k observes the state before the kth motor write. The arm measurement
at index k is sampled after step k. Treat a contact first seen at the end
of the pulse as a response, not a transfer observed before the last write.
"""
import numpy as np

PAIRS = ("FL+RR", "FR+RL")


def transfers(loads):
    """Describe changes between sustained load-bearing diagonal pairs.

    Two consecutive observations identify sustained support. Keep the first
    and confirming ticks separately. Record the gap, including a possible
    unsupported interval, rather than counting gaps as stable transfers.
    """
    forces = np.asarray(loads, dtype=float)
    if forces.ndim != 2 or forces.shape[1] != 4 or not np.isfinite(forces).all():
        raise ValueError("invalid foot force history")
    pairs = forces[:, [[0, 3], [1, 2]]]
    pressure = pairs.sum(axis=2)
    active = (pairs > 5.).all(axis=2) & (pressure > pressure[:, ::-1])
    previous = last = None
    result = []
    for k, i in zip(*np.nonzero(active[:-1] & active[1:])):
        k, i = int(k), int(i)
        if previous is not None and previous != i:
            interval = forces[last:k+1].sum(axis=1)
            zero = np.flatnonzero(interval < 1.)
            result.append(dict(first=k, confirmed=k+1, departing=PAIRS[previous],
                               arriving=PAIRS[i], previous_last=last,
                               pair_n=pressure[k].tolist(), feet_n=forces[k].tolist(),
                               minimum_total_n=float(interval.min()),
                               loss_ticks=(last+zero).tolist(),
                               unloaded_ticks=int(np.count_nonzero(
                                   ~(forces[last+1:k] > 5.).any(axis=1)))))
        previous, last = i, k+1
    return result


def brake(z, n):
    """Separate command release, first reduced internal target and landing."""
    rows = z["rows"]
    ticks = len(rows)-1
    u = z["trace"][:, :3]
    if (u.shape != (ticks, 3) or not np.isfinite(u).all() or not 0 < n < ticks
            or not rows[n-1, 56:59].any() or rows[n:, 56:59].any()):
        raise ValueError("inconsistent D2 release")
    entry = int(z["entry"])
    if not n <= entry < ticks or z["stages"][entry] in ("zero", "cts"):
        raise ValueError("missing landing control")
    costs, writes = z["timing"], z["write"]
    if (costs.shape != (ticks, 4) or writes.shape != (ticks, 19)
            or not np.isfinite(costs).all() or (costs < 0).any()
            or costs[1:entry:2, 0].any() or not (writes[n:entry, :2] == [1., 0.]).all()):
        raise ValueError("unverified actuator dispatch")
    speed = np.linalg.norm(u[n-1:entry], axis=1)
    reduced = np.flatnonzero(speed[1:] < speed[0]-1.e-8)
    fresh = reduced[costs[n+reduced, 0] > 0]
    return dict(request=n, reduced=n+int(reduced[0]) if reduced.size else None,
                dispatch=n+int(fresh[0]) if fresh.size else None, landing=entry)


def arm_motion(z, start, end, ticks):
    if "arm_measured" not in z:
        return None
    actual, target = z["arm_measured"], z["arm_target"]
    if (actual.shape != (ticks, 12) or target.shape != (ticks, 4)
            or not np.isfinite(actual).all() or not np.isfinite(target).all()
            or z["g2_motion"].shape != (ticks, 3) or not start):
        raise ValueError("incomplete arm history")
    # Use the difference across the same physical step for target and feedback.
    measured = np.diff(actual[start-1:end], axis=0)
    demand = np.diff(target[start-1:end], axis=0)
    feedback = np.column_stack((measured[:, :2], measured[:, 2:7].mean(axis=1),
                                measured[:, 7:12].mean(axis=1)))
    active = z["g2_motion"][start:end, 1] == 1
    follow = active[:, None] & (demand*feedback > 0)
    return dict(prescribed=int(active.sum()), following_ticks=follow.sum(axis=0).tolist(),
                target_travel=np.abs(demand).sum(axis=0).tolist(),
                measured_travel=np.abs(feedback).sum(axis=0).tolist(),
                tracking_ok=bool(z["arm_tracking_ok"]))


def timing(z, n, reports):
    """Use delivery reports returned by verify_pair or verify_trace."""
    rows = z["rows"]
    ticks = len(rows)-1
    if (rows.shape != (ticks+1, 59) or not np.isfinite(rows).all()
            or not np.array_equal(rows[:, 0], np.arange(ticks+1))):
        raise ValueError("missing physical time")
    exchanges = transfers(rows[:, 10:14])
    stop = brake(z, n)
    windows = []
    previous = 0
    for report in reports:
        a, b = report["start"], report["release"]
        if (report["passed"] is not True or not previous <= a < b <= ticks-50
                or report["recovery_end"] != b+50):
            raise ValueError("unverified impact")
        previous = b+50
        inside = [x for x in exchanges if a <= x["first"] < b and x["first"] < n]
        nearest = min((x for x in exchanges if x["first"] < n),
                      key=lambda x: abs(x["first"]-a), default=None)
        windows.append(dict(start=a, release=b, transfers=inside,
                            nearest_transfer_ms=None if nearest is None else 10*(nearest["first"]-a),
                            request_ms=10*(stop["request"]-a),
                            active_ramp_ticks=0 if stop["dispatch"] is None else
                            max(0, min(b, stop["landing"])-max(a, stop["dispatch"])),
                            landing_starts_inside=a <= stop["landing"] < b,
                            arm=arm_motion(z, a, b, ticks)))
    if not windows:
        raise ValueError("missing impact evidence")
    return dict(stop=stop, windows=windows, promote=False)


def training_overlap(z, case, clock, reports, ground):
    """Summarize verified force delivery independently of motor credit and success."""
    group = case["stratum"]
    a, b = clock.onset, clock.deadline-50
    n = case["n"]
    ticks = len(z["write"])
    phase = ("brake" if b > n else "transfer") if group == "edge" else group
    if phase not in ("isolated", "transfer", "brake", "arm"):
        raise ValueError("unknown impact training phase")
    if len(reports) != int(ticks > a):
        raise ValueError("missing measured pulse")
    if reports:
        r, = reports
        if (r["passed"] is not True or r["start"] != a or r["release"] != min(b, ticks)
                or r["recovery_end"] != b+50 or r["complete_impulse"] != (ticks >= b)
                or r["observed_recovery"] != (ticks >= b+50)):
            raise ValueError("inconsistent measured pulse")
    result = dict(phase=phase, start=a, release=b, observed_ticks=max(0, min(b,ticks)-a),
                  complete_impulse=ticks >= b, recovery_observed=ticks >= b+50,
                  interrupted=bool(str(z["fault"])) or ticks < n+case["tail"],
                  overlap=None, delivered=False, promote=False)
    if ticks < b:
        return result
    exchanges = transfers(z["rows"][:,10:14])
    inside = [x for x in exchanges if a <= x["first"] < min(b,n)]
    result["transfer_ticks"] = [x["first"] for x in inside]
    result["supported_ticks"] = [x["first"] for x in inside if not x["unloaded_ticks"]]
    if phase == "brake":
        if int(z["entry"]) < n or int(z["entry"]) >= ticks:
            if result["interrupted"]:
                return result
            raise ValueError("missing brake entry")
        stop = brake(z, n)
        dispatch = stop["dispatch"]
        result["dispatch"] = dispatch
        result["ramp_ticks"] = (0 if dispatch is None else
                                max(0, min(b, stop["landing"])-max(a, dispatch)))
        hit = result["ramp_ticks"] > 0
    elif phase == "arm":
        arm = arm_motion(z, a, b, ticks)
        active = np.ptp(z["arm_target"][a-1:b], axis=0) > 0
        hit = (b <= n and arm is not None and arm["tracking_ok"] and arm["prescribed"] == b-a
               and active.any() and all(np.asarray(arm["following_ticks"])[active]))
        result["arm"] = arm
    elif phase == "transfer":
        hit = b <= n and bool(result["supported_ticks"])
    else:
        hit = b <= n and not inside
    result["overlap"] = bool(hit)
    split = group != "edge" or (ground is not None and ground["reached"])
    result["delivered"] = bool(hit and split and not result["interrupted"] and ticks >= b+50)
    return result


def paired_exposure(plan, deliveries):
    """Count each original scene once. A reserve cannot repair missed exposure."""
    primary = len(plan)//2-4
    names = [c["name"] for c in plan]
    if (primary not in (8, 10) or len(plan) != 2*(primary+4) or len(set(names)) != len(names)
            or len(deliveries) < 2*primary or len(deliveries) > len(plan)
            or set(deliveries) != set(names[:len(deliveries)])):
        raise ValueError("incomplete signed exposure records")
    count = []
    for i, name in enumerate(names[:len(deliveries)]):
        c = plan[i]
        r = deliveries[name]
        if (c["scene"] != r["scene"] or r["pair_index"] != i//2
                or r["sign"] != (1 if i%2 == 0 else -1)
                or c["robust"]["sign"] != r["sign"]):
            raise ValueError("unmatched signed exposure record")
        if i < 2*primary and i%2:
            mate = deliveries[names[i-1]]
            if r["scene"] != mate["scene"]:
                raise ValueError("crossed exposure pair")
            count.append(sum(int(p["delivery"]["delivered"]) for p in (mate, r)))
    return dict(primary_scenes=primary, both=count.count(2), one=count.count(1),
                neither=count.count(0), reserve_rollouts=len(deliveries)-2*primary,
                interrupted=sum(int(p["delivery"]["interrupted"]) for p in deliveries.values()),
                training_only=True, promote=False)


def _check_width(width, stage):
    # Width is the delivered duration after extending a pulse for the 40 N cap.
    # Keep the shorter windows opt-in for the single-impact stage-five evaluation.
    if (type(stage) is not int or stage not in (4, 5)
            or not isinstance(width, (int, np.integer))
            or not (10 if stage == 4 else 5) <= width <= 20):
        raise ValueError("invalid public calibration interval")


def anchors(z, n, *, center=200, width=12, stage=4):
    """Locate public pre-impact reference events, never pick a winner by score.

    Each onset is a saved 40 ms pose. The onsets are shared by every controller
    for this physical scene. Check the observed contacts again after injection.
    """
    _check_width(width, stage)
    if not 0 < center < n-width:
        raise ValueError("invalid public calibration interval")
    stop = brake(z, n)
    if stop["dispatch"] is None:
        raise ValueError("no observed braking input")
    observed = transfers(z["rows"][:n, 10:14])
    hits = [x["first"] for x in observed
            if width <= x["first"] < n-width and not x["unloaded_ticks"]]
    if not hits:
        raise ValueError("no observed diagonal transfer")

    def align(tick):
        return 4*((tick-width//2+2)//4)

    isolated = [k for k in range(4, n-width+1, 4)
                if not any(k <= t["first"] < k+width for t in observed)]
    if not isolated:
        raise ValueError("no separate cruise window")
    at = min(hits, key=lambda k: abs(k-center))
    onsets = dict(transfer=align(at), brake=align(stop["dispatch"]),
                  cruise=min(isolated, key=lambda k: abs(k+width//2-center)))
    if "arm_target" in z:
        q = z["arm_target"]
        active = np.any(np.diff(q, axis=0) != 0., axis=1)
        options = [k for k in range(4, n-width+1, 4) if active[k-1:k+width-1].all()]
        if not options:
            raise ValueError("no commanded arm movement")
        onsets["arm"] = min(options, key=lambda k: abs(k+width//2-center))
    return onsets


def dry_overlap(z, n, onsets, *, width=12, stage=4):
    """Quantify timing alone on an undisturbed rollout. No force credit."""
    _check_width(width, stage)
    events = transfers(z["rows"][:n, 10:14])
    stop = brake(z, n)

    def overlaps(a):
        return [e for e in events if a <= e["first"] < a+width]

    def moving(a):
        arm = arm_motion(z, a, a+width, len(z["rows"])-1)
        return (arm is not None and arm["tracking_ok"] and arm["prescribed"] > 0
                and max(arm["following_ticks"]) > 0)

    at = onsets["brake"]
    matched = overlaps(onsets["transfer"])
    return dict(arrival=bool(matched), fixed_arrival=bool(overlaps(200)),
                observed_transfers=matched, fixed_events=overlaps(200),
                transfer=any(not e["unloaded_ticks"] for e in matched),
                fixed_transfer=any(not e["unloaded_ticks"] for e in overlaps(200)),
                cruise=not overlaps(onsets["cruise"]),
                brake=stop["dispatch"] is not None and at <= stop["dispatch"] < at+width,
                arm=moving(onsets["arm"]) if "arm" in onsets else None,
                fixed_arm=moving(200) if "arm" in onsets else None, stop=stop)

def support_summary(z, n):
    """Preserve full-stance losses separately from the >5 N foot threshold."""
    loads = z["rows"][:n, 10:14]
    events = transfers(loads)
    total = loads.sum(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, total < 1., False])).reshape(-1, 2)
    return dict(events=len(events), weak_exchanges=sum(bool(e["unloaded_ticks"]) for e in events),
                lost_exchanges=sum(bool(e["loss_ticks"]) for e in events),
                loss_spans=edges.tolist(), total_loss_ms=10*int((total < 1.).sum()),
                longest_loss_ms=10*int((edges[:, 1]-edges[:, 0]).max(initial=0)))
