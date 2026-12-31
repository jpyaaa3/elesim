"""Pair public 1177 CTS tapers with their frozen GPU1 controls.

Run beside go2_gen2_deadline_{transfer_pairs,motor_pair}.py with python3 -IB
and a job such as v2-control117710. Only a completed review creates a file.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

if __package__:
    from . import go2_gen2_deadline_transfer_pairs as common
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import go2_gen2_deadline_transfer_pairs as common


JOBS = {
    "v2-control117710": ("v2-control103610", 226101, "m2"),
    "v2-control117720": ("v2-control113410", 226102, "m2"),
    "v2-control117711": ("v2-control103611", 226101, "impact"),
    "v2-control117721": ("v2-control113411", 226102, "impact"),
}
require = common.require
ATOL = 2.e-6


def close(a, b):
    return np.allclose(a, b, rtol=0., atol=ATOL)


def audit_clock(b, log):
    n = len(b["write"])
    require(log.shape == (n, 10) and np.isfinite(log).all()
            and np.array_equal(log[:, 0], np.arange(n)), "invalid taper log")
    require(np.array_equal(log[:, 1], np.floor(log[:, 1])) and np.all(log[:, 1] >= -1), "invalid stop age")
    # The CTS dispatch decision precedes a possible first position write.
    # Resuming a walk clears the prior position entry before that decision.
    prior_position = np.r_[False, b["write"][:-1, 1] == 1]
    eligible = (np.arange(n) % 2 == 0) & (~prior_position | (log[:, 1] == -1))
    require(np.array_equal(log[:, 2], eligible), "different CTS eligibility")
    if "gen2_dispatch" in b:
        dispatch = b["gen2_dispatch"]
        require(dispatch.shape == (n, 6) and np.array_equal(dispatch[:, :3], log[:, :3])
                and close(dispatch[:, 3:], log[:, 7:]), "restart dispatch mismatch")
    require(close(b["trace"][:, :3], log[:, 7:]), "unverified applied ramp")
    return eligible


def audit_ramp(a, b, release):
    log = b["cts_taper"]
    eligible = audit_clock(b, log)
    old, new = log[:, 4:7], log[:, 7:10]
    nominal = a["trace"][:, :3]
    n = len(log)
    require(type(release) is int and release > 0, "invalid release")
    common_end = min(n, len(nominal))
    require(close(old[:common_end], nominal[:common_end]), "nominal ramp differs from control")
    require(np.array_equal(old[:, 1], new[:, 1]), "changed lateral command")
    changed = np.flatnonzero((old != new).any(axis=1))
    start = int(changed[0]) if changed.size else None
    if start is None:
        require(np.all(log[:, 3] == -1), "activation marker without command change")
        return dict(trigger=None, trace=0, last_trigger=None, changed_ticks=[], ramp=None)

    end = release + 24
    require(1 <= start-release <= 12 and changed[-1] < end and eligible[start]
            and new[start, 0] > old[start, 0] and np.all(log[:start, 3] == -1)
            and abs(new[start, 2]) > abs(old[start, 2])
            and np.all(log[start:, 3] == start), "invalid taper onset or duration")
    require(np.array_equal(log[release:, 1], np.arange(n-release))
            and not b["robust_feedback"][release:, :3].any()
            and np.all(b["robust_phase"][release:end] == "decel")
            and not np.any(b["robust_phase"][release:] == "walk")
            and not b["write"][release:end, 1].any(), "not the final 24-tick stop")
    require(close(new[end:], 0.) and close(old[end:], 0.), "nonzero ramp after deadline")
    initial = old[release]
    require(initial[0] > 0. and initial[1] == 0. and initial[2] != 0., "not a forward turn")
    for commands in (old, new):
        samples = commands[release:end]
        require(close(samples, np.outer(samples[:, 0] / initial[0], initial))
                and np.all(samples[:, 0] >= 0.)
                and np.all(samples[:, 2] * np.sign(initial[2]) >= 0.), "turn direction or ratio changed")

    # Held odd-tick log rows are not CTS inputs. Include the last moving
    # sample and the terminal zero in the bound on a single 50 Hz drop.
    ticks = np.flatnonzero(eligible[:end])
    before = ticks[ticks < release]
    require(before.size and old[before[-1], 0] > 0, "missing forward input")
    window = ticks[ticks >= release]
    require(np.array_equal(window, np.arange(release + release % 2, min(end, n), 2)), "missing 50 Hz input")
    live = window[window >= start]
    previous = int(before[-1])
    complete = n >= end
    commands = []
    for values in (old, new):
        samples = values[np.r_[previous, window]]
        if complete:
            samples = np.vstack((samples, np.zeros(3)))
        commands.append(samples)
    drops = [-np.diff(abs(v), axis=0) for v in commands]
    # The last tracking update can differ from the release target. Retain
    # that step, bound it by the control and check the entire taper from
    # the first released sample, including the actual intervention.
    require(np.all(drops[1][0] >= np.minimum(drops[0][0], 0.) - ATOL)
            and all(np.all(drop[1:] >= -ATOL) for drop in drops), "nonmonotone braking")
    # Also check only the reshaped suffix. A steep earlier drop cannot
    # justify increasing the biggest remaining step of the new command.
    index = int(np.searchsorted(window, start))
    maxima = [d[index:].max(axis=0) for d in drops]
    sums = [v[live].sum(axis=0, dtype=np.float64) for v in (old, new)]
    if complete:
        require(np.all(maxima[1] <= maxima[0] + ATOL), "abrupt braking")
        require(close(*sums), "different residual 50 Hz command sum")
    edits = np.intersect1d(changed, live)
    return dict(trigger=start, trace=len(edits), last_trigger=int(edits[-1]), changed_ticks=edits.tolist(),
                ramp=dict(previous_tick=previous, ticks=window.tolist(), complete=complete,
                          entry_change=[(-d[0]).tolist() for d in drops],
                          area_verified=True if complete else None, residual_sum=[v.tolist() for v in sums],
                          max_drop=[v.tolist() for v in maxima], commands=[v.tolist() for v in commands]))


def compare_traces(a, b, release, role):
    common.audit_targets(a, role)
    common.audit_targets(b, role)
    detail = audit_ramp(a, b, release)
    trigger = detail["trigger"]
    writer = common.first_output(a, b, trigger)
    for key in ("rows", "write", "trace", "robust_feedback", "robust_phase", "robust_targets",
                "robust_policy_raw", "rl_sensors", "arm_target", "arm_measured", "gen2_dispatch"):
        if key not in a and key not in b:
            continue
        # At tick k the input and physical state are already observed, but
        # the CTS target, resulting write and arm readback may still change.
        observed = key in ("rows", "robust_feedback", "robust_phase", "robust_policy_raw", "rl_sensors", "arm_target")
        stop = None if trigger is None else trigger + int(observed)
        require(key in a and key in b and np.array_equal(a[key][:stop], b[key][:stop]), (key, trigger))
    first = writer["first"]
    return dict(**detail, release=release, writer=writer, first_phase="decel" if trigger is not None else None,
                output_delay_ticks=first-trigger if first is not None else None)


def longest(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return int((np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)).max(initial=0))


def stop_metrics(z, release, row):
    states = z["rows"]
    require(np.isfinite(states).all(), "invalid measured state")
    if release >= len(states):
        return None
    stop = states[release:]
    displacement = 1000. * np.linalg.norm(stop[:, 1:3] - stop[0, 1:3], axis=1)
    peak = float(displacement.max())
    braking = row["clearance"]["braking"][-1]
    require(braking["release"] == release and close(peak, braking["peak_mm"]), "braking distance mismatch")
    violation = np.flatnonzero(abs(stop[:, 4:6]).max(axis=1) > 15.)
    first = int(violation[0]) if violation.size else None
    # Use the 24 post-step physical samples after release. An interrupted
    # window is retained with its actual length and excluded from full windows.
    window = stop[1:25]
    low = (window[:, 12:14] <= 5.).all(axis=1)
    complete = len(window) == 24
    return dict(peak_mm=peak, peak_tick=release+int(displacement.argmax()), after_ticks=len(stop)-1,
                window_ticks=len(window), pitch_at_240ms_deg=float(window[-1, 5]) if complete else None,
                peak_pitch_240ms_deg=float(abs(window[:, 5]).max()) if complete else None,
                rear_low_longest_ms=10*longest(low) if complete else None,
                rear_low_total_ms=10*int(low.sum()) if complete else None,
                first_over_15_tick=release+first if first is not None else None,
                first_over_15_ms=10*first if first is not None else None)


def compare(field, role, old, new):
    left, right = old["evidence"], new["evidence"]
    require(left["name"] == right["name"] and left["engine"] == right["engine"]
            and all(old[f] == new[f] for f in ("scene", "key", "checkpoint", "role")), left["name"])
    with common.source(field, old) as a, common.source(field, new) as b:
        case = json.loads(str(a["case"]))
        require(case == json.loads(str(b["case"])) and case["split"] == "screen" and case["boot"]
                and "gen2_terrain" not in case and case["scene"] == old["scene"]
                and case["name"] == left["name"] and (case.get("ablate") == "off") == (role == "off"),
                left["name"])
        for z, row in ((a, old), (b, new)):
            require(len(z["write"]) == row["ticks"] and str(z["fault"]) == row["fault"]
                    and str(z["rl_checkpoint"]) == row["checkpoint"] == case["robust"]["sha256"]
                    and int(z["rl_updates"]) == 10 and str(z["plan_hash"]) == row["evidence"]["plan"],
                    (left["name"], "unmatched physical evidence"))
        detail = compare_traces(a, b, case["n"], role)
        stops = [stop_metrics(z, case["n"], row) for z, row in ((a, old), (b, new))]
    if detail["writer"]["first"] is None:
        require(all(old[f] == new[f] for f in common.FIELDS) and stops[0] == stops[1],
                (left["name"], "changed without output"))
    return dict(key=old["key"], name=left["name"], hashes=[left["hash"], right["hash"]], stops=stops,
                **detail, **{f: [old[f], new[f]] for f in common.FIELDS})


def stop_summary(rows):
    stops = [r["stops"] for r in rows if all(v is not None for v in r["stops"])]
    result = dict(reached_pairs=len(stops), missing_pairs=len(rows)-len(stops),
                  over_15=[sum(pair[i]["first_over_15_tick"] is not None for pair in stops) for i in (0, 1)],
                  new_over_15=sum(a["first_over_15_tick"] is None and b["first_over_15_tick"] is not None
                                  for a, b in stops))
    for key in ("peak_mm", "pitch_at_240ms_deg", "peak_pitch_240ms_deg", "rear_low_longest_ms",
                "rear_low_total_ms", "first_over_15_ms"):
        values = [(a[key], b[key]) for a, b in stops if a[key] is not None and b[key] is not None]
        result[key] = dict(pairs=len(values),
                           median=[median(side) for side in zip(*values)] if values else None,
                           median_delta=median(b-a for a, b in values) if values else None,
                           increased=sum(b > a for a, b in values), decreased=sum(b < a for a, b in values))
    return result


def summarize(pairs):
    rows = list(pairs)
    active = [r for r in rows if r["trace"]]
    return dict(**common.summarize(rows), stop=stop_summary(rows), active_stop=stop_summary(active),
                incomplete_ramps=sum(not r["ramp"]["complete"] for r in active),
                delayed_outputs=sum((r["output_delay_ticks"] or 0) > 0 for r in active))


def review(base, name):
    reference, seed, panel = JOBS[name]
    prior_hash, old = common.verified(base, reference, seed, panel)
    review_hash, new = common.verified(base, name, seed, "taper-" + panel)
    field = base.parent / "go2-gen2-v2-field413"
    records = {}
    for role in common.ROLES:
        require(old[role].keys() == new[role].keys(), (role, "unpaired scene"))
        records[role] = {s: compare(field, role, old[role][s], row) for s, row in new[role].items()}
    summary = {role: summarize(rows.values()) for role, rows in records.items()}
    summary["total"] = summarize(row for rows in records.values() for row in rows.values())
    return dict(state="compared", name=name, reference=reference, seed=seed, study="taper-" + panel,
                reference_review=prior_hash, review=review_hash, records=records, summary=summary, promote=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=JOBS)
    parser.add_argument("--base", type=Path, default=Path.cwd().parent)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("negative wait")
    base = args.base.resolve(strict=True)
    path = args.out or Path(args.name + ".json")
    receipt = base / "v2-deadline968" / args.name / "result.json"
    deadline = time.monotonic() + args.wait_seconds
    while not receipt.is_file():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(json.dumps(dict(state="pending", name=args.name, promote=False)))
            return 2
        time.sleep(min(15, remaining))
    result = review(base, args.name)
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(json.dumps(dict(state=result["state"], name=args.name, summary=result["summary"], promote=False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
