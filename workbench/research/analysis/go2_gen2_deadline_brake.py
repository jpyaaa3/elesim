"""Post-hoc public diagnostics for command changes and braking on the motor clock.

An actual stop can precede a requested restart. Attribute each stop to the
command before release, never to the scene label or an unreached final stop.
The +240 ms observation is exploratory and is not a new acceptance gate.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_map as m
from .go2_robust_acceptance_trials import LEG


JOBS = {f"map{series}{plant}{kind}" for series, kinds in
        ((977, ("load", "abrupt")), (979, ("floor", "hit")))
        for plant in ("g", "h") for kind in kinds}


def _key(cmd):
    x, y, w = cmd
    m._require(bool(x) != bool(y) and w != 0., "expected compound motion before release")
    return ("W" if x > 0 else "S" if x < 0 else "A" if y > 0 else "D")+("Q" if w > 0 else "E")


def releases(case, rows, phases, fault):
    """A physical sample k follows write k-1 and precedes command k."""
    v = m.velocity(rows)
    moving = rows[:, 56:59].any(axis=1)
    result = []
    for start in np.flatnonzero(moving[:-1] & ~moving[1:])+1:
        a = int(start)
        end = case["n"]+case["tail"] if a == case["n"] else a+220
        m._require(a == case["n"] or case.get("gen2_restart") == "stand",
                   "unregistered stop")
        r = rows[a:min(end, a+150)+1]
        loss = (r[:, 12:14] <= 5.).all(1)
        tilt = abs(r[:, 4:6])
        reached = len(r) > 24
        result.append(dict(
            release=a, kind="terminal" if a == case["n"] else "pause",
            prior=_key(rows[a-1, 56:59]), velocity_before=v[max(0, a-10):a].mean(0).tolist(),
            fault=fault if len(v) <= end else "", stopped_by_guard=bool(fault and len(v) <= end),
            last_sample=min(len(v), end), available_ticks=len(r)-1,
            first_low_rear=m._first(loss), longest_low_rear_ticks=m._longest(loss),
            low_rear_24=bool(loss[24]) if reached else None,
            force_24_n=r[24, 10:14].tolist() if reached else None,
            servo_to_24=str(phases[a+23]) if reached else None,
            pitch_24_deg=float(r[24, 5]) if reached else None,
            roll_24_deg=float(r[24, 4]) if reached else None,
            first_tilt_over_15=m._first((tilt > 15.).any(1)),
            peak_roll_pitch_deg=tilt.max(0).tolist()))
    return result


def _motor(case, r, w, targets):
    """Per-tick delivered residual versus a zero correction at that same state."""
    q, dq = r[:-1, 20:32], r[:-1, 32:44]
    gain = (np.tile(case["physical"]["leg_gain"], 3) if "physical" in case
            else case.get("gain", 1.))
    lo = np.clip(-23.5*(1.+dq/30.), -23.5, 0.)
    hi = np.clip(23.5*(1.-dq/30.), 0., 23.5)
    demand = (20.*(targets[:, 38:]-q)-.5*dq)*gain
    torque = np.clip(demand, lo, hi)
    zero = np.clip((20.*(targets[:, 26:38]-q)-.5*dq)*gain, lo, hi)
    walking = w[:, 1] == 0
    np.testing.assert_allclose(torque[walking][:, LEG], w[walking, 7:], atol=4.e-6, rtol=1.e-7)
    return dict(active=walking & (torque != zero).any(1),
                clipped=walking & (demand != torque).any(1),
                peak_nm=np.where(walking, abs(torque-zero).max(1), 0.))


def _burst(index, options, motor, start, end):
    """New decisions only. An odd-tick hold can still change physical torque."""
    at = np.arange(start+(start % 2), end, 2)
    channels = {}
    for ch, key in enumerate(("launch", "steer", "translate")):
        ids = index[at//2, ch]
        mask = ids >= 0
        active = ids[mask]
        m._require(np.all(ids >= -1) and np.all(active < len(options)) and
                   np.all(options[active, 1] == ch) and np.all(options[active, 0] <= at[mask]),
                   "inconsistent actor event")
        applied = abs(np.tanh(options[active, 2]))
        channels[key] = dict(first=int(at[mask][0]) if len(active) else None,
                             events=len(np.unique(active)), decisions=len(active),
                             nonzero=int(np.count_nonzero(applied)),
                             peak_gain=float(applied.max(initial=0.)))
    return dict(start=start, end=end, channels=channels,
                torque_changed_ticks=int(motor["active"][start:end].sum()),
                clipped_ticks=int(motor["clipped"][start:end].sum()),
                peak_correction_nm=float(motor["peak_nm"][start:end].max(initial=0.)))


def switches(case, z, scored):
    r, w = z["rows"], z["write"]
    motor = _motor(case, r, w, z["robust_targets"])
    index, options = z["rl_index"], z["rl_options"]
    m._require(index.shape == ((len(w)+1)//2, 7) and index.dtype.kind == "i"
               and options.shape[1:] == (37,) and np.isfinite(options).all(),
               "missing Gen2 option evidence")
    result = []
    for edge in scored["tracking"]["edges"]:
        a, b = edge["start"], min(edge["end"], len(w))
        if a >= b:
            continue
        # Physical row b is the result of the last write in this burst.
        tilt = r[a+1:b+1, 4:6]
        first = m._first((abs(tilt) > 15.).any(1))
        windows = [interval for interval in scored["tracking"]["windows"]
                   if a <= interval["start"] < interval["end"] <= b]
        result.append(dict(
            edge=edge, previous=_key(r[a-1, 56:59]), requested=_key(r[a, 56:59]),
            peak_roll_pitch_deg=abs(tilt).max(0).tolist(),
            first_excess_tick=None if first is None else a+first+1,
            first_excess_axis=None if first is None else
            ("roll", "pitch")[int(abs(tilt[first]).argmax())],
            initial=_burst(index, options, motor, a, min(a+10, b)),
            following=_burst(index, options, motor, min(a+10, b), min(a+28, b)),
            full=_burst(index, options, motor, a, b), windows=windows))
    return result


def _counts(records):
    all_stops = [stop for r in records.values() for stop in r["stops"]]
    summary = {}
    for prefix in ("", "W", "S", "A", "D"):
        matches = [x for x in all_stops if x["prior"].startswith(prefix)]
        groups = summary[prefix or "all"] = {}
        for failed in (True, False):
            events = [x for x in matches if x["stopped_by_guard"] == failed]
            longest = [x["longest_low_rear_ticks"] for x in events]
            groups["fault" if failed else "no_fault"] = dict(
                count=len(events), low_rear_24=sum(x["low_rear_24"] is True for x in events),
                unobserved_24=sum(x["low_rear_24"] is None for x in events),
                longest_range=[min(longest), max(longest)] if longest else None)
    return summary


def report(root, jobs, *, archive_root=None):
    m._require(jobs and set(jobs) <= JOBS and len(set(jobs)) == len(jobs),
               "only distinct public cohorts are supported")
    records, basis = {}, {}
    for job in jobs:
        trials, plan = root/("jobs-"+job)/"optimized/work/trials", root/job/"plans/d2.json"
        validated = m.cohort(trials, plan, archive_root=archive_root)
        m._require(validated["batch"] == job[6:], "wrong public cohort")
        basis[job] = {k: v for k, v in validated.items() if k != "records"}
        for name, scored in validated["records"].items():
            path = trials/"results"/(name+".npz")
            m._require(m._pin(path) == scored["sha256"] and name not in records, "changed trace")
            with np.load(path, allow_pickle=False) as z:
                case = json.loads(str(z["case"]))
                records[name] = dict(
                    job=job, key=case["key"], role=scored["role"], sha256=scored["sha256"],
                    stops=releases(case, z["rows"], z["robust_phase"], str(z["fault"])),
                    changes=switches(case, z, scored) if scored["tracking"]["edges"] else [])
    return dict(study_only=True, public_only=True, post_hoc=True, gate=False,
                promote=False, training=False, deployed=False, sealed=False,
                code_sha256=m._pin(Path(__file__)), scorer_sha256=m._pin(Path(m.__file__)),
                basis=basis, summary=_counts(records), records=records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--jobs", required=True, nargs="+", choices=sorted(JOBS))
    parser.add_argument("--archive-root", type=Path)
    args = parser.parse_args()
    result = report(args.root, args.jobs, archive_root=args.archive_root)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
