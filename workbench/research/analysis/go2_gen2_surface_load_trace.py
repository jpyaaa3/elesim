"""Read the 100 Hz physical support trace independently of the public score.

An interrupted trajectory contributes only its observed samples. Ground-force
loss is diagnostic and does not by itself prove geometric separation.
"""
import json
import numpy as np

from .go2_robust_acceptance_registry import checked_path, require
from ..support.go2_gen2_criteria import RANDOM

FEET = ("FL", "FR", "RL", "RR")


def _intervals(mask):
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return dict(total_ms=10*int(mask.sum()), longest_ms=10*int(max(lengths, default=0)))


def measure(rows, score):
    ticks, release = score["ticks"], score["release"]
    require(type(ticks) is int and type(release) is int and release > 0 and ticks > 0
            and rows.shape == (ticks+1, 59) and np.array_equal(rows[:, 0], np.arange(ticks+1))
            and np.isfinite(rows[:, 9:14]).all() and np.isin(rows[:, 9], (0, 1)).all()
            and score["profile"] == RANDOM.name and score["criteria_version"] == 2,
            "invalid support samples")
    require(score["execution"] in ("finished", "aborted") and ticks <= release+RANDOM.tail,
            "invalid support horizon")
    stop = rows[release+1:]
    load = stop[:, 10:14]
    weak = load <= 5.
    both = weak[:, 2:].all(axis=1)
    initial = both[:24]
    final = None
    if score["execution"] == "finished":
        info, errors = RANDOM.stand(stop[:, 9].astype(bool).tolist(), release)
        require(score["final_hold"] == info["final_hold"]
                and (not score["passed"] or (not errors and not score["fault"])),
                "different terminal hold")
        minimum = load[-RANDOM.hold:].min(axis=0)
        require(not score["passed"] or np.all(minimum > 5.), "unloaded final support")
        final = dict(ticks=info["final_hold"], minimum_N=dict(zip(FEET, minimum.tolist())))
    else:
        require(not score["passed"] and score.get("final_hold") is None, "credited partial stop")
    return dict(observed=len(stop), final=final, passed=score["passed"], fault=score["fault"],
                rear=_intervals(both), rear_first_240ms=_intervals(initial),
                per_foot={f: _intervals(weak[:, i]) for i, f in enumerate(FEET)})


def handoff(rows, write, stages, entry, release):
    """State k precedes write k. Only k+1 can show its physical response."""
    n = len(rows)-1
    require(write.shape == (n, 19) and stages.shape == (n+1,)
            and np.all(write[:, 0] == 1) and (entry == -1 or 0 <= entry < n)
            and np.array_equal(write[:, 1], np.arange(n) >= (n if entry == -1 else entry))
            and np.isfinite(rows[:, [5, 6, 14, 15]]).all(), "invalid brake timeline")
    if n <= release:
        return None
    require(release >= 23 and stages[release-1] == "cts" and stages[release] == "zero",
            "wrong release edge")
    stop = rows[release:release+25]
    front = (stop[:, 10:12] > 5.).all(axis=1)
    rear = (stop[1:, 12:14] <= 5.).all(axis=1)
    before = (rows[release-23:release+1, 12:14] <= 5.).all(axis=1)

    def snapshot(i):
        if i is None:
            return None
        r = rows[release+i]
        yaw = np.deg2rad(r[6])
        return dict(ms=10*i, pitch_deg=float(r[5]), loads_N=r[10:14].tolist(),
                    forward_mps=float(r[14]*np.cos(yaw)+r[15]*np.sin(yaw)))

    def first(mask, offset):
        hits = np.flatnonzero(mask)
        return snapshot(int(hits[0])+offset if len(hits) else None)

    # A stop at the horizon can truncate the run. Never extend it by inference.
    edges = np.diff(np.r_[0, rear.astype(int), 0])
    starts = np.flatnonzero(edges == 1)
    lengths = np.flatnonzero(edges == -1)-starts
    longest = int(starts[np.argmax(lengths)])+1 if len(starts) else None
    return dict(prior_rear=_intervals(before), release=snapshot(0),
                first_front=first(front, 0), sustained_front=first(front[:-1] & front[1:], 0),
                first_rear_loss=first(rear, 1), longest_start=snapshot(longest),
                end_240ms=snapshot(24 if len(stop) == 25 else None),
                placement=snapshot(entry-release if entry >= 0 else None))


def panel(job, records, plan_pin, receipt_pin):
    folder = job/"optimized/work/trials"
    receipt = json.loads(checked_path(folder, "receipt.json", receipt_pin).read_bytes())
    files = {tag+"-"+key+".npz": row["sha256"]
             for tag, group in records.items() for key, row in group.items()}
    require(len(files) == 56 and receipt["accepted"] is True and receipt["files"] == files,
            "incomplete public traces")
    out = {}
    for tag, group in records.items():
        out[tag] = {}
        for key, row in group.items():
            name = tag+"-"+key
            path = checked_path(folder, "results/"+name+".npz", row["sha256"])
            with np.load(path, allow_pickle=False) as z:
                case = json.loads(str(z["case"]))
                require(case["name"] == name and case["n"] == row["release"]
                        and str(z["plan_hash"]) == plan_pin and str(z["fault"]) == row["fault"]
                        and len(z["write"]) == row["ticks"], "wrong support trace")
                rows = z["rows"]
                out[tag][key] = measure(rows, row)
                out[tag][key]["timing"] = handoff(rows, z["write"], z["stages"],
                                                  int(z["entry"]), row["release"])
    return out
