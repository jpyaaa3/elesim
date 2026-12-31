"""Attribute public hind-contact target changes to actual command channels.

No rollout or scoring. Read the two public GPU1 branches, validate receipt
chains and limit all samples to the first violation or the end of the trace.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import go2_gen2_deadline_transfer_pairs as pairs
    from . import go2_gen2_deadline_hind_height as height
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import go2_gen2_deadline_transfer_pairs as pairs
    import go2_gen2_deadline_hind_height as height

require = pairs.require
cohort = height.cohort


def breakdown(t, leg, pose, base, fixed, policy, output):
    """At fixed current body pose replace the three command terms in order."""
    roll, pitch = np.deg2rad(pose[4:6])
    up = np.array([-np.sin(pitch), np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll)])
    last, now = output[t-1:t+1]
    require(np.allclose(base[t-1:t+1]+fixed[t-1:t+1]+policy[t-1:t+1],
                        output[t-1:t+1], rtol=0., atol=1.e-12), "unexplained position command")
    if t % 2:
        require(np.array_equal(policy[t], policy[t-1]) and np.array_equal(fixed[t], fixed[t-1]),
                "odd-tick correction changed")
    steps = np.stack([last, base[t]+fixed[t-1]+policy[t-1],
                      base[t]+fixed[t]+policy[t-1], now])
    points = height.feet(steps.reshape(-1, 4, 3))[:, leg]
    values = np.diff(points @ up)*1000.
    return dict(zip(("base", "transfer", "learned"), map(float, values)))


def contact_record(event, a, base, fixed, policy, end):
    sample = event["returned"]
    t = sample["tick"]
    leg = cohort.LEGS.index(event["leg"])
    require(event["begin"] < t < event["stop"] <= end, "wrong contact phase")
    rows, obs, write = a["rows"], a["robust_feedback"], a["write"]
    terms = breakdown(t, leg, rows[t], base, fixed, policy, write[:, -12:])
    require(abs(sum(terms.values())-sample["change_mm"]["joint"]) < 1.e-8, "height decomposition")
    first_even = t + t % 2
    # A delivery after a physical crossing may correspond to a prior frame.
    # Only the logged observation can establish what the policy had available.
    stop = min(t+3, end, event["stop"])
    even = np.arange(first_even, stop, 2, dtype=int)
    loads = obs[even, 12+leg]
    return dict(leg=event["leg"], tick=t, age=t-event["begin"], even=t % 2 == 0,
                parts_mm=terms, delta_mm=sample["change_mm"], physical_N=rows[t-1:min(t+3,end+1),10+leg].tolist(),
                delivered_N=obs[t:stop,12+leg].tolist(), update_ticks=even.tolist(),
                update_loads_N=loads.tolist(), after_N=float(rows[t+1,10+leg]),
                delivered_at_contact_N=sample["delivered_N"])


def analyze(z, row, role, corrected):
    case, phase, a = cohort.arrays(z, row)
    targets = a["robust_targets"]
    pairs.audit_targets(z, role)
    policy = targets[:, 14:26][:, pairs.LEG_ORDER]
    if corrected:
        base = z["cts_transfer_base"]
        fixed = z["cts_transfer_guard"][:, pairs.LEG_ORDER]
    else:
        base = targets[:, 26:38]
        fixed = np.zeros_like(base)
    require(np.array_equal(base + fixed, targets[:, 26:38])
            and not fixed[targets[:, 1] == 0].any(), "wrong transfer trace")
    start, failure = case["n"], row["first_violation"]
    end = min(row["ticks"], failure["tick"]) if failure else row["ticks"]
    events, error = height.rear_events(phase, a["rows"], a["write"], a["robust_feedback"], start, end)
    contacts = [contact_record(e, a, base, fixed, policy, end) for e in events if e["returned"]]
    return dict(scene=row["scene"], name=case["name"], hash=row["evidence"]["hash"],
                passed=row["passed"], release=start, end=end, before_release=end<=start,
                failure=failure, error_m=error, placements=len(events), contacts=contacts)


def measure(base):
    field = base.parent/"go2-gen2-v2-field413"
    records, receipts = [], {}
    for job, (original, seed, panel) in pairs.JOBS.items():
        receipts[original], before = pairs.verified(base, original, seed, panel)
        receipts[job], after = pairs.verified(base, job, seed, "transfer-"+panel)
        compared = pairs.read(base/"v2-review1175"/(job+".json"))
        require(compared["state"] == "compared" and compared["review"] == receipts[job]
                and compared["reference_review"] == receipts[original], "different 1175 review")
        for role, rows in before.items():
            require(rows.keys() == after[role].keys(), "different panels")
            for scene, old in rows.items():
                new = after[role][scene]
                require([r["evidence"]["hash"] for r in (old,new)] ==
                        compared["records"][role][scene]["hashes"], "changed inputs")
                with pairs.source(field, old) as a, pairs.source(field, new) as b:
                    require(json.loads(str(a["case"])) == json.loads(str(b["case"])), "different case")
                    x, y = analyze(a, old, role, False), analyze(b, new, role, True)
                records.append(dict(seed=seed, panel=panel, role=role, original=x, transfer=y))
    require(len(records) == 128, "incomplete matched cohort")
    return dict(public=True, promote=False, receipts=receipts, records=records)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    result = measure(args.base.resolve(strict=True))
    raw = json.dumps(result, sort_keys=True, allow_nan=False)
    with args.out.open("x") as stream:
        stream.write(raw)
    print("verified pairs", len(result["records"]))


if __name__ == "__main__":
    main()
