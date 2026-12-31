"""Audit public 1181 against the original and final-stop-only controls.

Run from BASE/v2-review1181 with python3 -IB, job name and --wait-seconds.
The second summary counts interventions strictly before the final release.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from . import go2_gen2_deadline_transfer_pairs as transfer
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import go2_gen2_deadline_transfer_pairs as transfer


JOBS = {"v2-control118110": 226101, "v2-control118120": 226102}
STUDY = "transfer-m2impact"
require = transfer.require


def physical_prefix(a, b, case, end):
    """Write k precedes the contact and applied force samples labelled k."""
    def same(key, stop):
        require(np.array_equal(a[key][:stop], b[key][:stop]), (key, end))

    observed = None if end is None else end + 1
    for key in ("trace", "arm_measured"):
        same(key, end)
    same("arm_target", observed)
    for key in ("e2_ground", "gen2_dispatch", "g2_motion", "arm_log", "g2_support"):
        if key in a or key in b:
            same(key, end)
    for key in ("e2_arm_truth", "e2_arm_sensed", "sensor_timestamp", "domain_sensed", "domain_gyro_noise"):
        if key in a or key in b:
            same(key, observed)
    for key in ("pos", "quat"):
        same(key, None if end is None else end // 4 + 1)
    for key in ("domain_contacts", "domain_force"):
        x, y = a[key], b[key]
        if end is not None:
            x, y = x[x[:, 0] < end], y[y[:, 0] < end]
        require(np.array_equal(x, y), (key, end))
    if "gen2_impacts" in case or "gen2_probe" in case:
        cmds = [json.loads(str(z["g2_wrench"])) for z in (a, b)]
        prefix = [[c for c in stream if end is None or c["tick"] < end] for stream in cmds]
        require(prefix[0] == prefix[1], "different external wrench")
        keys = ["g2_applied", "g2_origin", "g2_cleared"]
        if "gen2_impacts" in case:
            keys.append("g2_impact_pose")
            starts = {e["start"] for e in case["gen2_impacts"]["events"]}
            count = sum(c["tick"] in starts for c in prefix[0])
            if count or end is None:
                same("g2_onset_poses", None if end is None else count)
        for key in keys:
            require(all(len(z[key]) == len(c) for z, c in zip((a, b), cmds)), key)
            if prefix[0] or end is None:
                same(key, None if end is None else len(prefix[0]))


def traces(old, final, new, case, role):
    release = case["n"]
    transfer.compare_traces(old, final, release, role)
    detail = transfer.compare_traces(old, new, release, role, continuous=True)
    physical_prefix(old, new, case, detail["writer"]["trigger"])
    mid = int(new["cts_transfer_guard"][:release].any(axis=1).sum())
    if mid:
        writer = transfer.compare_traces(final, new, release, role, continuous=True)["writer"]
    else:
        writer = transfer.first_output(final, new, None)
        for key in ("write", "robust_targets", "robust_feedback", "robust_phase", "robust_policy_raw",
                    "rl_sensors", "cts_transfer_base", "cts_transfer_guard"):
            require(np.array_equal(final[key], new[key]), ("1175 replay", key))
    physical_prefix(final, new, case, writer["trigger"])
    return detail, mid, writer


def compare(field, role, original, prior, row):
    ev = row["evidence"]
    with transfer.source(field, original) as a, transfer.source(field, prior) as f, transfer.source(field, row) as b:
        case = json.loads(str(b["case"]))
        require(case["split"] == "screen" and case["scene"] == row["scene"]
                and case["name"] == ev["name"] and (case.get("ablate") == "off") == (role == "off"),
                ev["name"])
        for z, item in ((a, original), (f, prior), (b, row)):
            proof = item["evidence"]
            require(all(item[k] == row[k] for k in ("scene", "key", "checkpoint", "role"))
                    and all(proof[k] == ev[k] for k in ("name", "engine"))
                    and json.loads(str(z["case"])) == case and len(z["write"]) == item["ticks"]
                    and str(z["fault"]) == item["fault"] and str(z["plan_hash"]) == proof["plan"]
                    and str(z["rl_checkpoint"]) == item["checkpoint"] == case["robust"]["sha256"]
                    and int(z["rl_updates"]) == 10, (ev["name"], "unmatched evidence"))
        detail, mid, writer = traces(a, f, b, case, role)

    def outcomes(before, output):
        values = {k: [before[k], row[k]] for k in transfer.FIELDS}
        if output["first"] is None:
            require(all(x == y for x, y in values.values()), "changed without output")
        return dict(hashes=[before["evidence"]["hash"], ev["hash"]], **values)

    return dict(name=ev["name"], key=row["key"], **detail, **outcomes(original, detail["writer"]),
                intermediate_ticks=mid, reproduced_1175=not mid,
                vs_1175=dict(trace=mid, writer=writer, **outcomes(prior, writer)))


def review(base, name):
    seed = JOBS[name]
    digest, new = transfer.verified(base, name, seed, STUDY, count=32)
    field = base.parent / "go2-gen2-v2-field413"
    references = {}
    records = {r: {} for r in transfer.ROLES}
    for final, (original, plant, panel) in transfer.JOBS.items():
        if seed != plant:
            continue
        references[original], old = transfer.verified(base, original, seed, panel)
        references[final], prior = transfer.verified(base, final, seed, "transfer-" + panel)
        for role, rows in records.items():
            scenes = old[role].keys()
            require(scenes == prior[role].keys() and scenes <= new[role].keys()
                    and scenes.isdisjoint(rows), (panel, role, "unpaired scene"))
            for scene in scenes:
                rows[scene] = compare(field, role, old[role][scene], prior[role][scene], new[role][scene])
    require(all(rows.keys() == new[r].keys() for r, rows in records.items()), "missing panel")
    groups = {r: list(rows.values()) for r, rows in records.items()}
    groups["total"] = [row for rows in groups.values() for row in rows]
    return dict(state="compared", name=name, seed=seed, study=STUDY, review=digest, promote=False,
                reference_reviews=references, records=records,
                summary={r: transfer.summarize(rows) for r, rows in groups.items()},
                summary_1175={r: transfer.summarize(x["vs_1175"] for x in rows) for r, rows in groups.items()})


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
    receipts = [base / "v2-deadline968" / job / "result.json" for job in
                [args.name] + [j for j, (_, seed, _) in transfer.JOBS.items() if seed == JOBS[args.name]]]
    deadline = time.monotonic() + args.wait_seconds
    while not all(p.is_file() for p in receipts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(json.dumps(dict(state="pending", name=args.name, promote=False)))
            return 2
        time.sleep(min(remaining, 15))
    result = review(base, args.name)
    payload = json.dumps(result, sort_keys=True, allow_nan=False)
    with (args.out or Path(args.name + ".json")).open("x") as stream:
        stream.write(payload)
    print(json.dumps({k: result[k] for k in ("name", "state", "summary", "summary_1175", "promote")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
