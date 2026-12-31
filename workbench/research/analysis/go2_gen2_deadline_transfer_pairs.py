"""Compare a complete public 1175 transfer study with its frozen GPU1 control.

From BASE/v2-review1175 run this file with python3 -IB, a job name such as
v2-control117510 and optionally --wait-seconds 7200. A successful comparison
means that the evidence matched, irrespective of the measured outcome.
"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np

if __package__:
    from .go2_gen2_deadline_motor_pair import first_output
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from go2_gen2_deadline_motor_pair import first_output


JOBS = {
    "v2-control117510": ("v2-control103610", 226101, "m2"),
    "v2-control117520": ("v2-control113410", 226102, "m2"),
    "v2-control117511": ("v2-control103611", 226101, "impact"),
    "v2-control117521": ("v2-control113411", 226102, "impact"),
}
REFERENCE_PINS = {
    "v2-control103610": "ba6188b4d127f57149c34843606f3341e4d295246e0cfac098ff2376631a2993",
    "v2-control113410": "708ee66a3be8e396b8c5a9e24cb92284880773decce33246b88bbbcb4dfcb601",
    "v2-control103611": "98725b9953addb2d664ad548010667015e5c5bec48105f55d22bb2a271c33df4",
    "v2-control113411": "a37b4d86735289897bae6128ecf0d9751f0e9d58c39ed41f0ffdcad724578841",
}
GPU = "GPU-bad354e5-f275-d990-caab-8aa0025827d1"
ROLES = {"parent": "actor", "off": "off"}
FLAGS = ("passed", "balance", "stand", "command", "precise_stand", "observed")
FIELDS = FLAGS + ("fault", "first_violation")
LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def contents(path, expected=None):
    require(path.is_file() and not path.is_symlink(), str(path))
    raw = path.read_bytes()
    if expected is not None:
        require(sha256(raw).hexdigest() == expected, f"changed input {path}")
    return raw


def read(path, expected=None):
    return json.loads(contents(path, expected))


def verified(base, name, seed, study, *, count=16):
    require(count == (32 if study == "transfer-m2impact" else 16), "wrong panel size")
    kit = base / name
    queue = base / "v2-deadline968" / name
    result = read(queue / "result.json")
    spec = read(queue / "job.json", result["request"])
    require(result["state"] == "verified" and result["code"] == 0
            and result["request"] == read(queue / "intent.json")["request"]
            and spec["kit"] == name and spec["gpu"] == 1 and spec["uuid"] == GPU, name)
    review = contents(kit / "review.ok", result["review"])
    pins = {}
    for line in review.decode().splitlines():
        digest, filename = line.split(maxsplit=1)
        file = Path(filename)
        require(file.parent in (Path("."), kit) and file.name not in pins, filename)
        pins[file.name] = digest
        if file.name != "scores.json":
            contents(kit / file.name, digest)
    require(pins["files.sha256"] == spec["pin"], name)
    if name in REFERENCE_PINS:
        require(pins["scores.json"] == REFERENCE_PINS[name], name)
    scores = read(kit / "scores.json", pins["scores.json"])
    records = scores["records"]
    require(scores["public"] is True and scores["sealed"] is False and scores["promote"] is False
            and scores["seed"] == seed and scores["study"] == study and records.keys() == ROLES.keys()
            and len(records["parent"]) == count and records["parent"].keys() == records["off"].keys(), name)
    trials = {name[3:] + "b0", name[3:] + "b1"}
    require(set(spec["trials"]) == trials, name)
    for role, rows in records.items():
        for scene, row in rows.items():
            ev = row["evidence"]
            require(row["scene"] == scene and row["updates"] == 10 and ev["gpu"] == GPU
                    and ev["job"] in trials and ev["name"].startswith(ROLES[role] + "-")
                    and Path(ev["name"]).name == ev["name"] and all(type(row[f]) is bool for f in FLAGS)
                    and isinstance(row["fault"], str), (name, role, scene))
    return result["review"], records


def source(field, row):
    ev = row["evidence"]
    path = field / ("jobs-" + ev["job"]) / "optimized/work/trials"
    receipt = read(path / "receipt.json", ev["receipt"])
    filename = ev["name"] + ".npz"
    require(receipt["accepted"] is True and receipt["files"][filename] == ev["hash"], filename)
    return np.load(BytesIO(contents(path / "results" / filename, ev["hash"])), allow_pickle=False)


def audit_targets(z, role):
    targets = z["robust_targets"]
    n = len(z["write"])
    require(n > 0 and targets.shape == (n, 50) and z["robust_phase"].shape == (n,)
            and z["robust_feedback"].shape == (n, 52) and z["robust_policy_raw"].shape == (n, 12)
            and z["rl_sensors"].shape == (n, 26)
            and z["rows"].shape == (n+1, 59) and np.array_equal(z["rows"][:, 0], np.arange(n+1)),
            "invalid transfer clock")
    delta = targets[:, 14:26]
    require(role != "off" or not delta.any(), "off applied an actor correction")
    position = targets[:, 1] == 1
    # Only position writes reorder the joint-major offsets to leg-major order.
    applied = delta.copy()
    applied[position] = delta[position][:, LEG_ORDER]
    require(np.allclose(targets[:, 26:38] + applied, targets[:, 38:50], rtol=0., atol=1.e-12),
            "unexplained joint target")


def pending_restart(z, active, release):
    """Prove the brake still owns a requested restart, without credit for delivery."""
    request = z["robust_feedback"][:, :3]
    pending = active[request[active].any(axis=1)]
    if not pending.size:
        return []
    require("case" in z and "gen2_dispatch" in z, "intervention during motion")
    case = json.loads(str(z["case"]))
    require(case.get("gen2_restart") == "stand" and case["n"] == release,
            "unregistered restart")
    windows = [(a, b, u) for (a, v), (b, u) in zip(case["switch"], case["switch"][1:])
               if not np.any(v) and np.any(u)]
    require(len(windows) == 1, "ambiguous restart")
    start, end, command = windows[0]
    last = int(pending[-1])
    require(0 <= start and end - start == 220 and end % 2 == 0
            and end <= pending[0] <= last < release, "not a restart request")
    wait = slice(end, last + 1)
    d = z["gen2_dispatch"]
    n = len(request)
    require(d.shape == (n, 6) and np.isfinite(d).all()
            and np.array_equal(d[:, 0], np.arange(n)) and np.isin(d[:, 2], [0, 1]).all()
            and not d[1::2, 2].any() and np.array_equal(d[:, 3:], z["trace"][:, :3])
            and np.array_equal(request, z["rows"][:-1, 56:59])
            and not request[start:end].any() and np.all(request[wait] == command),
            "unproven restart dispatch")
    # A zero requested velocity is insufficient. Prove that the original
    # stop clock never reset, there was no CTS call, and every output during
    # the wait went to the position servo. first_output also checks all joints.
    require(np.array_equal(d[start:last+1, 1], np.arange(last-start+1))
            and not d[wait, 2:].any() and np.all(z["write"][wait, :2] == 1)
            and np.all(z["robust_targets"][wait, 1] == 1)
            and np.isin(z["robust_phase"][wait],
                        ("place_FL", "place_FR", "place_RL", "place_RR", "transfer", "hold", "settle")).all(),
            "intervention during motion")
    return pending.tolist()


def compare_traces(a, b, release, role, *, continuous=False):
    """Check pre-command state at the trigger and the complete unmodified cruise."""
    audit_targets(a, role)
    audit_targets(b, role)
    x, y = a["robust_targets"], b["robust_targets"]
    extra, base = b["cts_transfer_guard"], b["cts_transfer_base"]
    require(extra.shape == base.shape == (len(y), 12)
            and np.isfinite(extra).all() and np.isfinite(base).all(), "invalid transfer history")
    require(not extra[y[:, 1] == 0].any(), "transfer correction in torque mode")
    require(np.allclose(base + extra[:, LEG_ORDER], y[:, 26:38], rtol=0., atol=1.e-12),
            "unexplained change to pre-actor target")
    active = np.flatnonzero(extra.any(axis=1))
    trigger = int(active[0]) if active.size else None
    require(type(release) is int and release > 0, "invalid final release")
    pending = []
    if continuous:
        require(not np.isin(b["robust_phase"][active], ("walk", "decel")).any()
                and not b["trace"][active, :3].any(), "intervention during motion")
        pending = pending_restart(b, active, release)
    elif trigger is not None:
        require(trigger >= release and not b["robust_feedback"][release:, :3].any()
                and not np.any(b["robust_phase"][release:] == "walk"), "changed cruise")
    writer = first_output(a, b, trigger)
    for key in ("rows", "write", "robust_feedback", "robust_phase", "robust_policy_raw", "rl_sensors"):
        # Rows and delivered observations at k precede the intervention written at k.
        stop = None if trigger is None else trigger + int(key != "write")
        require(np.array_equal(a[key][:stop], b[key][:stop]), (key, trigger))
    require(np.array_equal(x[:trigger], y[:trigger]), "earlier target change")
    if trigger is not None:
        require(np.array_equal(x[trigger, :26], y[trigger, :26])
                and np.array_equal(x[trigger, 26:38], base[trigger]), "changed base or actor at trigger")
    return dict(trace=int(active.size), release=release, writer=writer,
                **({"pending_position_ticks": pending} if pending else {}),
                last_trigger=int(active[-1]) if active.size else None,
                first_phase=str(b["robust_phase"][trigger]) if active.size else None,
                peak_extra_rad=float(np.abs(extra).max()))


def compare(field, role, old, new):
    left, right = old["evidence"], new["evidence"]
    require(left["name"] == right["name"] and left["engine"] == right["engine"]
            and all(old[f] == new[f] for f in ("scene", "key", "checkpoint", "role")), left["name"])
    with source(field, old) as a, source(field, new) as b:
        case = json.loads(str(a["case"]))
        require(case == json.loads(str(b["case"])) and case["split"] == "screen"
                and case["scene"] == old["scene"] and case["name"] == left["name"]
                and (case.get("ablate") == "off") == (role == "off"), left["name"])
        for z, row in ((a, old), (b, new)):
            require(len(z["write"]) == row["ticks"] and str(z["fault"]) == row["fault"]
                    and str(z["rl_checkpoint"]) == row["checkpoint"] == case["robust"]["sha256"]
                    and int(z["rl_updates"]) == 10 and str(z["plan_hash"]) == row["evidence"]["plan"],
                    (left["name"], "unmatched physical evidence"))
        detail = compare_traces(a, b, case["n"], role)
    if detail["writer"]["first"] is None:
        require(all(old[f] == new[f] for f in FIELDS), (left["name"], "changed without output"))
    return dict(key=old["key"], name=left["name"], hashes=[left["hash"], right["hash"]], **detail,
                **{f: [old[f], new[f]] for f in FIELDS})


def summarize(pairs):
    rows = list(pairs)
    return dict(pairs=len(rows), intervened=sum(r["trace"] > 0 for r in rows),
                changed=sum(r["writer"]["first"] is not None for r in rows),
                before={f: sum(r[f][0] for r in rows) for f in FLAGS},
                after={f: sum(r[f][1] for r in rows) for f in FLAGS},
                recovered={f: sum(r[f] == [False, True] for r in rows) for f in FLAGS},
                lost={f: sum(r[f] == [True, False] for r in rows) for f in FLAGS},
                new_faults=sum(not r["fault"][0] and bool(r["fault"][1]) for r in rows),
                cleared_faults=sum(bool(r["fault"][0]) and not r["fault"][1] for r in rows))


def review(base, name):
    reference, seed, panel = JOBS[name]
    prior_hash, old = verified(base, reference, seed, panel)
    review_hash, new = verified(base, name, seed, "transfer-" + panel)
    field = base.parent / "go2-gen2-v2-field413"
    records = {}
    for role in ROLES:
        require(old[role].keys() == new[role].keys(), (role, "unpaired scene"))
        records[role] = {s: compare(field, role, old[role][s], row) for s, row in new[role].items()}
    summary = {role: summarize(rows.values()) for role, rows in records.items()}
    summary["total"] = summarize(row for rows in records.values() for row in rows.values())
    return dict(state="compared", name=name, reference=reference, seed=seed, study="transfer-" + panel,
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
    with path.open("x") as stream:
        stream.write(payload)
    print(json.dumps(dict(state=result["state"], name=args.name, summary=result["summary"], promote=False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
