"""Compare two completed D2 surface probes, preserving their original verdicts.

Run as a module with ROOT BEFORE AFTER, e.g. ROOT basis238 gap257. Only read
the two signed-off practice runs. The JSON on stdout cannot authorize training.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

from .go2_robust_acceptance_registry import (
    COMPOUND, ID, SHA256, checked_path, digest, fingerprint, parse, read, require,
)


def _ledger(path, expected):
    pins = {}
    for line in path.read_text().splitlines():
        pin, name = line.split()
        require(SHA256.fullmatch(pin) and name not in pins, "invalid evidence ledger")
        pins[name] = pin
    require(set(pins) == expected, "unexpected ledger entries")
    return pins


@dataclass
class Panel:
    plan: str
    cases: list
    records: dict
    files: dict
    gpu: str
    plant: str
    controller: str


def _panel(root, study, index, review):
    """Check the closed evidence chain without importing any experiment source."""
    base = f"v2-{study}"
    trial = f"{study}{index}"
    job = f"jobs-{trial}"
    probe = f"probe{index}"
    state = f"{job}/state.json"
    plan = f"{trial}/plans/d2.json"
    manifest = f"{job}/optimized/manifest.json"
    data = f"{job}/optimized/work/trials"
    receipt = f"{data}/receipt.json"
    paths = {state, plan, manifest, receipt}
    ledger = checked_path(root, f"{base}/{probe}.ok", review[probe+".ok"])
    pins = _ledger(ledger, {probe+".json"} | {"../"+p for p in paths})
    report = read(checked_path(root, f"{base}/{probe}.json", pins[probe+".json"]))
    # Only the known sibling paths are accepted, never follow a path from the ledger.
    files = {p: read(checked_path(root, p, pins["../"+p])) for p in paths}
    run, cases, meta, collected = (files[p] for p in (state, plan, manifest, receipt))
    gpu = meta["executor"]["gpu_uuid"]
    pin = pins["../"+plan]
    entries = report["results"]
    require(meta["complete"] is True and meta["accepted"] is True and collected["accepted"] is True
            and run["verified"]["manifest"] == pins["../"+manifest]
            and run["experiment"] == study and run["gpu"] == report["device"]["gpu_uuid"] == gpu
            and run["analysis_only"] is report["analysis_only"] is True
            and run["promote"] is report["promote"] is False
            and report["scope"] == "public D2 exposure only"
            and report["plan"] == meta["inputs"]["cases"]["."]["sha256"] == pin,
            "unverified D2 practice batch")
    physical = {k: v for k, v in meta["inputs"].items() if k != "cases"}
    image = meta["executor"]["roles"]["sim"]["image_id"]
    require(digest([physical, gpu, image]) == report["device"]["screen_bundle"],
            "different controller bundle")
    research = physical["research"].copy()
    controller = {k: research.pop(k, None) for k in ("go2_compound_trial.py", "go2_gen2_floor_gap.py")}
    require(controller["go2_compound_trial.py"] and len(cases) == 8
            and set(entries) == {c["key"] for c in cases} == set(COMPOUND)
            and set(collected["files"]) == {c["name"]+".npz" for c in cases}
            and len(collected["files"]) == 8, "incomplete practice panel")
    raw = {}
    for c in cases:
        key = c["key"]
        row = entries[key]
        require(ID.fullmatch(c["name"]) and c["path"] == "D2" and c["tail"] == 300
                and c["gen2_stage_three"] is True and c["split"] == "surface_measurement"
                and c["analysis_only"] is True and c["promote"] is False
                and c["stratum"] == "friction_load_arm" and c["seed"] == 226101+index//2
                and c["gen2_carry"]["expected"]["mode"] == ("G", "H")[index % 2]
                and SHA256.fullmatch(c["scene"]) and row["scene"] == c["scene"]
                and not {"robust", "ablate", "branch", "train_block"}.intersection(c),
                "wrong command or practice assignment")
        filename = c["name"]+".npz"
        require(row["sha256"] == collected["files"][filename] ==
                meta["artifacts"]["work/trials/results/"+filename]["sha256"],
                "raw result changed")
        raw[key] = checked_path(root, data+"/results/"+filename, row["sha256"])
    for field in ("passed", "delivered"):
        require(report[field] == sum(r[field] for r in entries.values()), "different probe totals")
    return Panel(pin, cases, entries, raw, gpu, digest([dict(physical, research=research), image]),
                 digest(controller))


def _first(mask):
    ticks = np.flatnonzero(mask)
    return int(ticks[0]) if ticks.size else None


def _summary(rows, stages, motion, passed):
    """Distinguish landing sequence completion from the measured support loads."""
    settle = stages == "settle"
    landed = _first(settle | (stages == "hold"))
    missing = rows[:, 10:14] <= 5.
    loss = settle & missing.any(axis=1)
    # The last row is a state sample without a new motor command.
    full = len(rows)-1 == motion["release"]+300 and not motion["fault"]
    hold = int(np.cumprod(rows[::-1, 9]).sum()) if full else 0
    fail = motion["first_violation"]
    require(not passed or (full and hold >= 100 and fail is None), "unsupported passing stop")
    require(not full or motion["final_hold"] == hold, "different final hold")
    if passed:
        failure = None
    elif fail is None:
        failure = "exposure"
    elif landed is None or fail < landed:
        failure = "before_four_landings"
    else:
        failure = "after_four_landings"
    return dict(passed=passed, failure=failure, first_violation=fail, fault=motion["fault"],
                ticks=len(rows)-1, last_command_stage=str(stages[-2]), four_landings=landed,
                settle_ticks=int(settle.sum()), settle_loss_ticks=int(loss.sum()),
                first_settle_loss=_first(loss), rear_loss_ticks=int((settle & missing[:, 2:].any(1)).sum()),
                loss_by_foot=dict(zip(("FL", "FR", "RL", "RR"), missing[settle].sum(0).tolist())),
                hold_loss_ticks=int(((stages == "hold") & missing.any(axis=1)).sum()),
                final_hold=hold, stop100=hold >= 100, end_pitch_deg=float(rows[-1, 5]))


def _episode(z, case, panel):
    record = panel.records[case["key"]]
    motion = record["motion"]
    rows, stages, write = z["rows"], z["stages"], z["write"]
    n = len(rows)-1
    require(parse(str(z["case"])) == dict(case, boot=True) and str(z["plan_hash"]) == panel.plan
            and "robust_targets" not in z and parse(str(z["solver_meta"])) == {}
            and motion["solver_free"] is motion["independent"] is True
            and motion["ticks"] == n and motion["release"] == case["n"]
            and motion["fault"] == str(z["fault"]) and 0 < n <= case["n"]+300
            and rows.shape == (n+1, 59) and stages.shape == (n+1,)
            and np.array_equal(rows[:, 0], np.arange(n+1)) and np.isin(rows[:, 9], [0, 1]).all()
            and write.shape == (n, 19) and (write[:, 0] == 1).all() and not write[:, 2:7].any()
            and z["timing"].shape == (n, 4) and not z["timing"][:, 1].any()
            and z["arm_measured"].shape == (n, 12) and z["arm_target"].shape == (n, 4)
            and z["trim_warm"].shape == (120, 52)
            and all(np.isfinite(x).all() for x in (rows, write, z["arm_measured"], z["arm_target"],
                                                   z["trim_warm"], z["timing"])),
            "invalid physical evidence")
    ground = record["ground"]
    require(motion["profile"] == "random" and motion["criteria_version"] == 2
            and record["delivered"] is bool(ground["complete"] and ground["reached"]
                                           and record["carried"]["bounded"])
            and motion["status"] in ("PASS", "FAIL")
            and record["passed"] is (record["delivered"] and motion["status"] == "PASS"),
            "different practice verdict")
    return dict(_summary(rows, stages, motion, record["passed"]),
                delivered=record["delivered"], sha256=record["sha256"])


def _changes(a, b, same_gpu):
    """State at k precedes write k. Require matching states through that write."""
    x, y = a["rows"], b["rows"]
    n = min(len(x), len(y))
    t = b["floor_trace"]
    settle = b["stages"] == "settle"
    require("floor_trace" not in a and t.shape == (len(y), 3) and np.isfinite(t).all()
            and np.array_equal(t[:, 0], np.arange(len(y))) and np.all((t[:, 2] > 0) & (t[:, 2] <= 1))
            and np.array_equal(t[settle, 1], np.cumsum(np.min(y[settle, 10:14], axis=1) <= 5.)),
            "invalid settling trace")
    limited = settle & (t[:, 2] < 1.)
    first_limit = _first(limited)
    w, v = a["write"][:n-1], b["write"][:n-1]
    first = _first((w[:, 1] != v[:, 1]) | (w[:, 7:] != v[:, 7:]).any(1))
    state = _first((x[:n, 1:7] != y[:n, 1:7]).any(1) | (x[:n, 10:56] != y[:n, 10:56]).any(1))
    load = _first((x[:n, 10:14] != y[:n, 10:14]).any(1))
    require(np.array_equal(x[:n, 56:], y[:n, 56:])
            and np.array_equal(a["arm_target"][:n-1], b["arm_target"][:n-1]),
            "different movement or arm targets")
    end = n-1 if first is None else first
    through = min(end+1, n-1)
    matched = (all(np.array_equal(a[f], b[f]) for f in ("stand", "history0", "arm0", "mu", "trim_warm"))
               and np.array_equal(x[:end+1], y[:end+1])
               and np.array_equal(a["stages"][:through], b["stages"][:through])
               and np.array_equal(a["arm_measured"][:end], b["arm_measured"][:end]))
    reasons = []
    if not same_gpu:
        reasons.append("different_gpu")
    if not matched:
        reasons.append("different_prefix")
    if first is None:
        reasons.append("no_output_change")
    else:
        if first != first_limit or not (w[first, 1] == v[first, 1] == 1):
            reasons.append("output_not_at_limit")
        if state != first+1:
            reasons.append("no_next_tick_response")
    return dict(first_limit=first_limit, limited_ticks=int(limited.sum()), first_write=first,
                first_response=state, first_load_response=load, matching_prefix=matched,
                matched_intervention=not reasons, exclusions=reasons)


def compare(root, before, after):
    root = Path(root)
    require(before != after and ID.fullmatch(before) and ID.fullmatch(after), "invalid study names")
    reviews, studies = [], []
    for name in (before, after):
        rel = f"v2-{name}/review.ok"
        pin = fingerprint(root/rel)
        ledger = _ledger(checked_path(root, rel, pin), {f"probe{i}.ok" for i in range(4)} | {"selected-gpu"})
        device = checked_path(root, f"v2-{name}/selected-gpu", ledger["selected-gpu"]).read_text().strip()
        panels = [_panel(root, name, i, ledger) for i in range(4)]
        require(device in ("1", "2") and len({(p.gpu, p.controller, p.plant) for p in panels}) == 1,
                "inconsistent device or study across panels")
        studies.append(dict(name=name, gpu=panels[0].gpu, device=device, review_sha256=pin,
                            controller=panels[0].controller))
        reviews.append(panels)
    same_gpu = studies[0]["gpu"] == studies[1]["gpu"]
    require(same_gpu == (studies[0]["device"] == studies[1]["device"]), "inconsistent GPU identity")
    records = {}
    for i, (old, new) in enumerate(zip(*reviews)):
        require(old.plan == new.plan and old.plant == new.plant and old.controller != new.controller,
                "different plan, plant or identical controllers")
        for case in old.cases:
            key, scene = case["key"], case["scene"]
            require(scene not in records and new.records[key]["paired_with"] == old.records[key]["sha256"],
                    "duplicate or unpaired scene")
            with (np.load(old.files[key], allow_pickle=False) as a,
                  np.load(new.files[key], allow_pickle=False) as b):
                records[scene] = dict(index=i, seed=case["seed"], key=key,
                                      mode=case["gen2_carry"]["expected"]["mode"],
                                      before=_episode(a, case, old), after=_episode(b, case, new),
                                      effect=_changes(a, b, same_gpu))
    result = dict(analysis_only=True, promote=False, training=False, studies=studies,
                  same_gpu=same_gpu, paired_scenes=len(records), records=records)
    for side in ("before", "after"):
        rows = [r[side] for r in records.values()]
        result[side] = dict(passed=sum(r["passed"] for r in rows), stop100=sum(r["stop100"] for r in rows),
                            failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
                            settle_loss_ticks=sum(r["settle_loss_ticks"] for r in rows))
    for label, field in (("pass", "passed"), ("brake", "stop100")):
        for kind, side in (("lost", "before"), ("recovered", "after")):
            changes = [k for k, r in records.items() if r[side][field] and r["before"][field] != r["after"][field]]
            result[f"{label}_{kind}"] = changes
            result[f"matched_{label}_{kind}"] = [k for k in changes if records[k]["effect"]["matched_intervention"]]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("before")
    parser.add_argument("after")
    opts = parser.parse_args(argv)
    try:
        print(json.dumps(compare(opts.root, opts.before, opts.after), allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, IndexError, BadZipFile) as error:
        print(f"Incomplete D2 settle comparison: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
