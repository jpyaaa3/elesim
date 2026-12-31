"""Compare two registered four-foot load treatments without rescoring a stop as a pass."""
from pathlib import Path

import numpy as np

from .go2_compound_audit import measured_stop
from .go2_gen2_screen import STAND_FILE, STAND
from .go2_robust_acceptance_registry import checked_path, fingerprint, parse, read, require


def measure(rows, stand, release, score):
    """Use the full physical history including the guard interval for diagnostics."""
    steps = score["ticks"]
    require(steps == len(rows)-1 and score["release"] == release
            and rows.shape == (steps+1, 59) and np.isfinite(rows).all()
            and np.array_equal(rows[:, 0], np.arange(steps+1)), "wrong physical clock")
    ready = measured_stop(rows, stand)
    require(np.array_equal(rows[:, 9], ready) and
            ready[0] != any(reason == "preparation" for _,reason in score["violations"]),
            "inconsistent measured stance")
    err = rows[:, 5]-np.rad2deg(stand["rpy"][1])
    full = steps == release+300 and not score["fault"]
    consecutive = int(np.cumprod(ready[release+1:][::-1]).sum()) if full else 0
    return dict(prepared=bool(ready[0]), initial_pitch_deg=float(err[0]),
                min_start_contact_n=float(rows[0, 10:14].min()), full=full,
                final_pitch_deg=float(err[-1]) if full else None, final_hold=consecutive,
                fault=score["fault"], violations=score["violations"],
                stop100=bool(full and consecutive >= 100),
                first_after_start=next((v for v in score["violations"] if v[0] > 0), None))


def _episode(root, name, index, case, record, stand, pin):
    folder = root/f"jobs-{name}{index}/optimized/work/trials"
    fname = case["name"]+".npz"
    receipt = read(folder/"receipt.json")
    digest = record["sha256"]
    require(receipt["accepted"] and receipt["files"][fname] == digest
            and record["scene"] == case["scene"], "wrong acquisition")
    with np.load(checked_path(folder, "results/"+fname, digest), allow_pickle=False) as z:
        require(parse(str(z["case"])) == dict(case, boot=True) and str(z["plan_hash"]) == pin
                and "robust_targets" not in z and not z["timing"][:, 1].any(),
                "unpaired solver or learned control")
        result = measure(z["rows"], stand, case["n"], record["motion"])
        warm = z["trim_warm"]
        require(warm.shape == (120, 52) and np.isfinite(warm).all(), "missing initial state")
        result.update(sha256=digest, delivered=record["delivered"], passed=record["passed"],
                      trim=record["carried"].get("trim"))
        return result, warm[0, :40]


def compare(root, before, after, index):
    root = Path(root)
    require(fingerprint(STAND_FILE) == STAND, "different standing reference")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        stand = dict(z)
    records = {}
    baseline = {}
    for name in (before, after):
        trial = read(root/f"v2-{name}/probe{index}.json")
        plan = root/f"{name}{index}/plans/d2.json"
        cases = read(plan)
        pin = fingerprint(plan)
        require(trial["analysis_only"] and trial["promote"] is False
                and trial["plan"] == pin and len(cases) == len(trial["results"]) == 8
                and {r["key"] for r in cases} == set(trial["results"]), "unregistered study")
        if name == before:
            source = pin
        require(pin == source, "different command or environment")
        for c in cases:
            k = c["key"]
            r, first = _episode(root, name, index, c, trial["results"][k], stand, pin)
            if name == before:
                baseline[k] = first
                records[k] = dict(scene=c["scene"], before=r)
            else:
                d = abs(first-baseline[k])
                records[k].update(after=r, initial_load_delta_n=float(d[6:10].max()),
                                  initial_joint_delta_rad=float(d[16:28].max()))
    result = dict(analysis_only=True, promote=False, source=source, records=records)
    for side in ("before", "after"):
        values = [record[side] for record in records.values()]
        result[side] = {k:sum(r[k] for r in values)
                        for k in ("prepared", "full", "stop100", "delivered", "passed")}
        result[side]["max_start_pitch_deg"] = max(abs(r["initial_pitch_deg"]) for r in values)
    result["lost"] = [k for k,r in records.items() if r["before"]["passed"] and not r["after"]["passed"]]
    return result
