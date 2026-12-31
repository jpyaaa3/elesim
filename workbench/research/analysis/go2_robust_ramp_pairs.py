"""Pair the two mass-specific development runs without pooling exploration and inference."""
import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .go2_robust_turn_warning import trace
from .go2_robust_acceptance_trials import stand_window

from .go2_robust_acceptance_registry import checked_path, read, require
from .go2_robust_receive_ramp import by_assembly

PREFLIGHT = "a7dceabea83bea8c20cf68d734ea0bfd39413d3ba03dfa82d1779f668a7047e2"


def summarize(rows, before):
    expected = {x["case"]: x for x in before}
    require(len(rows) == len(expected) == len(before) == 29 and
            {r["name"] for r in rows} == set(expected), "incomplete or duplicate pairs")
    groups = {}
    for r in rows:
        name = r["name"]
        old = expected[name]
        a, b = r["base"], r["ramp"]
        # The first modified command can itself change later load arrival.
        pair = (r["gate"] or {}).get("pair")
        require(pair == (old["gate"] or {}).get("pair") and old["original"] == a["motion"]["status"]
                and old["fault"] == a["motion"]["fault"], "preflight mismatch")
        for side in (a, b):
            m = side["motion"]
            require(side["passed"] == (m["status"] == "PASS" and not side["sensors"]["issues"])
                    and not (side["passed"] and m["fault"]), "inconsistent score")
        for field in ("initial_hash", "environment_hash", "command_hash"):
            require(a["motion"][field] == b["motion"][field], "unpaired " + field)
        group = "exploration" if r["exploratory"] else name.split("--")[-1]
        groups.setdefault(group, []).append(r)
    require({k: len(v) for k, v in groups.items()} ==
            dict(exploration=20, off=3, dr=3, nominal=3), "incorrect groups")
    result = {}
    for group, pairs in groups.items():
        counts = {}
        for role in ("base", "ramp"):
            counts[role] = dict(passed=sum(r[role]["passed"] for r in pairs),
                                faults=[r["name"] for r in pairs if r[role]["motion"]["fault"]])
        for label, state in (("gained", (False, True)), ("lost", (True, False))):
            counts[label] = [r["name"] for r in pairs
                             if (r["base"]["passed"], r["ramp"]["passed"]) == state]
        counts["new_faults"] = sorted(set(counts["ramp"]["faults"]) - set(counts["base"]["faults"]))
        counts["unchanged_controls"] = sum(r["gate"] is None for r in pairs)
        counts["timeout"] = [r["name"] for r in pairs if r["gate"] and not r["gate"]["received"]]
        result[group] = dict(count=len(pairs), **counts)
    return result


def support(file, case, motion):
    """Report the actual lift separately from opportunity and eventual recovery."""
    with np.load(file, allow_pickle=False) as z:
        info = trace(z, case)
        rows, n = z["rows"], case["n"]
        require(len(rows) == motion["ticks"]+1 and motion["fault"] == str(z["fault"]),
                "wrong end state")
        final = len(rows)==n+221
        held = False
        if final:
            hold, issues = stand_window(rows[n+1:,9].astype(bool), n)
            require(hold["final_hold"]==motion["final_hold"],"different final hold")
            held = not issues and not motion["fault"]
        proposal = info["first_try"]
        step = info["transfer"]
        return dict(first_front_possible=None if proposal is None else proposal["front_possible"],
                    first_opposite_mm=None if proposal is None else proposal["opp_mm"],
                    second=step, pitch20=info["samples"][3]["pitch"],
                    rear_gap=int(motion_rear_gap(rows[n:n+32])), stand100=held, fault=motion["fault"])


def motion_rear_gap(rows):
    lost = (rows[:,12:14] <= 5.).all(1)
    return (np.diff(np.flatnonzero(~np.r_[False,lost,False]))-1).max(initial=0)


def transitions(rows):
    result = {}
    for label, cohort in (("exploration", [r for r in rows if r["exploratory"]]),
                          ("inference", [r for r in rows if not r["exploratory"]])):
        require(len(cohort)==(20 if label=="exploration" else 9), "missing transfer pairs")
        changes = {}
        for field, check in (
                ("front_possible", lambda x:x["first_front_possible"] is True),
                ("front_moved", lambda x:x["second"] is not None and x["second"]["second"].startswith("F")),
                ("stand100", lambda x:x["stand100"]),
                ("no_abort", lambda x:not x["fault"])):
            a = {r["name"] for r in cohort if check(r["base"])}
            b = {r["name"] for r in cohort if check(r["ramp"])}
            changes[field] = dict(before=len(a), after=len(b), gained=sorted(b-a), lost=sorted(a-b))
        result[label] = changes
    return result


def compare(root):
    before = read(checked_path(root, "checks/ramp-29-preflight/checks/preflight.json", PREFLIGHT))
    rows, contacts = [], []
    for job in ("xp09", "xp10"):
        folder = root / job
        cases, sources = by_assembly(root, job)
        data = read(folder / "checks/ramp.json")
        for case, source, row in zip(cases, sources, data, strict=True):
            require(row["name"] == case["name"] and
                    row["exploratory"] == ("explore" in case["robust"]), "wrong exposure")
            checked_path(root, str(source.relative_to(root)), row["base"]["sha256"])
            changed = checked_path(folder, "results/" + case["name"] + ".npz", row["ramp"]["sha256"])
            pair = dict(name=case["name"], exploratory=row["exploratory"],
                        base=support(source,case,row["base"]["motion"]),
                        ramp=support(changed,case,row["ramp"]["motion"]))
            if row["gate"] is None:
                require(pair["base"] == pair["ramp"], "negative control changed")
            contacts.append(pair)
        rows.extend(data)
    summary = summarize(rows, before)
    report = dict(transitions=transitions(contacts), pairs=contacts)
    (root/"checks/ramp-support.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return summary


def write_comparison(root):
    data = compare(root)
    (root / "checks/ramp-pairs.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    write_comparison(root)
