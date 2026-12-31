"""Count measured motor decisions in each of the 36 × 4 registered cells.

Use summarize(plan, varied_audit.one(folder, plan)) for an already checked run.
The command line accepts an external registration and performs the replay.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from . import go2_robust_varied_audit as audit
from .go2_robust_acceptance_registry import digest, read, require
from ..experiments import go2_robust_context as context


_COMMANDS = (("WQ", "WE"), ("SQ", "SE"), ("AQ", "DE"), ("DQ", "AE"))
_DOMAIN = (1, 2, 6, 7)
_REASONS = {"decision_unreached", "no_motor_effect", "budget_cut", "missing_mate"}


def cell(case):
    """Derive the intended head even if the decision was never reached."""
    spec = case["robust"]
    geometry = next((i for i, commands in enumerate(_COMMANDS) if case["key"] in commands), None)
    require(geometry is not None, "unregistered compound command")
    channel = spec["explore"]
    # The placement number is a feature of one shared head. Steering and
    # translation select separate parameters on a second support transfer.
    if channel in (1, 2) and spec["occurrence"]:
        channel += 6
    return 9*geometry + channel, case["family"]


def _grid(plan):
    expected = {(h, f) for h in range(36) for f in _DOMAIN}
    grid = {False: {}, True: {}}
    require(len(plan) == 4*len(expected) and len({c["name"] for c in plan}) == len(plan),
            "wrong number of crossed cases")
    for a, b in zip(plan[::2], plan[1::2], strict=True):
        spec = a["robust"]
        context._validate(spec)
        require(spec["sign"] == 1 and b["robust"]["sign"] == -1
                and context._common(a) == context._common(b), "wrong training pair")
        slots = grid[a["train_reserve"]]
        key = cell(a)
        require(key not in slots and key in expected, "missing or duplicate head and family")
        slots[key] = (a, b)
    require(all(set(slots) == expected for slots in grid.values()), "incomplete crossed plan")
    return grid


def _records(plan, measures):
    """Reproduce the budget cut so a missing primary cannot disappear."""
    by_name = {}
    for block in (0, 1):
        cases = [c for c in plan if c["train_block"] == block]
        remaining = cases[0]["train_budget"]
        for source in cases:
            if not remaining:
                break
            require(len(by_name) < len(measures), "absent trial")
            row = measures[len(by_name)]
            n = row["steps"]
            full = source["n"]+220
            limit = min(remaining, full)
            require(row["case"] == source["name"] and row["registration_sha256"] == digest(source)
                    and row["block"] == block and row["reserve"] is source["train_reserve"]
                    and row["command"] == source["key"] and row["family"] == source["family"]
                    and row["suite"] == source["suite"]
                    and row["target"] == context.target_name(source["robust"]),
                    "trial differs from registration")
            require(0 < n <= limit and (row["fault"] or n == limit)
                    and row["budget_cut"] is (not row["fault"] and n < full),
                    "wrong duration or truncation")
            reason = row["discard_reason"]
            require(reason in _REASONS | {""} and row["used"] is (not reason)
                    and (row["motor"] is not None) == row["used"], "unexplained motor credit")
            if "chosen" in row:
                tick = row["chosen"]
                require((row["head"], row["family"]) == cell(source)
                        and 0 <= tick < n and tick % 2 == 0 and reason != "decision_unreached"
                        and (row["budget_cut"] == (reason == "budget_cut")),
                        "wrong observed head or decision time")
            else:
                require(reason == "decision_unreached", "no decision for credited action")
            by_name[row["case"]] = row
            remaining -= n
        require(not remaining, "unspent steps")
    require(len(by_name) == len(measures), "unexpected trial")
    return by_name


def _pair(cases, records):
    a, b = cases
    rows = [records[c["name"]] for c in (a, b) if c["name"] in records]
    if not rows:
        require(a["train_reserve"], "missing primary")
        return None
    used = rows[0]["used"]
    require(all(row["used"] == used for row in rows), "partially credited pair")
    reached = len(rows) == 2 and all("chosen" in r for r in rows)
    motor = rows[0]["motor"]
    if used:
        require(reached and rows[0]["chosen"] == rows[1]["chosen"]
                and rows[0]["phase"] == rows[1]["phase"] and motor == rows[1]["motor"]
                and rows[0]["chosen"] <= motor < min(r["steps"] for r in rows),
                "wrong first motor change")
    # Report the trial that lost its mate separately from the reason its
    # partner failed. Never claim a motor effect for an unmatched request.
    return dict(slot=a["train_slot"], command=a["key"], target=context.target_name(a["robust"]),
                delay=a["delay"], reached=reached, used=used, motor=motor,
                lag_ticks=motor-rows[0]["chosen"] if used else None,
                trials=[dict(case=r["case"], chosen=r.get("chosen"), phase=r.get("phase"),
                             discard_reason=r["discard_reason"], fault=r["fault"],
                             budget_cut=r["budget_cut"], issues=r["issues"]) for r in rows])


def summarize(expected_plan, audit_result):
    """Summarize a completed two-block replay. Coverage is not an acceptance score."""
    role, report, measures, _ = audit_result
    grid = _grid(expected_plan)
    branch = ("dr-" if report.randomized else "nominal-")+str(report.seed)
    require(role == branch and all(c["branch"] == role for c in expected_plan)
            and report.updates == 2 and report.steps == sum(m["steps"] for m in measures),
            "wrong branch or update count")
    records = _records(expected_plan, measures)
    cells, pairs, missing = [], [], []
    for key in sorted(grid[False]):
        h, f = key
        primary = _pair(grid[False][key], records)
        reserve = _pair(grid[True][key], records)
        attempted = [primary] if reserve is None else [primary, reserve]
        pairs.extend(attempted)
        used = [p for p in attempted if p["used"]]
        reasons = sorted({t["discard_reason"] for p in attempted for t in p["trials"]
                          if t["discard_reason"]})
        if not used:
            missing.append(dict(head=h, family=f, reasons=reasons))
        cells.append(dict(head=h, geometry=context.FAMILIES[h//9], decision=context.DECISIONS[h%9],
                          family=f, used_pairs=len(used), primary=primary, reserve=reserve,
                          used_without_physical_issue=any(
                              all(not t["issues"] for t in p["trials"]) for p in used)))
    discarded = Counter(m["discard_reason"] for m in measures if not m["used"])
    issues = Counter(issue for m in measures for _, issue in m["issues"])
    used_pairs = sum(p["used"] for p in pairs)
    require(report.valid == used_pairs*2 and report.discarded == sum(discarded.values())
            and sorted(discarded) == sorted(report.discard_reasons), "wrong credit totals")
    primary_used = sum(c["primary"]["used"] for c in cells)
    used_cells = len(cells)-len(missing)
    return dict(role=role, plan_digest=digest(expected_plan), actor=report.actor,
                randomized=report.randomized, steps=report.steps,
                scheduled_cells=len(cells), primary_used=primary_used,
                recovered_by_reserve=used_cells-primary_used,
                attempted_trials=len(measures), attempted_pairs=len(pairs),
                complete_pairs=sum(len(p["trials"]) == 2 for p in pairs),
                reached_pairs=sum(p["reached"] for p in pairs),
                used_pairs=used_pairs, used_cells=used_cells,
                used_cells_without_physical_issue=sum(c["used_without_physical_issue"] for c in cells),
                discarded_trials=dict(sorted(discarded.items())), issues=dict(sorted(issues.items())),
                missing=missing, cells=cells)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("registration", type=Path)
    args = parser.parse_args()
    plan = read(args.registration)
    print(json.dumps(summarize(plan, audit.one(args.folder, plan)), indent=2, allow_nan=False))
