"""Stage-three §5.3 retention. The caller authenticates the keep278 recipe,
role receipts and independent v2 rescoring (including every physical Stand tick).
Inputs are pre-role cases and compare() rows, indexed by case name then role.
"""
from math import isfinite

from .go2_compound_score import commanded
from .go2_gen2_credit import stats
from .go2_gen2_stage_two_admission import LABELS, SEEDS, _delivery
from .go2_gen2_stage_two_review import KEEP, METRICS
from .go2_robust_acceptance_registry import SHA256, require
from .go2_robust_acceptance_trials import check_condition
from ..experiments.go2_gen2_restart_clock import restart_clock
from ..support.go2_gen2_criteria import FLAT, RANDOM, criteria
from ..support.go2_gen2_stage_two_development import COMMANDS, STRATA, scene_id


def _inventory(recipe):
    cases, info, panels = recipe["cases"], recipe["by_name"], recipe["directional"]
    index = {c["name"]: c for c in cases}
    seeds = {str(s) for s in SEEDS}
    require(recipe["stage"] == 3 and recipe["criteria_version"] == 2
            and recipe["scope"] == "prior_stage_retention" and recipe["analysis_only"] is True
            and recipe["replay_required"] is True and recipe["promote"] is False
            and len(index) == len(cases) and index.keys() == info.keys()
            and set(panels) == {"A", "B"}, "incomplete retention inventory")
    seen = set()
    for i, (name, c) in enumerate(index.items()):
        item = info[name]
        old = item["previous_success"]
        rules = FLAT if i < KEEP else RANDOM
        require(c["key"] in COMMANDS and criteria(c) == rules and c["tail"] == rules.tail
                and item["scene"] == scene_id(c) and item["scene"] not in seen
                and old and set(old) <= seeds and len(old) == len(set(old)),
                "wrong retention profile, scene or previous successes")
        seen.add(item["scene"])
        if i < KEEP:
            require("retained/2" in item["reasons"] and set(old) == seeds,
                    "missing historical success")
        else:
            require(c["split"] in panels and c["stratum"] in STRATA
                    and item["source"] == "stage2/"+c["split"] and c["scene"] == item["scene"],
                    "changed stage-two source")
            allowed = {f"recovered/2/{role}/{s}" for s in old
                       for role in ("base", "off"+s, "prev"+s)}
            allowed.update(f"margin/2/{c['split']}/{s}" for s in old
                           if name in panels[c["split"]][s][c["key"]])
            require(item["reasons"] and set(item["reasons"]) <= allowed, "lost recovery obligation")
    for split, panel in panels.items():
        require(set(panel) == seeds, "missing previous actor")
        for seed, directions in panel.items():
            require(set(directions) == set(COMMANDS), "missing direction")
            for key, names in directions.items():
                require(len(names) == 2 and all(index[n]["key"] == key and index[n]["split"] == split
                        and f"margin/2/{split}/{seed}" in info[n]["reasons"]
                        and seed in info[n]["previous_success"] for n in names),
                        "missing weakest directional successes")
    return index


def _stand(row, tail, hold):
    run, stable = row["final_hold"], row["stable_tick"]
    require(type(run) is int and 0 <= run <= tail
            and stable == (tail-run+1 if run else None), "different Stand clock")
    return (run >= hold and row["confirmed_tick"] == stable+4
            and 1 <= row["first_stand"] <= stable)


def _windows(case, row, commands, rules):
    ends = [tick for tick, _ in case.get("switch", ())] + [case["n"]]
    windows = [(end-50, end) for end in ends] if len(ends) > 1 else [(150, 350)]
    observed = row["windows"]
    require([(w["start"], w["end"]) for w in observed]
            == [(a, b) for a, b in windows if b <= row["ticks"]], "incomplete tracking clock")
    errors, violations = [], []
    for w in observed:
        cmd, ratios = w["command"], w["ratios"]
        require(cmd == commands[w["start"]].tolist() and len(ratios) == sum(v != 0 for v in cmd)
                and all(isfinite(v) for v in ratios) and isfinite(w["mean_abs_yaw"])
                and w["mean_abs_yaw"] >= 0, "missing tracking axis")
        errors.extend(abs(r-100) for r in ratios)
        if any(abs(r-100) > rules.tolerance+1.e-8 for r in ratios):
            violations.append((w["end"], "tracking"))
        if not cmd[2] and w["mean_abs_yaw"] > .08+1.e-10:
            violations.append((w["end"], "yaw_leak"))
    require(row["tracking_error"] == max(errors, default=None), "different tracking error")
    require(violations == sorted((t, v) for t, v in row["violations"] if v in ("tracking", "yaw_leak")),
            "different tracking violations")


def _motion(case, row, rules, commands):
    n, k, fault = case["n"], row["ticks"], row["fault"]
    require(row["release"] == n and type(k) is int and 0 <= k <= n+rules.tail
            and (fault or k == n+rules.tail)
            and row["execution"] == ("aborted" if fault else "finished")
            and row["profile"] == rules.name and row["criteria_version"] == 2
            and row["independent"] is row["solver_free"] is True
            and all(isfinite(row[m]) and row[m] >= 0 for m in ("roll", "pitch")),
            "incomplete physics or wrong criteria")
    issues = [tuple(v) for v in row["violations"]]
    require(all(type(t) is int and 0 <= t <= k and why for t, why in issues)
            and (not fault or (k, fault) in issues)
            and (k == n+rules.tail or (k, "early_termination") in issues)
            and (row["first_violation"], row["reason"]) == min(issues, default=(None, ""))
            and row["status"] == ("FAIL" if issues else "PASS")
            and row["passed"] is (not issues and row["reached"]), "inconsistent motion score")
    transport = row["transport"]
    if rules == FLAT:
        require(row["reached"] is transport["bounded"] is True
                and transport["support"]["readback_confirmed"] is True, "missing static support")
    else:
        _delivery(case, row)
    live = min(n, k)
    minimum = live
    stops = row.get("intermediate_stops", [])
    stand = k == n+rules.tail and _stand(row, rules.tail, rules.hold)
    if "gen2_restart" in case:
        a, b, _ = restart_clock(case)
        require(len(stops) == int(k >= b), "missing scheduled Stand")
        if stops:
            require((stops[0]["release"], stops[0]["restart"]) == (a, b), "wrong restart clock")
            stand = _stand(stops[0], b-a, rules.hold) and stand
        live -= max(0, min(k, b)-a)
        # Only the restart dispatcher can retain braking ownership after a request.
        minimum = a if k > b and not row["reached"] else live
    else:
        require(not stops, "unexpected intermediate Stand")
    tracker = transport["tracking"]
    require(type(tracker["ticks"]) is int and minimum <= tracker["ticks"] <= live
            and 0 <= tracker["maximum_error"] <= 2.e-7
            and "trim" in transport and (fault or "damping" in transport),
            "incomplete transport clock")
    _windows(case, row, commands, rules)
    safe = (not fault and stand and max(row["roll"], row["pitch"]) <= rules.tilt
            and all(why in ("tracking", "yaw_leak") for _, why in issues))
    require(issues or safe, "unsubstantiated motion success")
    require(not row["passed"] or all(isfinite(row[m]) for m in METRICS), "missing paired metric")
    return safe and row["reached"], stand


def _validate(index, scores):
    require(scores.keys() <= index.keys(), "unregistered replay")
    unsafe = {s: [] for s in map(str, SEEDS)}
    stand_failed = {s: [] for s in unsafe}
    unique = set()
    for name, c in index.items():
        if name not in scores:
            continue
        rows = scores[name]
        require(rows.keys() == LABELS, "incomplete replay roles")
        rules = criteria(c)
        commands = commanded(c, c["n"])
        pins = check_condition(c, c, tail=rules.tail)
        initial = rows["base"]["initial_hash"]
        for role, x in rows.items():
            require(SHA256.fullmatch(x["sha256"]) and x["sha256"] not in unique
                    and SHA256.fullmatch(initial) and x["initial_hash"] == initial
                    and (x["command_hash"], x["environment_hash"]) == pins,
                    "unpaired or reused replay")
            unique.add(x["sha256"])
            safe, stand = _motion(c, x, rules, commands)
            if role.startswith("dr"):
                if not safe:
                    unsafe[role[2:]].append(name)
                if not stand:
                    stand_failed[role[2:]].append(name)
    return unsafe, stand_failed


def summarize(recipe, scores):
    """Distinguish a missing case, invalid evidence and a measured rejection.

    Plant-specific batches need not follow recipe order. Even a sound subset
    can disqualify a candidate. No subset can certify completed retention.
    """
    try:
        index = _inventory(recipe)
        unsafe, stand_failed = _validate(index, scores)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("malformed retention evidence") from error
    names = [name for name in index if name in scores]
    seeds = {}
    for seed in map(str, SEEDS):
        dr = {name: scores[name]["dr"+seed] for name in names}
        controls = ("base", "prev"+seed, "off"+seed, "nom"+seed)
        comparisons = {tag: stats(dr, {n: scores[n][tag] for n in names}) for tag in controls}
        previous = {n for n in index if seed in recipe["by_name"][n]["previous_success"]}
        failed = {n: dict(reason=x["reason"] or "missing exposure", tick=x["first_violation"])
                  for n, x in dr.items() if not x["passed"]}
        # A changed controller can also make the current replay of v9 regress.
        # Its saved successes remain mandatory even if every control now fails.
        historical = sorted(previous.intersection(failed))
        required = previous.union(*(comparisons[tag]["lost"] for tag in controls[:3]))
        lost = {n: entry for n, entry in failed.items() if n in required}
        seeds[seed] = dict(passed=len(names)-len(failed), failed=failed, unsafe=unsafe[seed],
                           safe_and_stand=len(names)-len(unsafe[seed]), stand_failed=stand_failed[seed],
                           previous_required=len(previous), historical_lost=historical,
                           lost=lost, comparisons=comparisons, reject=bool(unsafe[seed] or lost))
    stop = any(s["reject"] for s in seeds.values())
    missing = len(index)-len(names)
    return dict(stage=3, criteria_version=2, split="retention", executed=len(names),
                total=len(index), missing=missing, physical_runs=len(names)*len(LABELS),
                seeds=seeds, stop=stop, retained=not missing and not stop,
                analysis_only=True, promote=False, final_accepted=False)
