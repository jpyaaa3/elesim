"""Freeze the §5.3 prior-stage replay set before observing stage-two A/B.

Run with the directory containing the v2 jobs and their stage-one-paired-v2.json.
Pin the SHA256 of stdout as retention_sha256 in the admission approval. The
result is a recipe, never proof of a replay. Current stage-two regressions
(including recovered payload failures) remain separate mandatory evidence.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

from .go2_robust_acceptance_registry import (
    SHA256, checked_path, digest, fingerprint, read, require,
)
from ..experiments.go2_robust_factor_design import COMMANDS
from ..support.go2_gen2_criteria import criteria, registered
from ..support.go2_gen2_retention import EXPOSED
from ..support.go2_gen2_screen import ALIGNED_PANELS, DEV_PANELS
from ..support.go2_gen2_stage_two import SEEDS

# Digest of the relative path -> SHA256 map from the audited stage-zero and
# stage-one archive. Covers the score and margin reports as well as the plans.
ARCHIVE = "434b3e316a1fa217227fc755b038ca7737f6aafda8ac3b1b85ae41aab861b62b"
TRIALS = ("support16", "history16", "arm16", *DEV_PANELS)
ACTORS = {kind+str(seed) for kind in ("dr", "nom") for seed in SEEDS}
ROLES = ACTORS | {"base", *("off"+str(seed) for seed in SEEDS)}


@dataclass(frozen=True)
class Previous:
    trial: str
    case: dict
    scores: dict
    stand: dict


def _inventory(root):
    paths = ["stage-one-paired-v2.json"]
    for trial in TRIALS:
        paths.extend([trial+"-credit-v2.json", trial+"/plans/public.json",
                      trial+"/plans/d2.json", f"jobs-{trial}/optimized/work/trials/receipt.json"])
        if trial in DEV_PANELS:
            paths.append(trial+"-stand-margin.json")
    pins = {name: fingerprint(root/name) for name in paths}
    require(digest(pins) == ARCHIVE, "different prior stage archive")
    return pins


def _load(source, trial, weights):
    public = source(trial+"/plans/public.json")
    report = source(trial+"-credit-v2.json")
    plans = source(trial+"/plans/d2.json")
    files = source(f"jobs-{trial}/optimized/work/trials/receipt.json")["files"]
    margins = source(trial+"-stand-margin.json") if trial in DEV_PANELS else {}
    require(report["analysis_only"] is True and report["trial"] == trial
            and report["weights"] == weights, "different actor or trial")
    index = {p["name"]: p for p in plans}
    expected = {role+"-"+c["name"] for c in public for role in ROLES}
    require(len(plans) == len(public)*len(ROLES) and set(index) == expected
            and set(files) == {key+".npz" for key in expected}, "incomplete role coverage")
    records = report["records"]
    groups = {c.get("stratum", c["name"].split("-")[0]) for c in public}
    require(set(records) == groups, "unexpected score groups")
    for group, roles in records.items():
        cases = [c for c in public if c.get("stratum", c["name"].split("-")[0]) == group]
        require(set(roles) == ROLES and all(set(r) == {c["name"] for c in cases}
                                            for r in roles.values()), "incomplete scores")
        for raw in cases:
            case = dict(registered(raw), gen2_terminal="angular135")
            key = case["name"]
            rows = {role: data[key] for role, data in roles.items()}
            for role, row in rows.items():
                name = role+"-"+key
                spec = dict(case, name=name, gen2_screen=role)
                if role != "base":
                    actor = "dr"+role[3:] if role.startswith("off") else role
                    spec["robust"] = dict(mode="gen2", path=index[name]["robust"]["path"],
                                          sha256=weights[actor])
                    if role.startswith("off"):
                        spec["ablate"] = "off"
                require(index[name] == spec and files[name+".npz"] == row["sha256"]
                        and SHA256.fullmatch(row["sha256"]), "receipt or plan mismatch")
                require(row["criteria_version"] == 2 and row["profile"] == criteria(case).name
                        and row["passed"] is (row["status"] == "PASS" and row["reached"]),
                        "different evaluation criteria")
            for attr in ("initial_hash", "environment_hash", "command_hash"):
                require(len({x[attr] for x in rows.values()}) == 1, "unpaired "+attr)
            stand = {str(s): margins[group]["dr"+str(s)]["details"][key]
                     for s in SEEDS} if trial in DEV_PANELS else {}
            yield Previous(trial, case, rows, stand)


def _margin(case, score, detail):
    """Rank by the smallest fractional slack, without compensating across gates."""
    rule = criteria(case)
    hold = score["final_hold"]
    require(score["passed"] is True and score["independent"] and score["solver_free"]
            and score["execution"] == "finished" and not score["fault"] and not score["violations"]
            and score["release"] == case["n"] and score["ticks"] == case["n"]+rule.tail
            and rule.hold <= hold <= rule.tail and score["stable_tick"] == rule.tail-hold+1
            and score["confirmed_tick"] == score["stable_tick"]+4, "invalid previous success")
    windows = score["windows"]
    require(len(windows) == 1+len(case.get("switch", ())) and all(w["ratios"] for w in windows)
            and max(abs(r-100) for w in windows for r in w["ratios"]) == score["tracking_error"],
            "missing or inconsistent tracking window")
    worst = detail["worst_required"]
    require(detail["reserve_ticks"] == hold-rule.hold and detail["first_stand_error"] is None
            and score["ticks"]-rule.hold < worst["tick"] <= score["ticks"],
            "unmatched Stand margin")
    slack = dict(tilt=1-max(score["roll"], score["pitch"])/rule.tilt,
                 tracking=1-score["tracking_error"]/rule.tolerance,
                 hold=(hold-rule.hold)/rule.hold, stand=worst["slack"])
    yaw = [w["mean_abs_yaw"] for w in windows if not w["command"][2]]
    if yaw:
        slack["yaw"] = 1-max(yaw)/.08
    require(all(math.isfinite(x) and x >= -1.e-8 for x in slack.values()), "negative margin")
    return dict(minimum=min(slack.values()), limiting=min(slack, key=slack.get), slack=slack)


def _select(items, audit):
    index = {o.case["name"]: o for o in items}
    require(len(index) == len(items), "duplicate previous scene")
    base = [o for o in items if o.trial == "support16"]
    require(Counter(o.case["key"] for o in base) == Counter({d: 4 for d in COMMANDS}),
            "missing base motions")
    history = {o.case["name"] for o in items if o.trial == "history16"}
    require(history == set(EXPOSED.values()) and index["turn-AQ"].trial == "arm16",
            "missing exposed failures")
    # AQ at 160/230 was already on the public arm panel (go2_gen2_retention).
    history.add("turn-AQ")
    reasons = {o.case["name"]: ["base"] for o in base}
    reasons.update({k: ["history"] for k in history})
    directional = {}
    for split in "AB":
        panel = [o for o in items if o.trial in DEV_PANELS and o.case["split"] == split]
        require(Counter((o.case["key"], o.case["stratum"]) for o in panel)
                == Counter({(d, g): 4 for d in COMMANDS for g in ("axis", "switch")}),
                "incomplete stage-one split")
        directional[split] = {}
        for seed in map(str, SEEDS):
            tag = "dr"+seed
            prior = audit["splits"][split][seed]
            passed = [o for o in panel if o.scores[tag]["passed"]]
            require(prior["total"] == len(panel) and prior["passed"] == len(passed)
                    and len(passed) >= 62, "prior panel score mismatch")
            for label, control in (("base", "base"), ("off", "off"+seed)):
                wins = {o.case["name"] for o in passed if not o.scores[control]["passed"]}
                require(not prior[label]["lost"] and set(prior[label]["recovered"]) == wins
                        and not any(o.scores[control]["passed"] and not o.scores[tag]["passed"]
                                    for o in panel), "lost or unreported recovery")
                for name in wins:
                    reasons.setdefault(name, []).append(f"recovered/{label}/{seed}")
            margins = {o.case["name"]: _margin(o.case, o.scores[tag], o.stand[seed])
                       for o in passed}
            selected = directional[split][seed] = {}
            for d in COMMANDS:
                candidates = [name for name in margins if index[name].case["key"] == d]
                require(len(candidates) >= 7, "insufficient prior successes")
                # Name only breaks exact ties. Every seed and split has its own ranking.
                two = sorted(candidates, key=lambda n: (margins[n]["minimum"], n))[:2]
                selected[d] = {name: margins[name] for name in two}
                for name in two:
                    reasons.setdefault(name, []).append(f"margin/{split}/{seed}")
    by_name = {}
    for name in sorted(reasons):
        o = index[name]
        successes = [str(s) for s in SEEDS if o.scores["dr"+str(s)]["passed"]]
        require(successes and (o.trial in DEV_PANELS or len(successes) == 2), "prior failure")
        by_name[name] = dict(source=o.trial, reasons=reasons[name], previous_success=successes)
    return dict(cases=[index[name].case for name in by_name], by_name=by_name,
                directional=directional)


def plan(root):
    pins = _inventory(root)

    def source(name):
        return read(checked_path(root, name, pins[name]))

    weights = source("support16-credit-v2.json")["weights"]
    require(set(weights) == ACTORS and len(set(weights.values())) == len(ACTORS)
            and all(SHA256.fullmatch(h) for h in weights.values()), "incomplete v3 actors")
    items = []
    for trial in TRIALS:
        require(pins[trial+"/plans/public.json"] == ALIGNED_PANELS[trial]
                and source(trial+"-credit-v2.json")["plan"] == pins[trial+"/plans/d2.json"],
                "different registered plans")
        items.extend(_load(source, trial, weights))
    require(len({r["sha256"] for o in items for r in o.scores.values()}) == len(items)*len(ROLES),
            "reused evidence")
    chosen = _select(items, source("stage-one-paired-v2.json"))
    return dict(stage=2, criteria_version=2, scope="prior_stage_retention", analysis_only=True,
                promote=False, replay_required=True, archive_sha256=ARCHIVE, inputs=pins,
                parents={"prev"+str(s): weights["dr"+str(s)] for s in SEEDS}, **chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(plan(args.root), sort_keys=True, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        print(f"Incomplete prior-stage retention evidence: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
