"""Freeze the stage-three replay recipe from the promoted stage-two field study.

Run from the scoring snapshot with ROOT APPROVAL_SHA256 PROMOTION_SHA256.
ROOT contains the selected seal. Supply the two independently recorded pins from
the selected field admission. This reads only previously exposed evidence.
Pin stdout before a replay. The recipe grants no execution or promotion.
"""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .go2_gen2_screen import STAND, STAND_FILE
from .go2_gen2_stage_two_admission import LABELS, SEEDS, SIZE, _registration
from .go2_gen2_stage_two_review import KEEP, TRIALS, comparisons, qualifies
from .go2_gen2_stand_margin import diagnose, margins
from .go2_robust_acceptance_independent import _stand
from .go2_robust_acceptance_registry import (
    SHA256, checked_path, digest, fingerprint, parse, read, require,
)
from .go2_robust_acceptance_trials import movement
from ..experiments.go2_gen2_restart_clock import restart_clock
from ..support.go2_gen2_criteria import RANDOM, criteria
from ..support.go2_gen2_stage_two_development import COMMANDS, STRATA, scene_id
from ..support.go2_gen2_surface_admission import (
    BUFFER_PREFLIGHT, JOINT_PREFLIGHT, FIELD_BRAKES, FIELD_REGISTRATION, _replacement_registration, _review,
)


def _margin(case, score, rows, ref):
    """Recompute the poorest fractional slack across every scheduled interval."""
    rule = criteria(case)
    n = case["n"]
    require(rule == RANDOM and score["criteria_version"] == 2 and score["profile"] == rule.name
            and score["passed"] is score["reached"] is True and score["status"] == "PASS"
            and score["independent"] and score["solver_free"] and not score["fault"]
            and score["execution"] == "finished" and not score["violations"]
            and score["release"] == n and score["ticks"] == n+rule.tail
            and rows.shape == (n+rule.tail+1, 59) and np.isfinite(rows).all(),
            "incomplete stage-two success")
    ready = _stand(rows, ref)
    require(np.array_equal(ready, rows[:, 9]), "independent Stand mismatch")
    measured, issues = movement(rows, case, ready, rules=rule)
    require(not issues and measured.get("intermediate_stops", []) == score.get("intermediate_stops", [])
            and measured["windows"] == score["windows"]
            and measured["tracking_error"] == score["tracking_error"]
            and [score["roll"], score["pitch"]] == abs(rows[:, 4:6]).max(0).tolist(),
            "inconsistent tracking or restart")
    detail = diagnose(rows, ref, case, score)
    require(detail["first_stand_error"] is None, "final Stand revoked or short")
    slack = dict(tilt=1-max(score["roll"], score["pitch"])/rule.tilt,
                 tracking=1-measured["tracking_error"]/rule.tolerance,
                 hold=detail["reserve_ticks"]/rule.hold, stand=detail["worst_required"]["slack"])
    # A neutral window has no active-axis ratios. Its yaw gate still applies.
    yaw = [w["mean_abs_yaw"] for w in measured["windows"] if not w["command"][2]]
    if yaw:
        slack["yaw"] = 1-max(yaw)/.08
    stops = measured.get("intermediate_stops", [])
    require(len(stops) == int("gen2_restart" in case), "unexpected intermediate stop")
    if stops:
        start, end, _ = restart_clock(case)
        require((stops[0]["release"], stops[0]["restart"]) == (start, end),
                "wrong intermediate Stand interval")
        slack["restart_hold"] = (stops[0]["final_hold"]-rule.hold)/rule.hold
        # Tick end is the last physical observation before the next command.
        required = margins(rows[end-rule.hold+1:end+1], ref)
        slack["restart_stand"] = min(float(a.min()) for a in required.values())
    require(all(isfinite(x) and x >= -1.e-8 for x in slack.values()), "negative motion margin")
    return dict(minimum=min(slack.values()), limiting=min(slack, key=slack.get), slack=slack)


def _lines(folder, report, label):
    filename = label+".jsonl"
    with checked_path(folder, filename, report["evidence"][filename]).open() as stream:
        for line in stream:
            yield parse(line)


def _samples(folder, report, batches):
    """Join the externally pinned scores, registered inputs and paired review."""
    samples = {split: {} for split in ("A", "B", "retention")}
    scenes = _lines(folder, report, "scenes")
    scores = _lines(folder, report, "scores")
    unique = set()
    for trial, cases in batches.items():
        for case in cases:
            key = case["name"]
            split = "retention" if trial in TRIALS else case["split"]
            scene = key if split == "retention" else case["scene"]
            info = next(scenes, None)
            require(info and info["trial"] == trial and info["split"] == split
                    and info["scene"] == scene and info["name"] == key and info["stage"] == 2
                    and info["direction"] == case["key"] and info["release"] == case["n"]
                    and info["stratum"] == case.get("stratum", key.split("-")[0])
                    and info["input_sha256"] == digest(case) and info["weights"] == report["weights"]
                    and set(info["delivery"]) == LABELS and scene not in samples[split],
                    "different registered scene")
            group = {}
            for _ in LABELS:
                row = next(scores, None)
                require(row and all(row[k] == info[k] for k in
                        ("trial", "scene", "split", "name", "direction", "release", "stratum",
                         "transport_sha256")), "unpaired score")
                tag, score = row["role"], row["score"]
                require(tag in LABELS and tag not in group and score["sha256"] not in unique
                        and SHA256.fullmatch(score["sha256"]) and score["criteria_version"] == 2
                        and score["profile"] == criteria(case).name and score["release"] == case["n"]
                        and score["reached"] is info["delivery"][tag]
                        and score["passed"] is (score["status"] == "PASS" and score["reached"])
                        and row["raw"] == f"jobs-{trial}/optimized/work/trials/results/{tag}-{key}.npz",
                        "different trajectory or score")
                unique.add(score["sha256"])
                group[tag] = score
            samples[split][scene] = (case, group)
    require(next(scenes, None) is None and next(scores, None) is None, "extra reviewed evidence")
    pairs = _lines(folder, report, "pairs")
    for split, entries in samples.items():
        for seed in SEEDS:
            summary, records = comparisons(entries, seed, split)
            saved = report["splits"][split][str(seed)]
            require(qualifies(split, summary) and all(saved[k] == v for k, v in summary.items())
                    and all(next(pairs, None) == r for r in records), "inconsistent promoted pairs")
    require(next(pairs, None) is None, "extra reviewed pair")
    return samples


def _select(recipe, samples, measure):
    """Keep the old order, then union recoveries and two weakest per seed/split/key."""
    prior = recipe["cases"]
    names = [c["name"] for c in prior]
    require(len(names) == len(set(names)) == KEEP and set(names) == set(recipe["by_name"])
            and list(samples["retention"]) == names, "incomplete historical retention")
    reasons, source, selected = {}, {}, {}
    index = {}
    for key, (case, scores) in samples["retention"].items():
        old = recipe["by_name"][key]
        reasons[key] = set(old["reasons"]) | {"retained/2"}
        source[key] = old["source"]
        index[key] = (case, scores)
    for split, panel in samples.items():
        if split != "retention":
            require(len(panel) == SIZE and Counter((c["stratum"], c["key"]) for c, _ in panel.values())
                    == Counter({(s, d): 4 for s in STRATA for d in COMMANDS}),
                    "incomplete stage-two split")
            selected[split] = {}
            for case, scores in panel.values():
                key = case["name"]
                require(case["split"] == split and key not in index, "duplicate or misplaced case")
                index[key] = (case, scores)
                source[key] = "stage2/"+split
        for seed in map(str, SEEDS):
            margins_by_key = {}
            for case, scores in panel.values():
                key = case["name"]
                dr = scores["dr"+seed]
                for control in ("base", "off"+seed, "prev"+seed):
                    other = scores[control]["passed"]
                    require(dr["passed"] or (not other and split != "retention"), "lost prior success")
                    if dr["passed"] and not other:
                        reasons.setdefault(key, set()).add(f"recovered/2/{control}/{seed}")
                if dr["passed"] and split != "retention":
                    margins_by_key[key] = measure(case, "dr"+seed, dr)
            if split != "retention":
                chosen = selected[split][seed] = {}
                for d in COMMANDS:
                    candidates = [k for k in margins_by_key if index[k][0]["key"] == d]
                    require(len(candidates) >= 11, "insufficient directional successes")
                    weakest = sorted(candidates, key=lambda k: (margins_by_key[k]["minimum"], k))[:2]
                    chosen[d] = {k: margins_by_key[k] for k in weakest}
                    for key in weakest:
                        reasons.setdefault(key, set()).add(f"margin/2/{split}/{seed}")
    names.extend(sorted(set(reasons)-set(names)))
    by_name = {}
    for name in names:
        case, scores = index[name]
        passed = [str(s) for s in SEEDS if scores["dr"+str(s)]["passed"]]
        by_name[name] = dict(source=source[name], reasons=sorted(reasons[name]),
                             previous_success=passed, scene=scene_id(case))
    return dict(cases=[index[k][0] for k in names], directional=selected, by_name=by_name)


SEALS = {"field248": "v2-seal254", "field370": "v2-seal374", "field413": "v2-seal417"}


def plan(root: Path, approval_sha256: str, promotion_sha256: str, *, study="field248") -> dict:
    require(study in SEALS, "unknown retention study")
    field = root.with_name("go2-gen2-v2-"+study)
    seal = root/SEALS[study]
    require(not field.is_symlink(), "indirect field study")
    report = read(checked_path(seal, "completed/promotion.json", promotion_sha256))
    require(report["approval_sha256"] == approval_sha256 and report["promote"] is True,
            "unapproved field study")
    approval, pin = _review(field, field/"select", seal, approval_sha256)
    if study == "field413":
        registration = _replacement_registration(root, "v2-bank415", JOINT_PREFLIGHT)
        screens = {"joint413arm"}
    elif study == "field370":
        registration = _replacement_registration(root, "v2-bank372", BUFFER_PREFLIGHT)
        screens = {"buffer370arm"}
    else:
        registration = FIELD_REGISTRATION
        screens = {"first248arm", "smooth248arm"}
    require(pin == promotion_sha256 and approval["registration_sha256"] == registration
            and approval["screen"] in screens, "different field promotion")
    brake = FIELD_BRAKES[approval["screen"][:-3]]
    identity = read(checked_path(root, brake.identity, brake.identity_sha256))
    require(all(approval[k] == identity[k] for k in ("gpu_uuid", "screen_bundle", "weights")),
            "different field candidate")
    recipe = read(checked_path(field/"select", "retention.json", approval["retention_sha256"]))
    require(recipe["stage"] == recipe["criteria_version"] == 2 and recipe["replay_required"] is True
            and recipe["parents"] == {"prev"+str(s): approval["weights"]["prev"+str(s)]
                                      for s in SEEDS}, "different prior recipe")
    batches = _registration(field, approval)
    origin = {c["scene"]: t for t, cs in batches.items() for c in cs}
    require(not any(scene_id(c) in origin for c in recipe["cases"]), "reused historical case")
    for i, name in enumerate(TRIALS):
        batches[name] = recipe["cases"][8*i:8*i+8]
    samples = _samples(seal/"completed", report, batches)
    require(fingerprint(STAND_FILE) == STAND, "different Stand reference")
    with np.load(STAND_FILE, allow_pickle=False) as data:
        ref = dict(data)

    def measure(case, tag, score):
        trial = origin[case["scene"]]
        name = tag+"-"+case["name"]
        raw = f"jobs-{trial}/optimized/work/trials/results/{name}.npz"
        with np.load(checked_path(field, raw, score["sha256"]), allow_pickle=False) as data:
            actual = parse(str(data["case"]))
            require(actual["name"] == name and actual["scene"] == case["scene"]
                    and str(data["rl_checkpoint"]) == approval["weights"][tag],
                    "different stage-two trajectory")
            return _margin(case, score, data["rows"], ref)

    return dict(stage=3, criteria_version=2, scope="prior_stage_retention", analysis_only=True,
                promote=False, replay_required=True, approval_sha256=approval_sha256,
                promotion_sha256=pin, prior_retention_sha256=approval["retention_sha256"],
                registration_sha256=registration, evidence=report["evidence"], stand_sha256=STAND,
                parents={"prev"+str(s): approval["weights"]["dr"+str(s)] for s in SEEDS},
                **_select(recipe, samples, measure))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("approval_sha256")
    cli.add_argument("promotion_sha256")
    cli.add_argument("--study", choices=tuple(SEALS), default="field248")
    print(json.dumps(plan(**vars(cli.parse_args())), sort_keys=True, allow_nan=False))
