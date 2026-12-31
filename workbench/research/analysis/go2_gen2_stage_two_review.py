"""Regrade the two stage-two streams and publish paired evidence.

The result covers curriculum stage two only. Physical adjudication belongs to
the registered admission and replay modules in the selected worker snapshot.
A stopped or missing stream cannot authorize the next stage.
"""
from collections import Counter
from math import isfinite
from pathlib import Path
import argparse
import json

from .go2_gen2_credit import stats
from .go2_gen2_panels import COMMANDS, STRATA
from .go2_gen2_stage_two_admission import LABELS, SEEDS, SIZE, audit, _registration
from .go2_gen2_stage_two_candidate import evaluate
from .go2_gen2_stage_two_replay import TRIALS, decision, SIZE as KEEP
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..support.go2_gen2_criteria import FLAT, RANDOM

METRICS = ("tracking_error", "unloaded_ms", "stable_tick", "brake_peak_mm",
           "brake_net_deg", "brake_slip_mm")
PHASES = ("walk", "decel", "landing")


def _witness(candidate, off):
    """A changed motor target alone does not demonstrate a physical effect."""
    effect = candidate["effect"]
    if not (effect["applied"] and effect["next_tick"]):
        return None
    tick = effect["first_write"]
    request = effect["first_request"]
    require(type(tick) is int and type(request) is int and 0 <= request <= tick
            and effect["first_response"] == tick+1 <= min(candidate["ticks"], off["ticks"])
            and isfinite(effect["max_write_delta"]) and effect["max_write_delta"] > 0,
            "inconsistent motor chronology")
    if not candidate["passed"]:
        return None
    active = candidate["authority"]
    require(set(active) == set(PHASES)
            and sum(active[p]["ticks"] for p in PHASES) == candidate["ticks"]
            and all(0 <= m["active"] <= m["ticks"] for m in active.values()),
            "incomplete phase evidence")
    if off["execution"] == "finished":
        require(set(off["authority"]) == set(PHASES)
                and all(not m["active"] for m in off["authority"].values()), "active OFF")
    if not any(active[p]["active"] for p in PHASES):
        return None
    return dict(effect=effect, authority=active)


def _delta(x, y):
    if not (x["passed"] and y["passed"]):
        return None
    for row in (x, y):
        tail = row["ticks"] - row["release"]
        rule = {"flat": FLAT, "random": RANDOM}[row["profile"]]
        require(tail == rule.tail and rule.hold <= row["final_hold"] <= tail
                and row["stable_tick"] == tail-row["final_hold"]+1
                and all(isfinite(row[m]) for m in METRICS), "inconsistent common success")
    return {m: x[m]-y[m] for m in METRICS}


def _counts(entries, field, choices):
    attempted = Counter(c[field] for c, _ in entries)
    passed = Counter(c[field] for c, x in entries if x["passed"])
    require(set(attempted) <= set(choices), "unknown grouping key")
    return {k: dict(passed=passed[k], executed=attempted[k]) for k in choices}


def comparisons(samples, seed, split):
    """Pair by physical case, keeping every failure and every common success."""
    dr, off = "dr"+str(seed), "off"+str(seed)
    roles = ("base", off, "prev"+str(seed), "nom"+str(seed))
    series = {r: {} for r in (dr, *roles)}
    pairs, witnesses, entries = [], [], []
    for scene, (case, group) in samples.items():
        require(set(group) == LABELS and all(len({x[k] for x in group.values()}) == 1
                for k in ("initial_hash", "command_hash", "environment_hash")), "unpaired case")
        for tag, rows in series.items():
            rows[scene] = group[tag]
        x = group[dr]
        entries.append((case, x))
        proof = _witness(x, group[off])
        if proof:
            witnesses.append(dict(scene=scene, **proof))
        for tag in roles:
            y = group[tag]
            pairs.append(dict(scene=scene, split=split, seed=seed, control=tag, name=case["name"],
                              candidate_success=x["passed"], control_success=y["passed"],
                              candidate_sha256=x["sha256"], control_sha256=y["sha256"],
                              candidate_minus_control=_delta(x, y)))
    controls = {r: stats(series[dr], series[r]) for r in roles}
    passed = sum(x["passed"] for _, x in entries)
    for rec in controls.values():
        rec["both_failed"] = len(samples)-passed-len(rec["lost"])
    summary = dict(executed=len(samples), passed=passed, comparisons=controls,
                   direction=_counts(entries, "key", COMMANDS),
                   responded=len(witnesses), witness=witnesses[0] if witnesses else None,
                   lost=sorted({k for tag in roles[:3] for k in controls[tag]["lost"]}))
    if split in ("A", "B"):
        summary["stratum"] = _counts(entries, "stratum", STRATA[2])
    return summary, pairs


def qualifies(split, row):
    if split == "retention":
        return row["passed"] == row["executed"] == KEEP and not row["lost"]
    require(split in ("A", "B") and set(row["direction"]) == set(COMMANDS)
            and set(row["stratum"]) == set(STRATA[2]), "unknown split or missing coverage")
    return (row["executed"] == SIZE and row["passed"] >= 93 and row["responded"] > 0
            and not row["lost"] and all(c["executed"] == 12 and c["passed"] >= 11
                                       for c in row["direction"].values())
            and all(c["executed"] == 32 and c["passed"] >= 31
                    for c in row["stratum"].values()))


def _prefix(location, kind, ordered):
    base = [location/f"{kind}-{i:02d}.json" for i in range(len(ordered)+1)]
    present = sorted(location.glob(kind+"-*.json"))
    require(present and present == base[:len(present)], "missing or noncontiguous "+kind)
    last = read(present[-1])
    done = tuple(ordered)[:len(present)-1]
    require(set(last["inputs"]) == set(done), "inconsistent evidence prefix")
    return done, last


def _verify(location, pin):
    root = location.parent
    selection = checked_path(location, "approval.json", pin)
    approval = read(selection)
    prefix = approval["screen"][:-3]
    public = evaluate(root, prefix, approval["gpu_uuid"], approval["registration_sha256"])
    recipe = approval["retention_sha256"]
    require(public["eligible"] and approval == dict(public, retention_sha256=recipe),
            "different public screen")
    registered = _registration(root, approval)
    trials, dev = _prefix(location, "development", registered)
    kept, replay = _prefix(location, "retention", TRIALS)
    require(digest(audit(root, selection, pin, trials)) == digest(dev),
            "different development decision")
    require(digest(decision(root, selection, pin, location/"retention.json", recipe, kept))
            == digest(replay), "different retention decision")
    final = read(location/"result.json")
    complete = dev["paired_motion"] and replay["retained"]
    require(final["approval"] == pin and final["promote"] is False
            and final["paired_and_retained"] is complete
            and len(final["streams"]) == 2 and set(final["streams"]) <= {0, 3}
            and (complete or dev["stop"] or replay["stop"])
            and (final["streams"] == [0, 0]) == complete, "unexplained stream result")
    return approval, registered, dev, replay


def review(location, pin, dest):
    root = location.parent
    approval, registered, dev, replay = _verify(location, pin)
    splits = {s: {} for s in ("A", "B", "retention")}
    rows, scenes, pairs = [], [], []
    unique = set()
    for stream in (dev, replay):
        for name, sha in stream["inputs"].items():
            job = "jobs-"+name
            table = read(checked_path(root, job+"/transport.json", sha))
            if stream is dev:
                cases = registered[name]
                split = cases[0]["split"]
            else:
                cases = read(root/name/"plans/public.json")
                split = "retention"
            for case in cases:
                key = case["name"]
                scene = case["scene"] if stream is dev else key
                group = case.get("stratum", key.split("-")[0])
                scores = {r: x[key] for r, x in table["records"][group].items()}
                require(scene not in splits[split], "duplicate physical case")
                splits[split][scene] = (case, scores)
                info = dict(trial=name, split=split, name=key, scene=scene, direction=case["key"],
                            release=case["n"], stratum=group, transport_sha256=sha)
                scenes.append(dict(info, input_sha256=digest(case), plan=table["plan"],
                                   weights=table["weights"], stage=2,
                                   targets=case.get("gen2_carry", {}).get("expected"),
                                   delivery={t: r["reached"] for t, r in scores.items()}))
                for tag, score in scores.items():
                    require(score["sha256"] not in unique, "reused trajectory")
                    unique.add(score["sha256"])
                    path = f"{job}/optimized/work/trials/results/{tag}-{key}.npz"
                    rows.append(dict(info, role=tag, raw=path, score=score))
    ok = dev["paired_motion"] and replay["retained"]
    summary = {}
    for split, group in splits.items():
        reports = {}
        for seed in SEEDS:
            report, records = comparisons(group, seed, split)
            saved = (replay if split == "retention" else dev["splits"][split])["seeds"][str(seed)]
            require(report["passed"] == saved["passed"], "different success count")
            report["unsafe"] = saved["unsafe"]
            report["failed"] = saved.get("failed", saved["lost"])
            report["required"] = KEEP if split == "retention" else SIZE
            report["missing"] = report["required"]-report["executed"]
            report["passes"] = qualifies(split, report) and not saved["reject"]
            ok &= report["passes"]
            reports[str(seed)] = report
            pairs.extend(records)
        summary[split] = reports
    dest.mkdir()
    pins = {}
    for label, records in (("scenes", scenes), ("scores", rows), ("pairs", pairs)):
        path = dest/(label+".jsonl")
        with path.open("x") as f:
            for item in records:
                print(json.dumps(item, sort_keys=True, allow_nan=False), file=f)
        pins[path.name] = fingerprint(path)
    report = dict(stage=2, criteria_version=2, approval_sha256=pin, bundle=approval["screen_bundle"],
                  weights=approval["weights"], gpu_uuid=approval["gpu_uuid"], evidence=pins,
                  subtests=approval["decisions"], splits=summary, promote=ok,
                  next_action="stage_3" if ok else "diagnose", final_accepted=False)
    with (dest/"promotion.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("location", type=Path)
    cli.add_argument("approval_sha256")
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    result = review(args.location.resolve(), args.approval_sha256, args.dest)
    return 0 if result["promote"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
