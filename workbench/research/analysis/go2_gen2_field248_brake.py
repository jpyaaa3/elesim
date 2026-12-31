"""Recheck the stopped field248 load prefix and a public brake recovery.

Run ROOT alone to audit the original 32 cases. Supply --half KIT/decision.json
for the matched/adjacent screen. Add --low and --high for the two full-load
retests (A0+A1 and A2+A3). All report paths are relative to ROOT. Each kit
uses the two-job decision.json and review.ok format from the brake studies.
--raw requires all nine traces per case. This never opens another A/B batch.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

from . import go2_gen2_brake_pairs as pairs
from .go2_robust_acceptance_registry import checked_path, digest, fingerprint, read, require
from ..support.go2_gen2_load_recovery import FIELD248_FAILURE, FIELD248_PANELS, build
from ..support.go2_gen2_stage_two_development import _serialize


PREFIX = "95a252ca188ccd054d60c0bd67ccfa256491bbffd6919547bb2f13dff8362f22"
# Bind the original public bytes and manifests independently of the verdict.
INVENTORY = "6076744620e0ed968d8edca07a9a237f52ef1e1d3e71a5f3159e086e8161397e"
TRIALS = tuple(f"dev2Aload{i}" for i in range(4))


def _originals(root, raw):
    decision = read(checked_path(root, "select/development-04.json", PREFIX))
    require(decision["stop"] is True and decision["promote"] is False
            and decision["stage"] == decision["criteria_version"] == 2
            and decision["next_trial"] is None and tuple(decision["inputs"]) == TRIALS
            and decision["splits"]["A"]["executed"] == 32
            and decision["splits"]["B"]["executed"] == 0, "wrong field248 prefix")
    approval = root/"select/approval.json"
    if approval.exists() or approval.is_symlink():
        checked_path(root, "select/approval.json", decision["approval_sha256"])
    pins = {trial: dict(public=fingerprint(root/trial/"plans/public.json"),
                        manifest=fingerprint(root/("jobs-"+trial)/"optimized/manifest.json"))
            for trial in TRIALS}
    require(digest(pins) == INVENTORY, "original field248 inventory changed")
    originals = []
    for start in (0, 2):
        inputs = {t: decision["inputs"][t] for t in TRIALS[start:start+2]}
        arm = pairs._read_arm(root, decision, inputs, {}, PREFIX, single=False,
                              raw=raw, select=None if raw else ())
        require(arm.gpu == decision["gpu_uuid"], "changed source GPU")
        for trial in inputs:
            source = arm.sources["inputs"][trial]
            checked_path(root, trial+"/plans/public.json", pins[trial]["public"])
            require(source["manifest"] == pins[trial]["manifest"], "different manifest")
        originals.append(arm)
    low, high = originals
    require((low.plant, low.brake) == (high.plant, high.brake), "mixed baseline")
    records = {**low.samples, **high.samples}
    require(len(records) == len({c["scene"] for c, _ in records.values()}) == 32,
            "duplicate original case")
    for tag in pairs.LABELS:
        failed = [key for key, (_, group) in records.items() if not group[tag]["passed"]]
        require(failed == [FIELD248_FAILURE], "different shared failure")
    for seed in map(str, pairs.SEEDS):
        row = records[FIELD248_FAILURE][1]["dr"+seed]
        summary = decision["splits"]["A"]["seeds"][seed]
        require(summary["passed"] == 31 and summary["failed"] == [
            dict(name=FIELD248_FAILURE, tick=row["first_violation"], reason=row["reason"])],
            "different failure witness")
    return low, high


def half_panels(root, *, exposed=()):
    """Reconstruct the exact two public inputs from the frozen failed prefix."""
    low, high = _originals(Path(root), False)
    records = {**low.samples, **high.samples}
    source = [c for c, _ in high.samples.values() if c["name"].endswith("-3")]
    seen = set(exposed) | {c["scene"] for c, _ in records.values()}
    return build(source, failed=FIELD248_FAILURE, exposed=seen)


def _screen(root, report, reference, raw, *, half=False):
    require(Path(report).name == "decision.json", "expected a two-job brake screen")
    arm = pairs._arm(root, report, raw=raw, select=None if raw else ())
    require(arm.plant == reference.plant and arm.gpu == reference.gpu,
            "different plant, actors, or GPU")
    cases = [c for c, _ in arm.samples.values()]
    if half:
        # The scoring tree needs no CAD assets. Bind both panels to the bytes
        # frozen by the load generator before any candidate is simulated.
        pins = tuple(sha256(_serialize(cases[i:i+8])).hexdigest() for i in (0, 8))
        require(pins == FIELD248_PANELS, "wrong recovery panel or order")
    else:
        require(digest(cases) == digest([c for c, _ in reference.samples.values()]),
                "wrong full-load panel or order")
    gate = pairs.inspect({k: (c["key"], group) for k, (c, group) in arm.samples.items()})
    return arm, gate["eligible_for_A"]


def assess(root, *, half=None, low=None, high=None, raw=False):
    """Report motion and lost successes separately from any promotion decision."""
    root = Path(root)
    require((low is None) == (high is None) and (low is None or half is not None),
            "need the half step and both full-load reports")
    original = _originals(root, raw)
    seeds = tuple(map(str, pairs.SEEDS))
    report = dict(analysis_only=True, promote=False, training=False, raw_replayed=raw,
                  prefix=PREFIX, inventory=INVENTORY, failed=FIELD248_FAILURE,
                  original=[dict(sources=a.sources, brake=a.brake, gpu=a.gpu,
                                 seeds={s: pairs._summary(a.samples, s) for s in seeds})
                            for a in original])
    if half is None:
        return report
    reduced, passed = _screen(root, half, original[0], raw, half=True)
    report["half"] = dict(motion=passed, sources=reduced.sources, brake=reduced.brake,
                          seeds={s: pairs._summary(reduced.samples, s) for s in seeds})
    if low is None:
        return report
    require(passed, "half-step motion failed")
    comparisons = []
    for prior, path in zip(original, (low, high)):
        current, motion = _screen(root, path, prior, raw)
        require(current.brake == reduced.brake, "changed brake after half step")
        item = pairs._compare_arms(root, prior, current)
        item["motion"] = motion
        comparisons.append(item)
    report["full"] = comparisons
    retained = {}
    for seed in seeds:
        paired = [item["seeds"][seed] for item in comparisons]
        lost = [key for entry in paired for key in entry["dr_change"]["lost"]]
        recovered = paired[1]["dr_change"]["recovered"]
        retained[seed] = dict(passed=sum(x["after"]["passed"] for x in paired),
                              lost=lost, recovered=recovered,
                              repaired=not lost and recovered == [FIELD248_FAILURE])
    report["seeds"] = retained
    report["motion"] = all(item["motion"] for item in comparisons) and all(
        x["repaired"] for x in retained.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for part in ("half", "low", "high"):
        parser.add_argument("--"+part)
    parser.add_argument("--raw", action="store_true")
    try:
        result = assess(**vars(parser.parse_args()))
        print(json.dumps(result, allow_nan=False, indent=2))
        return 0 if result.get("motion", result.get("half", {}).get("motion", True)) else 3
    except (OSError, KeyError, TypeError, ValueError, AssertionError, IndexError, BadZipFile) as exc:
        print(f"Incomplete field248 brake evidence: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
