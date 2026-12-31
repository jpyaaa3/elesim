"""Frozen public comparison for supported arm training. No sealed sample access."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_block import compare
from .go2_gen2_public_record import record, frozen
from .go2_gen2_screen import require, digest, verify, screen
from .go2_gen2_screen_report import matched
from ..support.go2_gen2_screen import ALIGNED_PANELS, ALIGNED_BLOCKS, resolve

PRIOR = {
    "arm16": ("armscreen15", "0ad0ef281dea6045283d78472e29733e77e51e57a2b3b0bbaf243c79324a725a"),
    "support16": ("support12", "43f1f8b813365566a787a42bbb9573f07bcec801205336fe6823eb268c1b8050"),
}


def validate_inputs(root, trial):
    require(trial in ALIGNED_PANELS, "unregistered aligned panel")
    inputs = resolve(root/trial)
    m = verify(root/("jobs-"+trial)/"optimized")["inputs"]
    for tag, path in inputs.items():
        require(m[tag]["."]["sha256"] == digest(Path(path)), "wrong parent")
        training = verify(root/("jobs-aligned16-"+tag)/"optimized")["inputs"]
        require(set(m) == set(training) | set(ALIGNED_BLOCKS), "input set")
        for name, data in training.items():
            if name != "cases":
                require(data == m[name], "training and evaluation disagree on "+name)


def summarize(scores, prior, roles):
    require(set(scores) == set(prior), "different public cases")
    def by_tag(panel, tag):
        return {k: v[tag] for k, v in panel.items()}
    result = {}
    for tag, role in roles.items():
        if not tag.startswith("dr"):
            continue
        candidate = by_tag(scores, tag)
        comparisons = {
            "prior": by_tag(prior, tag), "off": by_tag(scores, "off"+tag[2:]),
            "nominal": by_tag(scores, "nom"+tag[2:]), "base": by_tag(scores, "base"),
        }
        row = {name: matched(candidate, other) for name, other in comparisons.items()}
        row["responded"] = sum(bool(x["effect"]["applied"] and x["effect"]["next_tick"])
                               for x in candidate.values())
        row["retained"] = (not role["unsafe"] and not role["lost_base"]
                           and not role["lost_off"] and not row["prior"]["lost"]
                           and role["passed"] >= (15 if len(scores) == 16 else 32)
                           and row["responded"] > 0)
        result[tag] = row
    require(set(result) == {"dr226101", "dr226102"}, "missing independent seed")
    return dict(public_only=True, promote=False, seeds=result,
                retained=all(x["retained"] for x in result.values()))


def audit(root, registry, trial):
    validate_inputs(root, trial)
    job = root/("jobs-"+trial)
    old, stamp = PRIOR[trial]
    previous = registry/old/"screen.json"
    require(digest(previous) == stamp, "changed public baseline")
    original = json.loads(previous.read_text())
    # Audit the prior controller under identical deadlines in the new run root.
    # Never credit a longer observation or a changed verdict to the new actor.
    prior = screen(root, root/trial/"plans/public.json", root/old/"plans/d2.json", old)
    for key, panel in prior.items():
        for role, item in panel.items():
            before = original[key][role]
            require(all(item[k] == before[k] for k in ("weights","initial_hash",
                    "command_hash","environment_hash")), "different historical control")
            require(item.get("criteria_version")==2, "ungraded prior")
    frozen(job/"prior-motion-v2.json", prior)
    scores = screen(root, root/trial/"plans/public.json", root/trial/"plans/d2.json", trial)
    for k, entries in scores.items():
        raw = root/("jobs-"+old)/"optimized/work/trials/results"/("base-"+k+".npz")
        require(digest(raw) == prior[k]["base"]["sha256"], "changed D2 baseline")
        with np.load(raw) as before, np.load(entries["base"]["raw"]) as after:
            for name in ("rows", "write", "arm_log", "g2_support"):
                np.testing.assert_array_equal(before[name], after[name])
    frozen(job/"screen.json", scores)
    roles = record(root, trial)
    result = summarize(scores, prior, roles)
    frozen(job/"aligned.json", result)
    print(trial, {k:r["passed"] for k,r in roles.items()}, result["retained"], flush=True)
    for tag, r in result["seeds"].items():
        print(tag, r["off"]["delta_median"], flush=True)
    return result


if __name__ == "__main__":
    root, registry = map(Path,sys.argv[1:3])
    if sys.argv[3] == "training":
        for seed in (226101, 226102):
            frozen(registry/f"matched-{seed}.json", compare(root, seed, aligned=True))
    else:
        audit(root, registry, sys.argv[3])
