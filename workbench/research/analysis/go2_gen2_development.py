"""Score stage-one batches and stop on the first conclusive rejection."""
from collections import Counter
from ..support.go2_gen2_criteria import criteria
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_aligned import validate_inputs
from .go2_gen2_panels import Measurement, Panel, paired_motion, motion
from .go2_gen2_public_record import ROLES, frozen, stamp
from .go2_gen2_screen import digest, require, screen, verify
from .go2_gen2_screen_report import matched
from ..support.go2_gen2_screen import DEV_PANELS, ALIGNED_BLOCKS

SEEDS = (226101, 226102)


def success(x):
    return x["status"] == "PASS" and x.get("arm_delivery", {}).get("reached", True)


def summarize(panel):
    failures = [r for r in panel.scenes if not r.success]
    lost = [r.scene for r in failures if r.previously_passed]
    unsafe = [r.scene for r in panel.scenes if (
        not r.completed or not r.applied or r.intervention_ticks or r.unsafe_ticks
        or not r.safe_motion())]
    counts = Counter(r.direction for r in failures)
    groups = Counter(r.stratum for r in failures)
    stop = bool(lost or unsafe or len(failures)>2 or max(counts.values(),default=0)>1
                or max(groups.values(),default=0)>1)
    return dict(lost=lost, unsafe=unsafe, failed_by_direction=counts, failed_by_group=groups,
                executed=len(panel.scenes), passed=len(panel.scenes)-len(failures),
                missing=64-len(panel.scenes), stop=stop)


def identities(inputs):
    physical = {k:v for k,v in inputs.items() if k not in ALIGNED_BLOCKS}
    weights = {seed:inputs["dr"+str(seed)]["."]["sha256"] for seed in SEEDS}
    require(len(set(weights.values()))==len(SEEDS),"reused actor checkpoint")
    return {seed:stamp([physical,weight]) for seed,weight in weights.items()}


def collect(root, trials, split):
    cases, scores, phases = {}, {}, {}
    paths = {}
    shared = None
    for trial in trials:
        job = root/("jobs-"+trial)
        meta = verify(job/"optimized")
        require(meta["accepted"] and meta["complete"], "invalid batch")
        inputs = {k:v for k,v in meta["inputs"].items() if k!="cases"}
        if shared is None:
            shared = inputs
        require(inputs == shared, "changed bundle")
        source = root/trial/"plans/public.json"
        if trial in DEV_PANELS:
            require(digest(source)==DEV_PANELS[trial],"wrong batch")
        group = {c["name"]:c for c in json.loads(source.read_text())}
        data = json.loads((job/"screen.json").read_text())
        require(set(data)==set(group) and cases.keys().isdisjoint(group),"missing or repeated cases")
        for key, c in group.items():
            require(set(data[key])==ROLES and c.get("split","public")==("public" if split=="public_history" else split),"different split or roles")
            for role,x in data[key].items():
                require(x.get("criteria_version")==2 and x["profile"]==criteria(c).name,
                        "regrade all paired roles before development")
                raw = job/"optimized/work/trials/results"/(role+"-"+key+".npz")
                require(digest(raw)==x["sha256"],"changed rollout")
                paths[key,role] = raw
                if c.get("dynamic"):
                    require("arm_delivery" in x,"unmeasured arm")
        scores.update(data)
        cases.update(group)
    require(len({x["sha256"] for group in scores.values() for x in group.values()})==len(scores)*7,
            "duplicate raw")
    bundles = identities(shared)
    panels, report = [], {}
    for seed in SEEDS:
        tag = "dr"+str(seed)
        rows = []
        by_role = {role:{k:s[role] for k,s in scores.items()} for role in ROLES}
        dr = by_role[tag]
        off = by_role["off"+str(seed)]
        for key,c in cases.items():
            x = dr[key]
            with np.load(paths[key,tag]) as z:
                r = z["rows"]
                unsafe = int(np.count_nonzero(r[:,8]))
                if len(r)>c["n"]:
                    from .go2_gen2_phase import phase
                    phases.setdefault(tag,{})[key] = phase(r[:c["n"]+1,10:14])
            require(x["weights"]==shared[tag]["."]["sha256"],"stale checkpoint")
            valid = x["execution"]=="finished" and not x["fault"] and x["ticks"]==c["n"]+criteria(c).tail
            applied = (x["solver_free"] and x["independent"] and x.get("arm_delivery",{}).get("reached",True)
                       and all(v in ("tracking","yaw_leak") for _,v in x["violations"]))
            rows.append(Measurement(c.get("scene",stamp(c)), c["key"], c.get("stratum","home") if
                split!="public" else "home", x["sha256"], bool(valid), bool(applied),
                max(x["roll"],x["pitch"]), x["recovery_ticks"], unsafe, tuple(x["stand_after_release"]),
                success(x), success(off[key]) or success(by_role["base"][key]), x["profile"]))
        panel = Panel(seed,split,bundles[seed],tuple(rows))
        panels.append(panel)
        responded = sum(x["effect"]["applied"] and x["effect"]["next_tick"] for x in dr.values())
        result = report[tag] = dict(bundle=panel.bundle, responded=responded,
            comparisons={label:matched(dr,by_role[role]) for label,role in (
                ("base","base"), ("off","off"+str(seed)), ("nom","nom"+str(seed)))},
            failures={k:[x["first_violation"],x["reason"] or "arm_delivery"] for k,x in dr.items()
                      if not success(x)})
        if split=="public_history":
            checks = summarize(panel)
            result.update(unsafe=checks["unsafe"],lost=checks["lost"],passed=checks["passed"],
                          total=len(rows),stop=bool(checks["unsafe"] or checks["lost"]))
        elif split!="public":
            result.update(summarize(panel))
            if len(rows)==64:
                result["stop"] |= not responded
                if not result["stop"]:
                    motion(1,panel)
        else:
            require(responded and len(phases.get(tag,{}))==32,"unverified authority or phase")
    return panels, dict(seeds=report, phase=phases, promote=False, split=split,
                        stop=any(x.get("stop",False) for x in report.values()))


def validate(root, trial):
    # Recheck delivered exposure from the original v2 screen before opening A/B.
    from .go2_gen2_public_record import tally
    arm = json.loads((root/"jobs-arm16/screen.json").read_text())
    require(all(x.get("criteria_version") == 2 for group in arm.values() for x in group.values()),
            "missing v2 arm scores")
    for tag, row in tally(arm,16).items():
        if tag.startswith("dr"):
            require(not row["unsafe"],"unverified arm exposure or unsafe motion")
    for name in ("arm16","support16"):
        require(json.loads((root/("jobs-"+name)/"aligned.json").read_text())["retained"],"public gate")
    base, public = collect(root,["support16"],"public")
    paired_motion(0,base,SEEDS)
    frozen(root/"jobs-support16/stage-zero-motion.json",public)
    if trial=="public":
        return True
    require(trial in DEV_PANELS,"unknown trial")
    order = list(DEV_PANELS)
    index = order.index(trial)
    for prior in order[:index]:
        require(not json.loads((root/("jobs-"+prior)/"development.json").read_text())["stop"],"prior rejection")
    validate_inputs(root,trial)
    folder = root/trial/"plans"
    job = root/("jobs-"+trial)
    scores = screen(root,folder/"public.json",folder/"d2.json",trial)
    frozen(job/"screen.json",scores)
    split = "AB"[index//4]
    panels, summary = collect(root,order[index//4*4:index+1],split)
    require([p.bundle for p in panels]==[p.bundle for p in base],"public configuration changed")
    if index==7 and not summary["stop"]:
        earlier,_ = collect(root,order[:4],"A")
        paired_motion(1,earlier+panels,SEEDS)
        summary["paired_motion"] = True
    frozen(job/"measurements.json",[asdict(p) for p in panels])
    frozen(job/"development.json",summary)
    print(trial,{t:s["passed"] for t,s in summary["seeds"].items()},summary["stop"],flush=True)
    return not summary["stop"]


if __name__=="__main__":
    sys.exit(0 if validate(Path(sys.argv[1]),sys.argv[2]) else 2)
