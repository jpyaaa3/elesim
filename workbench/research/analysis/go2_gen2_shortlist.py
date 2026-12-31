"""Screen-only gate. Does not grant stage promotion or sealed qualification."""
import json
from ..support.go2_gen2_criteria import FLAT, RANDOM
from pathlib import Path
import sys
from .go2_gen2_pair import require,write_json
from ..experiments.go2_robust_factor_design import COMMANDS

ROLES={"base",*(prefix+str(seed) for prefix in ("dr","off","nom") for seed in (226101,226102))}


def compare(scores):
    required={f"{axis}-{d}" for axis in ("axis","turn") for d in COMMANDS}
    require(set(scores)==required and all(set(s)==ROLES for s in scores.values()),"short panel")
    for row in scores.values():
        for metric in ("initial_hash","environment_hash","command_hash"):
            values={x[metric] for x in row.values()}
            require(len(values)==1 and all(values),"unmatched "+metric)
        for x in row.values():
            require(x["status"] in ("PASS","FAIL") and (not x["violations"])==(x["status"]=="PASS"),
                    "invalid verdict")
    def delivered(key,x):
        return not key.startswith("axis-") or x.get("arm_delivery",{}).get("reached") is True
    def success(tag):
        return {key for key in required if scores[key][tag]["status"]=="PASS" and delivered(key,scores[key][tag])}
    report={}
    for tag in sorted(ROLES):
        ok=success(tag)
        unsafe=[]
        for key,row in scores.items():
            x=row[tag]
            rules = RANDOM if key.startswith("axis-") else FLAT
            if x.get("criteria_version")==2:
                safe = x["profile"]==rules.name and rules.safe(x["stand_after_release"],max(x["roll"],x["pitch"]))
            else:
                safe = max(x["roll"],x["pitch"])<=10 and x.get("final_hold",0)>=100
            if (not delivered(key,x) or x["fault"] or not safe or x["execution"]!="finished"
                    or not x["solver_free"] or not x["independent"]
                    or any(event not in ("tracking","yaw_leak") for _,event in x["violations"])):
                unsafe.append(key)
        lost=success("base")-ok
        missed=sorted(k for k in required if not delivered(k,scores[k][tag]))
        record=dict(passed=len(ok),unsafe=sorted(unsafe),lost=sorted(lost),arm_missed=missed,
                    recovered=sorted(ok-success("base")),failed=sorted(required-ok))
        if tag.startswith("dr"):
            off=success("off"+tag[2:])
            effects=sum(row[tag]["effect"]["applied"] for row in scores.values())
            record.update(lost_off=sorted(off-ok),recovered_off=sorted(ok-off),physical_changes=effects,
                          screen_only=bool(not unsafe and len(ok)>=15 and not lost and not off-ok and effects))
        report[tag]=record
    return report


if __name__=="__main__":
    job=Path(sys.argv[1])
    result=compare(json.loads((job/"screen.json").read_text()))
    write_json(job/"shortlist.json",result)
    for name,row in result.items():
        print(name,row)
