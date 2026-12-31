"""Public single-axis and steering screen with independently checked arm effort."""
import json
from pathlib import Path
import sys

from .go2_gen2_screen import digest, require, screen, verify, write_json
from .go2_gen2_screen_report import audit as report
from ..support.go2_gen2_screen import ARM_INPUTS, ARM_SCREEN, arm_panel


def check_inputs(old,new):
    require(set(old)==set(new),"different screen inputs")
    for name,value in old.items():
        if name=="research":
            now=new[name]
            require(set(now)==set(value)|set(ARM_INPUTS),"unregistered experiment source")
            for key,entry in now.items():
                if key in ARM_INPUTS:
                    require(entry["sha256"]==ARM_INPUTS[key],"unexpected arm implementation")
                else:
                    require(entry==value[key],"different controller or executable")
        elif name!="cases":
            require(new[name]==value,"different policy, model, engine, or protocol")


def audit(root,registry):
    name="armscreen15"
    public=registry/name/"plans/public.json"
    plan=root/name/"plans/d2.json"
    mode=next((mode for mode,h in ARM_SCREEN.items() if digest(public)==h),None)
    require(mode and json.loads(public.read_text())==arm_panel(registry/"first/plans/d2.json",mode),
            "modified public tasks")
    job=root/("jobs-"+name)
    baseline=verify(root/"jobs-terminal02/optimized")
    current=verify(job/"optimized")
    require(baseline["accepted"] and current["accepted"],"unverified execution")
    check_inputs(baseline["inputs"],current["inputs"])
    scores=screen(root,public,plan,name)
    write_json(job/"screen.json",scores)
    result=report(root,name)
    old=json.loads((root/"jobs-terminal02/screen.json").read_text())
    for role,row in result.items():
        row["lost_prior"]=[]
        for case,roles in scores.items():
            before,after=old[case][role],roles[role]
            require(before["weights"]==after["weights"] and before["command_hash"]==after["command_hash"],
                    "changed weights or command")
            if before["status"]=="PASS" and before.get("arm_delivery",{}).get("reached",True) and (
                    after["status"]!="PASS" or not after.get("arm_delivery",{}).get("reached",True)):
                row["lost_prior"].append(case)
    # The warm-up equilibrium changed. Never credit differences across arm models to RL.
    record=dict(mode=mode,roles=result,public_only=True,
                retained=all(result["dr"+s]["screen_only"] and not result["dr"+s]["lost_prior"]
                             for s in ("226101","226102")))
    write_json(job/"arm-screen.json",record)
    return record


if __name__=="__main__":
    result=audit(*map(Path,sys.argv[1:]))
    print(result["mode"],result["retained"])
