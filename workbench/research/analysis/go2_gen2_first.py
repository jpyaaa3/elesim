"""Stage-one public diagnostic, prior to training. Keep all non-reached events."""
from pathlib import Path
import json
import sys
import numpy as np

from workbench.tools.bench.evidence import digest,write_json
from workbench.tools.bench.runner import verify
from .go2_gen2_pair import GPU, require, STAND, NATIVE
from .go2_gen2_dynamics import STAND_FILE
from .go2_robust_acceptance_trials import rescore

PLAN="7c7a1235ee64a0a2b459e5b8945c5bd7e014915522ab06b722927f25e39884c7"


def screen(job,plan):
    m=verify(job)
    require(m["accepted"] and m["complete"] and m["executor"]["gpu_uuid"]==GPU
            and m["inputs"]["cases"]["."]["sha256"]==digest(plan)==PLAN, "unexpected plan")
    data=job/"work/trials"
    require(NATIVE in json.loads((data/"engine.json").read_text()).values(),"engine")
    require(digest(STAND_FILE)==STAND,"reference")
    with np.load(STAND_FILE) as z:
        stand=dict(z)
    cases=json.loads(plan.read_text())
    files=json.loads((data/"receipt.json").read_text())["files"]
    require(set(files)=={c["name"]+".npz" for c in cases},"incomplete")
    results={}
    for c in cases:
        name=c["name"]
        p=data/"results"/(name+".npz")
        require(digest(p)==files[p.name],"digest")
        result=rescore(p,c,stand,"D2")
        results[name]=result
        with np.load(p) as z:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==PLAN,
                    "unexpected trial")
            if "gen2_probe" in c:
                probe=c["gen2_probe"]
                q=np.array(probe["q"])
                t=z["arm_target"]
                require(np.array_equal(t,q[np.minimum(np.arange(len(t)),len(q)-1)]),"target")
                axis=probe["axis"]
                actual=z["arm_measured"]
                groups=(actual[:,0],actual[:,1],actual[:,2:7].mean(1),actual[:,7:].mean(1))
                span=float(np.ptp(groups[axis])) if len(actual)>0 else 0.
                expected=float(np.ptp(q[:,axis]))
                tolerance=.002 if axis==0 else np.deg2rad(2)/(5 if axis>=2 else 1)
                reached=bool(len(actual)>=len(q) and abs(span-expected)<=tolerance)
                result.update(span=span,expected=expected,reached=reached,
                              tracked=bool(z["arm_tracking_ok"]),contacts=len(z["domain_contacts"]),
                              speed_fraction=probe["peak_abs_speed"][axis]/probe["speed_limit"])
    return results


if __name__=="__main__":
    job=Path(sys.argv[1])
    results=screen(job,Path(sys.argv[2]))
    write_json(job.parent/"first-f.json",results)
    for name,v in results.items():
        print(name,v["status"],v.get("reason"),v.get("first_violation"),v.get("final_hold"),
              v.get("reached"),v.get("tracked"))
