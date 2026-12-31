"""Public arm and engine equivalence. Never count replay pairs as new trials."""
import json
from pathlib import Path
import sys

import numpy as np

from workbench.tools.bench.evidence import digest, write_json
from workbench.tools.bench.runner import verify
from .go2_gen2_pair import GPU, STAND, NATIVE, require
from .go2_gen2_impulse import inspect
from .go2_robust_acceptance_trials import rescore

FIELDS = ("rows", "write", "stages", "fault", "pos", "quat", "knee_z", "source")
ARM = ("arm_measured", "arm_log", "domain_contacts", "g2_applied", "g2_cleared")
STAND_FILE = Path("payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait/loaded_stand.npz")


def compare(left, right, fields):
    differences = {}
    with np.load(left) as a, np.load(right) as b:
        for name in fields:
            x, y = a[name], b[name]
            if x.shape != y.shape:
                differences[name] = dict(shapes=[x.shape,y.shape])
            elif not np.array_equal(x,y):
                info = dict(first=int(np.argwhere(x != y)[0,0]) if x.ndim else 0)
                if x.dtype.kind == "f":
                    info["peak"] = float(np.max(np.abs(x-y)))
                differences[name] = info
    return differences


def audit(root, plan, replay):
    require(digest(STAND_FILE) == STAND, "reference changed")
    with np.load(STAND_FILE) as z:
        stand = dict(z)
    cases = json.loads(plan.read_text())
    out = {}
    for name in (("optimized",) if replay else ("reference","optimized")):
        job = root/name
        m = verify(job)
        require(m["executor"]["gpu_uuid"]==GPU and m["complete"] and m["accepted"]
                and m["scope"]["optimized"]==(name=="optimized")
                and m["inputs"]["cases"]["."]["sha256"]==digest(plan), "bench scope")
        data = job/"work/trials"
        receipts = json.loads((data/"receipt.json").read_text())["files"]
        require(set(receipts)=={c["name"]+".npz" for c in cases}, "incomplete")
        if not replay:
            impulses = inspect(job,plan)
            write_json(root/(name+"-impulses.json"),impulses)
        scores = {}
        for c in cases:
            key = c["name"]
            p = data/"results"/(key+".npz")
            require(digest(p)==receipts[p.name], "result receipt")
            scores[key] = rescore(p,c,stand,"D2",windows=[(150,350)])
            if name=="reference":
                continue
            if replay:
                with np.load(p) as z:
                    require(str(z["g2_native"])==NATIVE and str(z["plan_hash"])==digest(plan)
                            and json.loads(str(z["case"]))==dict(c,boot=True), "native or plan")
                    r = z["g2_replay"]
                    require(r.shape==(605,8) and np.array_equal(r[:,0],np.arange(605))
                            and np.all(r[:,7]==4), "substep timing")
                    patterns, counts = np.unique(r[:,1:],axis=0,return_counts=True)
                    out[key] = dict(patterns=patterns.tolist(),counts=counts.tolist())
                    if key.startswith("servo"):
                        other = root.parent/"jobs-base02/optimized/work/trials/results/d2-AE-385.npz"
                        out[key]["vs_baseline"] = compare(other,p,FIELDS)
                        other = root.parent/"jobs-arm01/optimized/work/trials/results/arm-hold-quiet.npz"
                        out[key]["vs_hold"] = compare(other,p,FIELDS)
                        continue
                    out[key]["mass_kg"] = float(z["domain_mass"])
                other = root.parent/"jobs-arm01/optimized/work/trials/results"/p.name
            else:
                out[key] = {}
                other = root/"reference/work/trials/results"/p.name
            out[key]["differences"] = compare(other,p,FIELDS+ARM)
        write_json(root/(name+"-f.json"), scores)
        print(name, sum(x['status']=='PASS' for x in scores.values()),'of',len(scores))
    write_json(root/"parity.json",out)
    print("different", [k for k,v in out.items() if v.get("differences")])


if __name__ == "__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]),"--replay" in sys.argv[3:])
