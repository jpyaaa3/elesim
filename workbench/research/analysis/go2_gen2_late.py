"""Last-placement and settle ablations, separate from stage promotion."""
from pathlib import Path
import json
import sys
import numpy as np

from .go2_gen2_screen import (STAND_FILE, STAND, GPU, NATIVE, digest, require, verify,
                              replay, rescore, write_json, contrast)
from .go2_gen2_terminal import response
from .go2_gen2_last_contact import inspect
from ..support.go2_gen2_screen import late_cases

CONTROL="44f324b978153033a36414c79a3d463369e110a26cbc95b97417059897a36bec"
SCREEN="370336d4d994d8e7ae7b097c1148a09af38dce25a0841b7712e9e465e5a70639"


def audit(root):
    folder=root/"jobs-late01"
    job=folder/"optimized"
    prior=root/"jobs-screen01/optimized"
    a,b=verify(job),verify(prior)
    for m in (a,b):
        require(m["accepted"] and m["complete"] and m["executor"]["gpu_uuid"]==GPU,"wrong installation")
    def environment(m):
        return {k:v for k,v in m["executor"].items() if k!="bench_id"}
    require(a["executor"]["bench_id"]!=b["executor"]["bench_id"] and environment(a)==environment(b),
            "not two separate runs of the same execution environment")
    for key,val in b["inputs"].items():
        if key not in ("research","cases"):
            require(a["inputs"][key]==val,"changed "+key)
    before=b["inputs"]["research"]
    after=a["inputs"]["research"]
    require(before.keys()==after.keys() and {k for k in before if before[k]!=after[k]}=={"go2_robust_control.py"}
            and after["go2_robust_control.py"]["sha256"]==CONTROL,"unrelated controller change")
    manifest=root/"screen01/plans/d2.json"
    plan=root/"late01/plans/d2.json"
    require(digest(manifest)==SCREEN==b["inputs"]["cases"]["."]["sha256"]
            and digest(plan)==a["inputs"]["cases"]["."]["sha256"],"changed plan")
    cases=late_cases(json.loads(manifest.read_text()))
    require(cases==json.loads(plan.read_text()) and digest(STAND_FILE)==STAND,"ablation or stand mismatch")
    data=job/"work/trials"
    require(NATIVE in json.loads((data/"engine.json").read_text()).values(),"engine")
    files=json.loads((data/"receipt.json").read_text())["files"]
    require(set(files)=={c["name"]+".npz" for c in cases},"incomplete")
    with np.load(STAND_FILE) as ref:
        stand=dict(ref)
    report={}
    for c in cases:
        tag=c["gen2_screen"]
        name=c["name"]
        weights=root/("jobs-"+tag)/"optimized/work/trials/results"/(tag+"-v3.npz")
        path=data/"results"/(name+".npz")
        require(digest(weights)==c["robust"]["sha256"] and digest(path)==files[path.name],"weights or raw")
        role=c.get("ablate","candidate")
        scores=rescore(path,c,stand,role)
        with np.load(path) as z:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==digest(plan),
                    "controller input")
            replay(z,weights,stand["feet"])
            row=dict(motion=scores,raw=files[path.name])
            if scores["execution"]=="finished" and scores["ticks"]==c["n"]+220:
                landing=inspect(z,stand)
                row["landing"]={k:v for k,v in landing.items() if k!="timeline"}
            if role=="candidate":
                with np.load(prior/"work/trials/results"/path.name) as original:
                    for key in ("rows","write","stages","robust_targets","rl_sensors","robust_policy_raw"):
                        np.testing.assert_array_equal(z[key],original[key])
                report[name]={role:row}
            else:
                parent=name.removeprefix(role+"-")
                with np.load(data/"results"/(parent+".npz")) as baseline:
                    effect=contrast(baseline,z,role=role)
                    row["effect"]=effect
                    if effect["applied"]:
                        at=effect["first_write"]
                        require(scores["residual"]["first_masked"] is not None
                                and scores["residual"]["first_masked"]<=at,"premature write")
                        row["paired"]=response(z["rows"],baseline["rows"],at,c["n"])
                report[parent][role]=row
    write_json(folder/"late.json",report)
    return report


if __name__=="__main__":
    for label,panel in audit(Path(sys.argv[1])).items():
        print(label,[(k,r["motion"]["status"],r["motion"].get("first_stand"),r.get("effect",{}).get("first_write"))
                     for k,r in panel.items()])
