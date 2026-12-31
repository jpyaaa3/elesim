"""Public lateral stop diagnostic. Retain both equilibria and all failures."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_landing import replay, sample
from .go2_gen2_restart import load_runs, STAND_FILE, STAND, digest, require, write_json
from .go2_gen2_walk_support import intervention
from .go2_gen2_training_motion import calibration
from ..support.go2_gen2_route_plan import landing_panel, glide_panel
from ..experiments.go2_gen2_rebound import Rebound

PLAN="f53eb105bf3da7e0442b50f1f725657459becbe714b4b75075b91ffb82a39b69"


def rebound(z):
    observer=Rebound()
    release=json.loads(str(z["case"]))["n"]
    hits=[]
    for k in range(release,len(z["write"])):
        s=sample(z["rows"][k])
        if observer.observe(z["stages"][k],s.loads[0],s.world_velocity[0],s.omega[0]) is not None:
            hits.append(k)
    return hits


def compare(a,b,first):
    if first is None:
        require(len(a["write"])==len(b["write"]),"unexplained truncation")
        first=len(a["write"])
    else:
        require(first<min(len(a["write"]),len(b["write"])),"missing intervention")
        require(a["stages"][first]=="hold" and np.min(a["rows"][first,10:14])>5.,
                "early damping")
        require(np.any(a["write"][first,7:]!=b["write"][first,7:]),"absent output")
    for key,n in (("rows",first+1),("write",first),("arm_log",first),("gen2_dispatch",first)):
        np.testing.assert_array_equal(a[key][:n],b[key][:n])


def passed(item):
    return (not item["fault"] and not item["issues"] and item["final_hold"]>=100
            and not item["recovery"] and max(item["peak"])<=10 and not item["unsafe"])


def audit(root,registry,shadow=False):
    source=registry/"route/plans/d2.json"
    parent=registry/"landing/plans/d2.json"
    new=registry/"glide/plans/d2.json"
    require(json.loads(parent.read_text())==landing_panel(source) and digest(STAND_FILE)==STAND,"parent")
    cases=glide_panel(source)
    require(digest(new)==PLAN and json.loads(new.read_text())==cases,"registration")
    panels=[("landing11",parent)]
    if shadow:
        panels.insert(0,("resume08",registry/"resume/plans/d2.json"))
    else:
        panels.append(("glide14",new))
        empty=calibration(root,False)
    runs,protocol=load_runs(root,panels)
    require(protocol=="identical","different protocol")
    with np.load(STAND_FILE) as z:
        ref=dict(z)
    result={}
    for c in cases[::2]:
        group,_,name=c["name"].split("-",2)
        if shadow and group!="prior":
            continue
        a=runs[name if shadow else c["name"]]
        if group=="prior" and not shadow:
            for field in ("rows","write","arm_log","stages","gen2_dispatch","source"):
                np.testing.assert_array_equal(a[field],runs[name][field])
        item=result[c["name"]]=dict(rebound=rebound(a))
        item["shadow"]=replay(a,ref,shadow=True,glide=True)
        both={"control":a}
        if not shadow:
            both["pulse"]=runs[group+"-pulse-"+name]
        for mode,z in both.items():
            x=item[mode]=replay(z,ref)
            x["unsafe"]=int(np.count_nonzero(z["rows"][:,8]))
            if group=="gravity" and not x["fault"]:
                x["gravity"]=intervention(z,c,empty)
                require(x["gravity"]["readback_confirmed"],"missing gravity")
            x["passed"]=passed(x)
        if not shadow and not any(item[m]["fault"] for m in both):
            first=next(iter(item["shadow"]["changes"]),None)
            compare(a,both["pulse"],first)
    path="jobs-landing11/glide-shadow.json" if shadow else "jobs-glide14/glide.json"
    write_json(root/path,result)
    return result


if __name__=="__main__":
    for name,item in audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]==["--shadow"]).items():
        print(name,item["rebound"][:1],item["shadow"]["changes"][:1],
              [(item[m]["passed"],item[m].get("final_hold")) for m in ("control","pulse") if m in item])
