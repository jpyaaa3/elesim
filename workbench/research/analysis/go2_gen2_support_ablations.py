"""Identify the first changed motor output on the two exposed stop failures."""
import json
from pathlib import Path
import sys

import numpy as np
from .go2_gen2_screen import require, digest, verify, replay, rescore, STAND_FILE, STAND, GPU, NATIVE
from .go2_gen2_public_record import frozen
from .go2_gen2_terminal import replay_trace
from ..support.go2_gen2_screen import support_ablations


def first(a,b):
    require(a.shape==b.shape,"different horizon")
    changed=np.flatnonzero(np.any(a!=b,axis=1))
    return int(changed[0]) if len(changed) else None


def audit(root):
    base=root/"jobs-support16/optimized"
    job=root/"jobs-ablation16/optimized"
    a,b=[verify(path) for path in (base,job)]
    for m in (a,b):
        require(m["accepted"] and m["complete"] and m["executor"]["gpu_uuid"]==GPU,"acquisition")
    # Only the post-inference switch changes. Reproduce both original
    # physical traces below before drawing a conclusion from any mask.
    key="go2_robust_control.py"
    require(a["inputs"]["research"][key]["sha256"]=="69221f35aa5d7cad3da9f8cb6573c18abc1ab402d65eb2571a1c25a4fa618d6e"
            and b["inputs"]["research"][key]["sha256"]=="44f324b978153033a36414c79a3d463369e110a26cbc95b97417059897a36bec",
            "wrong diagnostic controller")
    expected={**a["inputs"],"research":{**a["inputs"]["research"],key:b["inputs"]["research"][key]}}
    require({k:v for k,v in expected.items() if k!="cases"}==
            {k:v for k,v in b["inputs"].items() if k!="cases"},"changed physical inputs")
    src,dest=[root/name/"plans/d2.json" for name in ("support16","ablation16")]
    require(digest(src)==a["inputs"]["cases"]["."]["sha256"] and
            digest(dest)==b["inputs"]["cases"]["."]["sha256"],"registration")
    cases=support_ablations(json.loads(src.read_text()))
    require(json.loads(dest.read_text())==cases and digest(STAND_FILE)==STAND,"wrong ablation")
    t=job/"work/trials"
    require(NATIVE in json.loads((t/"engine.json").read_text()).values(),"engine")
    files=json.loads((t/"receipt.json").read_text())["files"]
    require(set(files)=={c["name"]+".npz" for c in cases},"receipt")
    ref=dict(np.load(STAND_FILE))
    report={}
    for c in cases:
        role=c.get("ablate","candidate")
        tag=c["gen2_screen"]
        original=c["name"].removeprefix(role+"-")
        weights=root/("jobs-aligned16-"+tag)/"optimized/work/trials/results"/(tag+"-v3.npz")
        p=t/"results"/(c["name"]+".npz")
        require(digest(p)==files[p.name] and digest(weights)==c["robust"]["sha256"],"hash")
        x=rescore(p,c,ref,role)
        with np.load(p) as z, np.load(base/"work/trials/results"/(original+".npz")) as prior:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==digest(dest),"case")
            replay(z,weights,ref["feet"])
            row=dict(motion=x,sha256=files[p.name],damping=replay_trace(z,ref))
            cmd=first(z["robust_targets"][:,38:],prior["robust_targets"][:,38:])
            state=first(z["rows"],prior["rows"])
            write=first(z["write"],prior["write"])
            if role=="candidate":
                require(cmd is None and state is None and write is None,"different replay")
            if cmd is None:
                require(state is None and write is None,"unexplained motion")
            else:
                require((write is None or write>=cmd) and (state is None or state>cmd),"noncausal")
            row.update(first_target=cmd,first_write=write,first_state=state)
            report.setdefault(original,{})[role]=row
            print(original,role,x["status"],x.get("final_hold"),x["reason"],cmd,write,state,flush=True)
    frozen(job.parent/"diagnosis.json",dict(promote=False,results=report))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
