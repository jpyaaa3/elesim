"""Measured release support and supplemental diagnostics, outside the 32-case denominator."""
import json
from pathlib import Path
import sys
import numpy as np
from .go2_gen2_ideal import (inspect,require,ideal_plan,write_json,verify,digest,GPU,NATIVE,
                            STAND_FILE,STAND,rescore)
from ..experiments.go2_robust_factor_design import COMMANDS

LABELS={1:"FL_RR",-1:"FR_RL",0:"transition"}
SUPPLEMENT="58aec8de273de45f145d16a657f7626f6b478bdd4dffc596ecafdabc6854bc9b"


def phase(loads):
    require(loads.ndim==2 and loads.shape[1]==4 and len(loads)>0 and np.isfinite(loads).all(),"load timeline")
    fl,fr,rl,rr=np.maximum(loads,0.).T
    a,b=fl+rr,fr+rl
    p=np.where((np.minimum(fl,rr)>7)&(a>1.5*b),1,np.where((np.minimum(fr,rl)>7)&(b>1.5*a),-1,0))
    events=[]
    for k in range(1,len(loads)):
        if p[k] and p[k]==p[k-1] and (not events or events[-1][1]!=p[k]):
            events.append((k,int(p[k])))
    age=len(loads)-1-events[-1][0] if events else None
    period=events[-1][0]-events[-3][0] if len(events)>=3 else None
    return dict(current=LABELS[p[-1]],confirmed=LABELS[events[-1][1]] if events else None,
                since_confirmation=age,previous_cycle_ticks=period,loads=loads[-1].tolist())


def measure(job):
    scores=inspect(job)
    result={}
    extra=[]
    for key in COMMANDS:
        inputs=sorted((c for c in ideal_plan() if c["key"]==key),key=lambda c:-c["n"])
        trials={}
        for c in inputs:
            n=c["n"]
            with np.load(job/"work/trials/results"/(c["name"]+".npz")) as z:
                r,w=z["rows"],z["write"]
                require(len(r)>n,"missing release")
                if not trials:
                    a,b=r,w
                require(np.array_equal(a[:n+1,:56],r[:n+1,:56]) and np.array_equal(b[:n],w[:n]),
                        "divergent pre-release history")
                trials[n]=phase(r[:n+1,10:14])
                trials[n]["motion"]=scores[c["name"]]["status"]
        observed={v["confirmed"] for v in trials.values()}
        missing=sorted(set(("FL_RR","FR_RL"))-observed)
        for pair in missing:
            # Select a mid-stance tick from pre-release loads only. No outcome
            # of a stop from this state has been observed.
            options=[]
            for k in range(350,491):
                if k in trials:
                    continue
                x=phase(a[:k+1,10:14])
                if x["current"]==x["confirmed"]==pair and x["previous_cycle_ticks"]:
                    options.append((abs(x["since_confirmation"]/x["previous_cycle_ticks"]-.25),k,x))
            require(options,"missing support opportunity")
            _,tick,measurement=min(options)
            extra.append(dict(inputs[0],n=tick,name=f"extra-{key}-{tick}"))
            result.setdefault(key,{})["supplement"]=dict(tick=tick,pre_release=measurement,executed=False)
        result.setdefault(key,{}).update(registered=trials,missing_confirmed=missing)
    return dict(scope="public D2 support only",directions=result,supplemental_inputs=extra)


def supplement(original,job,report):
    m=verify(job)
    require(m["accepted"] and m["complete"] and m["executor"]["gpu_uuid"]==GPU
            and m["inputs"]["cases"]["."]["sha256"]==SUPPLEMENT,"wrong supplemental acquisition")
    data=job/"work/trials"
    require(NATIVE in json.loads((data/"engine.json").read_text()).values()
            and digest(STAND_FILE)==STAND,"physics or stand")
    with np.load(STAND_FILE) as source:
        ref=dict(source)
    result={}
    files=json.loads((data/"receipt.json").read_text())["files"]
    require(len(files)==len(report["supplemental_inputs"])==2,"incomplete supplement")
    for c in report["supplemental_inputs"]:
        key,n=c["key"],c["n"]
        path=data/"results"/(c["name"]+".npz")
        require(digest(path)==files[path.name],"unexpected supplemental result")
        with np.load(path) as z,np.load(original/"work/trials/results"/f"d2-{key}-491.npz") as baseline:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==SUPPLEMENT,
                    "changed inputs")
            require(np.array_equal(z["rows"][:n+1,:56],baseline["rows"][:n+1,:56])
                    and np.array_equal(z["write"][:n],baseline["write"][:n]),"divergent prehistory")
            seen=phase(z["rows"][:n+1,10:14])
            require(seen["current"]==seen["confirmed"] and
                    seen["confirmed"] in report["directions"][key]["missing_confirmed"],"missed phase")
        result[key]=dict(support=seen,score=rescore(path,c,ref,"D2"),digest=files[path.name])
    write_json(job.parent/"supplement.json",result)
    return result


if __name__=="__main__":
    job=Path(sys.argv[1])
    report=measure(job)
    write_json(job.parent/"release-support.json",report)
    print([c["name"] for c in report["supplemental_inputs"]])
    if len(sys.argv)>2:
        for key,row in supplement(job,Path(sys.argv[2]),report).items():
            print(key,row["support"]["confirmed"],row["score"]["status"],row["score"]["reason"])
