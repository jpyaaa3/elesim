"""Exploratory association of support changes with brake excursion. No selection."""
import json
from pathlib import Path
from statistics import median
import sys
import numpy as np
from .go2_gen2_phase import phase
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import require,digest
from ..support.go2_gen2_screen import DEV_PANELS

DISCOVERY=("dev16a0","dev16a1","dev16a2")
FOLLOWUP=("dev16a3","dev16b0","dev16b1","dev16b2","dev16b3")


def measure(a,b,n):
    require(n>=48 and a.shape==b.shape and a.ndim==2 and a.shape[1]==59 and len(a)>n
            and all(np.isfinite(r).all() and np.array_equal(r[:,0],np.arange(len(r))) for r in (a,b))
            and np.array_equal(a[:,56:59],b[:,56:59]) and not a[n:,56:59].any(),
            "incomplete paired release")
    # State n already belongs to release. Only earlier contact samples define groups.
    contacts=[r[n-48:n,10:14]>5 for r in (a,b)]
    count=int(np.any(contacts[0]!=contacts[1],axis=1).sum())
    distances=[1000*np.linalg.norm(r[n:,1:3]-r[n,1:3],axis=1) for r in (a,b)]
    return dict(different_ticks=count,group="high" if count>=24 else "low",
                candidate=phase(a[:n+1,10:14]),control=phase(b[:n+1,10:14]),
                peak_delta_mm=float(distances[0].max()-distances[1].max()),
                fixed_time_delta_mm={str(i):float(distances[0][i]-distances[1][i])
                                     for i in (12,24,29,48,80) if i<len(distances[0])})


def summary(rows):
    result={}
    for group in ("low","high"):
        values=[r["peak_delta_mm"] for r in rows if r["group"]==group]
        result[group]=dict(count=len(values),larger=sum(x>0 for x in values),
                           median_mm=median(values) if values else None,
                           abs_median_mm=median(map(abs,values)) if values else None)
    result["unmeasured"]=sum(r["group"]=="unmeasured" for r in rows)
    return result


def evaluate(root,trial):
    src=root/trial/"plans/public.json"
    require(digest(src)==DEV_PANELS[trial],"changed plan")
    job=root/("jobs-"+trial)
    scores=json.loads((job/"screen.json").read_text())
    data=job/"optimized/work/trials"
    files=json.loads((data/"receipt.json").read_text())["files"]
    cases=json.loads(src.read_text())
    require(len(cases)==len(scores)==16 and set(scores)=={c["name"] for c in cases},"lost case")
    report={}
    for seed in ("226101","226102"):
        records=report[seed]={}
        for c in cases:
            k=c["name"]
            pair=[]
            info=[]
            for tag in ("dr"+seed,"off"+seed):
                path=data/"results"/(tag+"-"+k+".npz")
                x=scores[k][tag]
                require(digest(path)==x["sha256"]==files[path.name],"changed raw")
                with np.load(path) as z:
                    spec=json.loads(str(z["case"]))
                    require(spec["n"]==c["n"] and spec["gen2_screen"]==tag and
                            spec.get("ablate")==("off" if tag.startswith("off") else None),
                            "wrong intervention")
                    pair.append(z["rows"])
                    info.append(x)
            require(all(info[0][f]==info[1][f] for f in ("initial_hash","command_hash","environment_hash")),
                    "unpaired physical history")
            item=dict(sha256=[x["sha256"] for x in info],status=[x["status"] for x in info])
            if all(x["execution"]=="finished" and not x["fault"] for x in info):
                item.update(measure(*pair,c["n"]))
                require(abs(item["peak_delta_mm"]-(info[0]["brake_peak_mm"]-
                        info[1]["brake_peak_mm"]))<1.e-8,"score mismatch")
            else:
                item["group"]="unmeasured"
            records[k]=item
    return report


def audit(root,trials):
    require(trials in (DISCOVERY,FOLLOWUP),"fixed split only")
    groups=[evaluate(root,t) for t in trials]
    result={}
    for seed in ("226101","226102"):
        rows={k:v for group in groups for k,v in group[seed].items()}
        require(len(rows)==16*len(trials),"duplicate condition")
        result[seed]=dict(summary=summary(list(rows.values())),cases=rows)
    return dict(promotion=False,trials=trials,results=result)


if __name__=="__main__":
    root=Path(sys.argv[1])
    trials={"discovery":DISCOVERY,"followup":FOLLOWUP}[sys.argv[2]]
    result=audit(root,trials)
    frozen(root/("release-support-"+sys.argv[2]+".json"),result)
    print({k:x["summary"] for k,x in result["results"].items()})
