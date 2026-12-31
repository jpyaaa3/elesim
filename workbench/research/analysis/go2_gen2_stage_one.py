"""Audit sealed stage-one exposure, motor contribution and paired controls."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from .go2_compound_score import commanded
from .go2_gen2_credit import stats
from .go2_gen2_development import SEEDS, collect
from .go2_gen2_panels import paired_motion
from .go2_gen2_public_record import frozen, ROLES
from .go2_gen2_screen import digest, require, GPU
from ..experiments.go2_gen2_physics import trajectory
from ..experiments.go2_compound_domains import HOME
from hashlib import sha256
from ..support.go2_gen2_screen import ALIGNED_BLOCKS, DEV_PANELS, ALIGNED_PANELS, resolve


def read(path):
    return json.loads(path.read_text())


def signature(case):
    u=commanded(case,case["n"])
    # Ignore labels, pilot seed, physical tail, repeated command samples and reflections.
    changed=np.flatnonzero(np.any(np.diff(u[:-1],axis=0)!=0,axis=1))+1
    if case.get("dynamic"):
        require(len(changed)==0,"stage-one arm and steering overlap")
        q=trajectory(case)
    else:
        q=np.asarray([HOME])
    keys=np.r_[0,changed]
    forms=[]
    for sign in (1,-1):
        path=q*[1,sign,1,1]
        path[path==0]=0.
        commands=u[keys]*[1,sign,sign]
        commands[commands==0]=0.
        encoded=[[int(k),row.tolist()] for k,row in zip(keys,commands)]
        forms.append(json.dumps([case["n"],encoded,sha256(path.astype("<f8").tobytes()).hexdigest()]))
    return sha256(min(forms).encode()).hexdigest()


def registration(root):
    panel=root/"development16"
    meta=read(panel/"registration.json")
    ledger=panel/"registered.jsonl"
    require(meta["gpu"]==GPU and meta["development"]==DEV_PANELS
            and meta["training"]==ALIGNED_BLOCKS and digest(ledger)==meta["rows"],"changed registration")
    known=set()
    for tag,pin in ALIGNED_BLOCKS.items():
        path=root/"paired-aligned-v3"/tag/"plans/d2.json"
        require(digest(path)==pin,"changed training")
        known.update(signature(c) for c in read(path))
    for trial in ("support16","arm16","history16"):
        path=(root/"retention16" if trial=="history16" else root)/trial/"plans/public.json"
        require(digest(path)==ALIGNED_PANELS[trial],"changed exposed panel")
        known.update(signature(c) for c in read(path))
    items=[json.loads(x) for x in ledger.read_text().splitlines()]
    index={r["case"]:r for r in items}
    require(len(index)==len(items)==128,"stage-one ledger coverage")
    seen=set()
    counts=Counter()
    for batch,pin in DEV_PANELS.items():
        public=panel/batch/"plans/public.json"
        require(digest(public)==pin,"changed panel")
        for c in read(public):
            row=index[c["name"]]
            scene=signature(c)
            require(scene==row["scene"]==c["scene"] and scene not in known and scene not in seen,
                    "previously exposed or duplicate scene "+c["name"])
            require(row["job"]==batch and row["plan_sha256"]==pin and row["direction"]==c["key"]
                    and row["stratum"]==c["stratum"] and row["split"]==c["split"]
                    and row["release_tick"]==c["n"],"different ledger")
            seen.add(scene)
            counts[c["split"],c["stratum"],c["key"]]+=1
    require(len(seen)==128 and len(counts)==32 and set(counts.values())=={4},"stratum or direction")
    return dict(known=len(known), reserved=len(seen), ledger=digest(ledger),overlap=0)


def contribution(records,seed):
    dr=records["dr"+str(seed)]
    off=stats(dr,records["off"+str(seed)])
    base=stats(dr,records["base"])
    nominal=stats(dr,records["nom"+str(seed)])
    require(not off["lost"] and not base["lost"],"lost control success")
    effects=[x["effect"] for x in dr.values()]
    responded=sum(e["next_tick"] and e["applied"] for e in effects)
    require(responded>0,"no motor effect")
    return dict(off=off,nominal=nominal,base=base,responded=responded,
                passed=sum(x["passed"] for x in dr.values()),total=len(dr))


def audit(root):
    report=dict(registration=registration(root),promotion=False,scope="stage-one paired evidence",splits={})
    pins={k:digest(Path(v)) for k,v in resolve(root/"arm16").items()}
    base,_=collect(root,["support16"],"public")
    paired_motion(0,base,SEEDS)
    panels=[]
    for split in "AB":
        batches=[t for t in DEV_PANELS if t[5]==split.lower()]
        group,status=collect(root,batches,split)
        require(not status["stop"] and [p.bundle for p in group]==[p.bundle for p in base],"panel change or failure")
        panels.extend(group)
        records={tag:{} for tag in ROLES}
        for batch in batches:
            data=read(root/(batch+"-credit-v2.json"))
            scores=read(root/("jobs-"+batch)/"screen.json")
            require(data["trial"]==batch and data["weights"]==pins
                    and data["plan"]==digest(root/batch/"plans/d2.json"),"unpaired audit")
            for values in data["records"].values():
                for tag in ROLES:
                    for k,x in values[tag].items():
                        y=scores[k][tag]
                        require(k not in records[tag] and x["sha256"]==y["sha256"]
                                and x["status"]==y["status"] and x["violations"]==y["violations"]
                                and x["reached"]==y.get("arm_delivery",{}).get("reached",True),
                                "independent score disagreement")
                        records[tag][k]=x
        require(all(len(x)==64 for x in records.values()),"incomplete second audit")
        report["splits"][split]={str(s):contribution(records,s) for s in SEEDS}
    paired_motion(1,panels,SEEDS)
    return report


if __name__=="__main__":
    root=Path(sys.argv[1])
    if len(sys.argv)==3 and sys.argv[2]=="registration":
        print(registration(root))
    else:
        frozen(root/"stage-one-paired-v2.json",audit(root))
