"""Bind a public panel to its exact receipts. Never grant promotion from diagnostics."""
from collections import Counter
from ..support.go2_gen2_criteria import FLAT, RANDOM, criteria
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_screen import GPU,verify,require,digest
from .go2_gen2_phase import phase
from .go2_gen2_shortlist import ROLES
from ..experiments.go2_robust_factor_design import COMMANDS


def stamp(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def frozen(path,data,lines=False):
    raw=("".join(json.dumps(x,allow_nan=False)+"\n" for x in data) if lines
         else json.dumps(data,indent=2,allow_nan=False)+"\n")
    if path.exists():
        require(path.read_text()==raw,"conflicting evidence "+str(path))
        return
    tmp=path.with_suffix(path.suffix+".pending")
    with tmp.open("x") as f:
        f.write(raw)
    tmp.replace(path)


def tally(scores, size):
    require(len(scores)==size and all(set(panel)==ROLES for panel in scores.values()),"incomplete roles")
    roles={}
    for role in sorted(ROLES):
        rows={key:panel[role] for key,panel in scores.items()}
        def ok(x):
            return x["status"]=="PASS" and x.get("arm_delivery",{}).get("reached",True)
        def safe(key,x):
            mask=x["stand_after_release"]
            peak = max(x["roll"],x["pitch"])
            if x.get("criteria_version") == 2:
                rules = {"flat": FLAT, "random": RANDOM}[x["profile"]]
                valid = (rules.safe(mask, peak) and (not key.startswith("axis-")
                         or x.get("arm_delivery",{}).get("reached") is True))
            else:
                valid = (peak<=10 and len(mask)==220 and all(mask[-100:])
                         and not any(a and not b for a,b in zip(mask,mask[1:])))
            return (valid
                    and x["execution"]=="finished" and not x["fault"] and not x["recovery_ticks"]
                    and x["independent"] and x["solver_free"]
                    and all(k in ("tracking","yaw_leak") for _,k in x["violations"]))
        directions=Counter(k.split("-")[1] for k in rows)
        require(directions==Counter({d:size//8 for d in COMMANDS}),"unbalanced directions")
        groups=Counter(k.split("-")[0] for k in rows)
        require(groups==({"d2":32} if size==32 else {"turn":8,"axis":8}),"unbalanced strata")
        success={k for k,x in rows.items() if ok(x)}
        loss=lambda ref: sorted(k for k,v in scores.items() if ok(v[ref]) and k not in success)
        r=roles[role]=dict(passed=len(success),total=size,
            by_direction={d:[sum(k.split("-")[1]==d for k in success),n] for d,n in directions.items()},
            by_group={g:[sum(k.split("-")[0]==g for k in success),n] for g,n in groups.items()},
            unsafe=sorted(k for k,x in rows.items() if not safe(k,x)),
            failures={k:[x["first_violation"],x["reason"] or "arm_delivery"] for k,x in rows.items() if k not in success},
            lost_base=loss("base"))
        if role.startswith("dr"):
            ref="off"+role[2:]
            r.update(lost_off=loss(ref),recovered_off=sorted(k for k in success if not ok(scores[k][ref])),
                     applied=sum(x["effect"]["applied"] for x in rows.values()))
    return roles


def record(root,trial):
    require(trial in ("screen01","terminal01","terminal02","foundation02","support12","armscreen15",
                      "arm16","support16"),
            "unknown panel")
    folder=root/("jobs-"+trial)
    job=folder/"optimized"
    meta=verify(job)
    require(meta["accepted"] and meta["complete"] and meta["executor"]["gpu_uuid"]==GPU,"unverified run")
    size=32 if trial in ("foundation02","support12","support16") else 16
    scores=json.loads((folder/"screen.json").read_text())
    roles=tally(scores,size)
    data=job/"work/trials"
    files=json.loads((data/"receipt.json").read_text())["files"]
    require(len(files)==size*7,"unexpected receipt count")
    plan_hash=meta["inputs"]["cases"]["."]["sha256"]
    scenes=[]
    records=[]
    for key,panel in scores.items():
        for role,x in panel.items():
            p=data/"results"/(role+"-"+key+".npz")
            require(p.resolve()==Path(x["raw"]).resolve() and digest(p)==x["sha256"]==files[p.name],"wrong raw")
            with np.load(p) as z:
                c=json.loads(str(z["case"]))
                if trial in ("arm16", "support16"):
                    require(x.get("criteria_version")==2 and x["profile"]==criteria(c).name,
                            "different evaluation rules")
                n=c["n"]
                require(c["gen2_screen"]==role and str(z["plan_hash"])==plan_hash,"case or plan mismatch")
                require(c["key"]==key.split("-")[1] and len(z["write"])==x["ticks"],"wrong sample")
                arm=c.get("gen2_dynamic_support",c.get("gen2_walk_support","original"))
                loads=z["rows"][:n+1,10:14]
                measured=phase(loads) if len(loads)==n+1 else None
                require(c.get("robust",{}).get("sha256")==x["weights"],"checkpoint mismatch")
            scenes.append(dict(job=trial,stage=0 if size==32 else 1,split="public",case=key,role=role,
                seed=None if role=="base" else int(role[-6:]),direction=c["key"],release_tick=n,
                phase=measured,stratum=key.split("-")[0],load_kg=0,payload_mode="0",arm_support=arm,
                scene=stamp({k:v for k,v in c.items() if k not in ("name","gen2_screen","robust","ablate")}),
                plan_sha256=plan_hash,raw_sha256=x["sha256"],measured=x.get("arm_delivery"),
                effort=x.get("arm_support"),scope="public diagnostic"))
            records.append(dict(job=trial,case=key,role=role,scope="public_screen",motion=x))
    require(len({s["raw_sha256"] for s in scenes})==len(scenes),"duplicate evidence")
    require(len({s["scene"] for s in scenes})==size and
            all(len({s["scene"] for s in scenes if s["case"]==key})==1 for key in scores),"unpaired registration")
    frozen(folder/"run.json",dict(run=root.name,job=trial,gpu=GPU,tick_seconds=.01,substeps=4,
        manifest_sha256=digest(job/"manifest.json"),inputs={k:stamp(v) for k,v in meta["inputs"].items()},
        weights={k:next(iter(scores.values()))[k]["weights"] for k in sorted(ROLES)}))
    frozen(folder/"scenes.jsonl",scenes,True)
    frozen(folder/"scores.jsonl",sorted(records,key=lambda r:r["role"]),True)
    frozen(folder/"promotion.json",dict(job=trial,scope="public panel only",roles=roles,promote=False,
        reason="requires complete physical, regression and integration checks",evidence={
            k:digest(folder/k) for k in ("run.json","scenes.jsonl","scores.jsonl","screen.json")}))
    return roles


if __name__=="__main__":
    for name in sys.argv[2:]:
        print(name,{k:v["passed"] for k,v in record(Path(sys.argv[1]),name).items()})
