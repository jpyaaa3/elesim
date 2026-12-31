"""Freeze A/B input evidence. A reservation carries no physical verdict."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from .go2_gen2_pair import digest,verify,require,GPU,NATIVE
from ..support.go2_gen2_development import SEEDS,identity,design,settings
from ..support.go2_gen2_screen import BLOCKS
from ..experiments.go2_gen2_physics import trajectory
from .go2_compound_score import commanded

PANELS={"A":"7232ae04875ed3ac55e7807116bca2e64dbbd2c8ef6d538db7bdd22b7c67d721",
        "B":"d6a5fc852042393931fed69f6baaf7b7546226fc22e7085d99f3f6b7eec84fec"}


def stamp(x):
    return sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def physical_family(c):
    # This subset uses a fixed world, boot, no load and no pulse. Strip method,
    # noise and branch labels. Keep the whole command and arm schedule together.
    v=commanded(c,c["n"])
    q=np.array(c["gen2_probe"]["q"]) if "gen2_probe" in c else None
    def sig(sign):
        a=v*[1,sign,sign]
        a[a==0]=0.
        arm=None
        if q is not None:
            arm=q*[1,sign,1,1]
            arm[arm==0]=0.
            arm=stamp(arm.tolist())
        return stamp([a.tolist(),arm])
    return min(sig(1),sig(-1))


def register(root,local):
    job=root/"jobs-dr226101/optimized"
    m=verify(job)
    require(m["accepted"] and m["executor"]["gpu_uuid"]==GPU,"training environment")
    engine=job/"work/trials/engine.json"
    require(NATIVE in json.loads(engine.read_text()).values(),"physics")
    reference=json.loads((root/"manifest.json").read_text())
    signatures={k:stamp(v) for k,v in m["inputs"].items() if k!="cases"}
    train=[]
    for name,expected in BLOCKS.items():
        plan=root/"paired-v1"/name/"plans/d2.json"
        require(digest(plan)==expected,"training registry changed")
        train.extend(json.loads(plan.read_text()))
    for item in ("train","first","ideal"):
        train.extend(json.loads((local/item/"plans/d2.json").read_text()))
    occupied={physical_family(c) for c in train}
    environment=stamp([signatures,NATIVE,GPU,"D2-ideal-boot","flat",.8,0.])
    records=[]
    for split,seed in SEEDS.items():
        path=root/"development-v1"/(split+".json")
        require(digest(path)==PANELS[split],"registered panel changed")
        cases=json.loads(path.read_text())
        for c,(key,n,kind,data) in zip(cases,design(seed,*settings()),strict=True):
            require((c["split"],c["key"],c["n"],c["tail"],c["scene"])==
                    (split,key,n,220,identity(key,n,kind,data)),"scene substitution")
            family=physical_family(c)
            require(family not in occupied,"reused scene or reflection")
            occupied.add(family)
            if isinstance(kind,int):
                require(np.array_equal(trajectory(c),data) and len(data)<=n,"arm trajectory")
                p=c["gen2_probe"]
                target=dict(axis=kind,total_span=float(np.ptp(data[:,kind])*(5 if kind>=2 else 1)),
                            speed_fraction=p["peak_abs_speed"][kind]/p["speed_limit"],
                            unit="m" if kind==0 else "rad",turn_tick=p["half_ticks"])
            else:
                require(np.array_equal(commanded(c,n),commanded(dict(key=key,n=n,**data),n)),"command")
                target=dict(switch=c["switch"],kind=kind)
            records.append(dict(stage=1,split=split,seed=seed,case=c["name"],stratum=c["stratum"],
                                direction=key,release_tick=n,phase=None,plan_sha256=PANELS[split],
                                scene=c["scene"],family=family,physical_sha256=stamp([environment,family]),
                                target=target,load_kg=0.,payload_mode="empty",measured=None,
                                physical_valid=None,reason="reserved, no rollout"))
    require(len(records)==128,"incomplete")
    run=dict(run=reference["run"],head=reference["head"],scope="block1 and reserved stage 1",
             inputs=signatures,engine_sha256=digest(engine),gpu=GPU,executor=stamp(m["executor"]),
             manifest_sha256=digest(job/"manifest.json"),tick_seconds=.01,substeps=4,
             training=BLOCKS,training_seeds=[226101,226102],budget_per_branch=[25600]*3,
             eval_seeds=SEEDS,panels=PANELS,roles=["base",*BLOCKS,"off226101","off226102"])
    return run,records


if __name__=="__main__":
    root,local=map(Path,sys.argv[1:])
    run,rows=register(root,local)
    for path,content in [(root/"run.json",json.dumps(run,indent=2)+"\n"),
                         (root/"scenes.jsonl","".join(json.dumps(r)+"\n" for r in rows))]:
        if path.exists():
            require(path.read_text()==content,"conflicting reservation")
        else:
            with path.open("x") as f:
                f.write(content)
        print(path,digest(path))
