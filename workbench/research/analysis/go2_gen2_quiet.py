"""Frozen trajectory reward decomposition. Never trains or promotes a policy."""
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_pair import require,digest,verify,write_json
from ..experiments.go2_gen2_quiet import penalties
from ..experiments.go2_robust_reward import reward,stop,landing_cost,contact_motion
from ..support.go2_gen2_screen import BLOCKS


def inspect(z,credit):
    c=json.loads(str(z["case"]))
    n=c["n"]
    r=z["rows"]
    require(len(r)==n+221 and not str(z["fault"]) and r[:n,56:].any(1).all()
            and not r[n:,56:].any(),"only completed single-release trajectories")
    rt=reward(r,z["knee_z"],z["robust_targets"],fault=False,horizon=n+220,
              placement_phases=z["robust_phase"])
    np.testing.assert_allclose(rt,credit["reward"],rtol=1.e-10,atol=1.e-10)
    brake=r[n:]
    value,ok=stop(brake,0,220,contact_motion(brake),True)
    costs=landing_cost(brake[1:],z["robust_phase"][n:])
    ready=brake[1:,9].astype(bool)
    hold=int(np.cumprod(ready[::-1]).sum())
    revoke=int((ready[:-1]&~ready[1:]).sum())
    discrete=(4. if ok else -4.)-3.*min(3,revoke)
    residual=rt[n:].sum()-value+costs.sum()
    # Remove independently measured slew and body inclination costs before
    # isolating the terminal bonus. The walk verdict also affects its sign.
    change=np.diff(z["robust_targets"][n-1:,14:26],axis=0)
    other=-.002*np.square(change/.01).mean(axis=1).sum()
    other-=.01*np.maximum(0.,abs(brake[1:,4:6]).max(axis=1)-6.).sum()
    bonus=float(residual-other)
    require(abs(abs(bonus)-5.)<1.e-9,"terminal bonus mismatch")
    delta=penalties(r)
    starts=credit["start"]
    np.testing.assert_allclose(credit["returns"],np.cumsum(rt[::-1])[::-1][starts],atol=1.e-9)
    late=starts[starts>=n]
    statistic=dict(key=c["key"],n=n,stratum=c["stratum"],hold=hold,revoke=revoke,
                   bonus=bonus,stand_gate=discrete,duration=hold/25.,
                   motion_cost=hold/25.+discrete-value,other=other,landing_cost=costs.sum(),
                   registered=rt[n:].sum(),proposed=(rt[n:]-delta[n:]).sum(),early_cost=delta.sum(),
                   last_action=int(late[-1])-n if late.size else None,
                   last_action_cost=float(delta[late[-1]:].sum()) if late.size else None,
                   peak_82_99=float(np.linalg.norm(brake[82:100,17:20],axis=1).max()))
    return statistic


def audit(root):
    report={}
    for branch,stamp in BLOCKS.items():
        job=root/("jobs-"+branch)
        manifest=verify(job/"optimized")
        require(manifest["accepted"] and manifest["inputs"]["cases"]["."]["sha256"]==stamp,"wrong branch")
        data=job/"optimized/work/trials"
        receipt=json.loads((data/"receipt.json").read_text())["files"]
        scores=json.loads((job/"training-motion.json").read_text())
        records=report[branch]={}
        for name,s in scores.items():
            files=[data/"results"/(name+suffix) for suffix in (".npz",".credit.npz")]
            require(all(digest(p)==receipt[p.name] for p in files),"missing evidence")
            with np.load(files[0]) as z,np.load(files[1]) as credit:
                x=inspect(z,credit)
            x["status"]=s["status"]
            records[name]=x
        require(len(records)==120,"incomplete block")
    result=dict(scope="block one training, replay only",records=report)
    write_json(root/"quiet-audit.json",result)
    for k,items in report.items():
        for status in ("PASS","FAIL"):
            rows=[r for r in items.values() if r["status"]==status]
            print(k,status,len(rows),{f:round(float(np.mean([r[f] for r in rows])),4) for f in
                    ("registered","proposed","early_cost","last_action_cost")})


if __name__=="__main__":
    audit(Path(sys.argv[1]))
