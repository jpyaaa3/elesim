"""Leave one antithetic scene out of each frozen on-policy batch.

Positive alignment means the other scenes' proposed changes in mean gain
point in a similar direction on these observations. No motion verdict.
"""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_screen import require, digest
from .go2_gen2_public_record import frozen
from ..experiments.go2_gen2_actor import read
from ..experiments.go2_robust_actor import CHANNELS
from ..experiments.go2_robust_train import episode, gradient
from ..support.go2_gen2_screen import ALIGNED_BLOCKS


def consistency(batch, w, v):
    groups = {}
    for case, data in batch:
        groups.setdefault(case["robust"]["noise"], []).append((case,data))
    require(len(groups)>1 and all(len(g)==2 and {c["robust"]["sign"] for c,_ in g}=={-1,1}
                                  for g in groups.values()),"incomplete paired sample")
    report = []
    for noise, left in groups.items():
        right = [row for k,g in groups.items() if k!=noise for row in g]
        predicted = gradient(right,w,v)[0]-w
        observed = gradient(left,w,v)[0]-w
        rows = np.concatenate([d["options"] for _,d in left if not d["empty"]])
        signs = {}
        for i,name in enumerate(CHANNELS):
            x = rows[rows[:,1]==i,7:]
            if len(x):
                a,b = x@predicted[i], x@observed[i]
                denom = np.linalg.norm(a)*np.linalg.norm(b)
                if denom > 1.e-14:
                    signs[name] = float(a@b/denom)
        report.append(dict(noise=noise,name=left[0][0]["name"],alignment=signs))
    return report


def before_release(batch):
    """Diagnostic only. Remove the whole post-release suffix, never save an actor."""
    result=[]
    for c,data in batch:
        n=c["n"]
        require(not data["empty"] and len(data["reward"])==n+c["tail"]
                and not np.any(data["failure"]) and not np.any(data["timeout"]),
                "incomplete trajectory for suffix comparison")
        ticks=data["reward"].copy()
        ticks[n:]=0.
        returns=np.cumsum(ticks[::-1])[::-1][data["start"]]
        result.append((c,dict(data,reward=ticks,returns=returns,
                              advantage=returns-data["options"][:,6])))
    return result


def audit(root,tag):
    src=root/("jobs-aligned16-"+tag)/"optimized/work/trials"
    folder=src/"results"
    files=json.loads((src/"receipt.json").read_text())["files"]
    ledger=json.loads((folder/(tag+".json")).read_text())
    require(len(ledger)==3,"wrong block count")
    path=src/"zero.npz"
    results=[]
    for j,row in enumerate(ledger):
        w,v,u=read(path,row["from_sha256"])
        require(u==j and len(row["trajectories"])==40,"wrong batch")
        batch=[]
        for entry in row["trajectories"]:
            p=folder/(entry["name"]+".npz")
            require(digest(p)==files[p.name]==entry["sha256"],"bad trajectory")
            with np.load(p) as z:
                c=json.loads(str(z["case"]))
                require(c["branch"]==tag and c["train_block"]==j and
                        c["robust"]["sha256"]==row["from_sha256"],"wrong parent")
                batch.append((c,episode(z,w,v)))
        path=folder/f"{tag}-v{j+1}.npz"
        a,b,version=read(path,row["to_sha256"])
        actor,critic,stats=gradient(batch,w,v)
        require(version==j+1,"wrong update")
        for actual,expected in ((actor,a),(critic,b),(stats,row["statistics"])):
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-9)
        full=consistency(batch,w,v)
        short=consistency(before_release(batch),w,v)
        for x,y in zip(full,short,strict=True):
            require(x["noise"]==y["noise"],"unpaired comparison")
            x["before_release"]={k:s for k,s in y["alignment"].items() if k in CHANNELS[:3]}
        results.extend(full)
    return dict(training_only=True,branch=tag,rows=results)


if __name__=="__main__":
    root=Path(sys.argv[1])
    for tag in ALIGNED_BLOCKS:
        out=audit(root,tag)
        frozen(root/(tag+"-suffix.json"),out)
        print(tag,{ch:(sum(x["alignment"].get(ch,0)>0 for x in out["rows"]),
                       sum(ch in x["alignment"] for x in out["rows"])) for ch in CHANNELS},flush=True)
