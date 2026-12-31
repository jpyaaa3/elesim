"""Add only audited exploration records. Opposite noise is not an ablation."""
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_axis import delivery
from .go2_gen2_pair import require,digest,verify
from ..support.go2_gen2_screen import BLOCKS


def delta(u,v):
    k=min(len(u),len(v))
    indices=np.flatnonzero((u[:k]!=v[:k]).any(axis=1))
    return int(indices[0]) if indices.size else None


def collect(root,branch):
    job=root/("jobs-"+branch)
    m=verify(job/"optimized")
    require(m["accepted"] and m["inputs"]["cases"]["."]["sha256"]==BLOCKS[branch],"unregistered")
    audit=json.loads((job/"training-audit.json").read_text())
    scores=json.loads((job/"training-motion.json").read_text())
    folder=job/"optimized/work/trials/results"
    batches=json.loads((folder/(branch+".json")).read_text())
    seen=set()
    for step,batch in zip(audit["gradient"],batches,strict=True):
        require(batch["to_sha256"]==step["sha256"],"wrong update")
        pairs={}
        for row in batch["trajectories"]:
            name=row["name"]
            path=folder/(name+".npz")
            require(name not in seen and digest(path)==row["sha256"],"duplicate or changed raw")
            seen.add(name)
            with np.load(path) as z:
                c=json.loads(str(z["case"]))
                noise,sign=c["robust"]["noise"],c["robust"]["sign"]
                score=dict(scores[name])
                if c.get("dynamic"):
                    score["arm_delivery"]=delivery(c,z)
                require(sign in (-1,1) and sign not in pairs.setdefault(noise,{}),"repeated sign")
                record=dict(scope="exploration_only",job=branch,engine="optimized",case=name,
                            raw=str(path),digest=row["sha256"],direction=c["key"],noise=noise,sign=sign,
                            weights=batch["from_sha256"],motion=score)
                pairs[noise][sign]=record,z["rows"][:,1:56],z["write"][:,7:]
        for pair in pairs.values():
            if len(pair)==1:
                # No inferred response for an unmatched budget tail.
                yield dict(next(iter(pair.values()))[0],opposite_noise=None)
                continue
            (a,r,x),(b,s,y)=pair[1],pair[-1]
            act=delta(x,y)
            response=delta(r,s)
            require(response is None or (act is not None and response>act),"response precedes action")
            for record,other in ((a,b),(b,a)):
                yield dict(record,opposite_noise=dict(case=other["case"],first_write=act,first_response=response))
    require(seen==set(scores) and len(seen)==audit["replayed"],"missing scored trial")


def extend(root,branch):
    dest=root/"scores.jsonl"
    old=dest.read_text()
    items={r["case"]:r for r in map(json.loads,old.splitlines()) if r["job"]==branch}
    records=list(collect(root,branch))
    if items:
        require(items=={r["case"]:r for r in records},"changed audited records")
    else:
        new="".join(json.dumps(r,allow_nan=False)+"\n" for r in records)
        tmp=dest.with_suffix(".jsonl.next")
        with tmp.open("x") as f:
            require(old.endswith("\n") and dest.read_text()==old,"concurrent writer")
            f.write(old+new)
        tmp.replace(dest)
    print(branch,len(records),sum(bool(r["motion"].get("arm_delivery",{}).get("reached")) for r in records),
          sum(r["opposite_noise"] is not None and r["opposite_noise"]["first_response"] is not None for r in records))


if __name__=="__main__":
    for branch in sys.argv[2:]:
        extend(Path(sys.argv[1]),branch)
