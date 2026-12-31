"""Per-tick D2 leg writer continuity. No inference about hardware ownership."""
import json
from pathlib import Path
import sys
import numpy as np
from .go2_gen2_screen import digest,require
from .go2_gen2_public_record import frozen
from .go2_robust_acceptance_trials import audit_targets


def continuity(writes,sources,release):
    n=len(writes)
    require(writes.shape==(n,19) and sources.shape==(n,7) and 0<release<n
            and np.isfinite(writes).all(),"missing command")
    require((writes[:,0]==1).all() and not writes[:,2:7].any()
            and (sources==[2,0,-1,-1,-1,0,0]).all(),"lost D2 ownership or duplicate write")
    position=writes[:,1]
    edges=np.flatnonzero(np.diff(position))+1
    require(len(edges)==1 and edges[0]>=release and position[0]==0 and position[-1]==1,
            "unexpected torque/position sequence")
    return int(edges[0])


def inspect(root,split):
    rows={}
    for i in range(4):
        job=root/f"jobs-dev16{split.lower()}{i}"
        scores=json.loads((job/"screen.json").read_text())
        require(len(scores)==16,"incomplete batch")
        for case,tags in scores.items():
            require(case.startswith(split+"-") and case not in rows,"wrong split")
            rows[case]={}
            for tag in ("dr226101","dr226102"):
                path=job/f"optimized/work/trials/results/{tag}-{case}.npz"
                pin=digest(path)
                require(pin==tags[tag]["sha256"],"changed motion")
                with np.load(path) as z:
                    c=json.loads(str(z["case"]))
                    w=z["write"]
                    require(c["path"]=="D2" and not str(z["fault"]) and len(w)==c["n"]+c["tail"]
                            and z["rows"][-1,9]==1,"incomplete motion")
                    edge=continuity(w,z["source"],c["n"])
                    audit_targets(z,c,"on")
                    rows[case][tag]=dict(sha256=pin,ticks=len(w),force_ticks=edge,
                                         delay=edge-c["n"],position_ticks=len(w)-edge)
    return rows


if __name__=="__main__":
    root=Path(sys.argv[1])
    split=sys.argv[2]
    results=inspect(root,split)
    frozen(root/f"authority-{split}.json",results)
    for tag in ("dr226101","dr226102"):
        items=[s[tag] for s in results.values()]
        print(tag,len(items),{k:sum(x[k] for x in items) for k in ("ticks","force_ticks","position_ticks")},
              sorted({x["delay"] for x in items}))
