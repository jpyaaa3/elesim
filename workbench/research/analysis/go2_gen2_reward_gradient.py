"""One-step sensitivity at fixed historical parents. No actor is exported."""
from pathlib import Path
import json
import sys

import numpy as np

from .go2_gen2_public_record import frozen
from .go2_gen2_screen import digest, require, verify
from ..experiments.go2_gen2_actor import read
from ..experiments.go2_robust_train import episode, gradient
from ..experiments.go2_robust_reward import labels, reward
from ..support.go2_gen2_criteria import criteria
from ..support.go2_gen2_screen import ALIGNED_BLOCKS


def direction(x,y):
    size = np.linalg.norm(x)
    require(size>0 and np.linalg.norm(y)>0,"no update")
    return dict(relative_change=float(np.linalg.norm(y-x)/size),
                cosine=float(np.vdot(x,y)/(size*np.linalg.norm(y))))


def audit(root,tag):
    job = root/("jobs-aligned16-"+tag)/"optimized"
    m = verify(job)
    require(m["accepted"] and m["inputs"]["cases"]["."]["sha256"]==ALIGNED_BLOCKS[tag],
            "unverified parent")
    folder = job/"work/trials"
    out = folder/"results"
    path = folder/"zero.npz"
    ledger = json.loads((out/(tag+".json")).read_text())
    records = []
    for j,item in enumerate(ledger):
        w,v,u = read(path,item["from_sha256"])
        require(u==j and item["batch"]==j,"wrong parent")
        original, before, after = [], [], []
        for row in item["trajectories"]:
            file = out/(row["name"]+".npz")
            require(digest(file)==row["sha256"],"trajectory hash")
            with np.load(file) as z:
                c = json.loads(str(z["case"]))
                require(c["robust"]["sha256"]==item["from_sha256"] and c["branch"]==tag,
                        "wrong trajectory branch")
                a = episode(z,w,v)
                original.append((c,a))
                rules = criteria(c)
                if c["tail"] != rules.tail:
                    continue
                require(not str(z["fault"]) and not a["empty"] and len(a["reward"])==c["tail"]+c["n"],
                        "incomplete trajectory")
                rt = reward(z["rows"], z["knee_z"], z["robust_targets"], fault=False,
                            horizon=len(a["reward"]),placement_phases=z["robust_phase"],rules=rules)
                credit = labels(a["options"],z["rl_index"],z["rows"],rt,fault=False)
                before.append((c,a))
                after.append((c,dict(a,reward=rt,**credit)))
        path = out/f"{tag}-v{j+1}.npz"
        actual,critic,count = read(path,item["to_sha256"])
        replay,replay_v,_ = gradient(original,w,v)
        np.testing.assert_allclose(replay,actual,rtol=0,atol=1e-10)
        np.testing.assert_allclose(replay_v,critic,rtol=0,atol=1e-9)
        require(count==j+1,"version")
        pairs = {(c["robust"]["noise"],c["robust"]["sign"]) for c,_ in before}
        require(len(pairs)==len(before) and all((n,-s) in pairs for n,s in pairs),"incomplete pair")
        old,_,_ = gradient(before,w,v)
        new,_,_ = gradient(after,w,v)
        # Restore individual episodes on both sides of a large change, keeping the
        # mate, sampled options, parent weights and all other returns fixed.
        influence = {}
        if np.linalg.norm(new-old) > .1*np.linalg.norm(old-w):
            for i,(c,_) in enumerate(before):
                reset = after.copy()
                reset[i] = before[i]
                isolated = before.copy()
                isolated[i] = after[i]
                restored,_,_ = gradient(reset,w,v)
                alone,_,_ = gradient(isolated,w,v)
                influence[c["name"]] = dict(restore=direction(old-w,restored-w),
                                             alone=direction(old-w,alone-w))
        records.append(dict(parent=u, influence=influence, paired=len(pairs)//2, excluded=len(original)-len(before),
                            **direction(old-w,new-w)))
    require(len(records)==3,"incomplete branch")
    return records


if __name__=="__main__":
    root=Path(sys.argv[1])
    result={tag:audit(root,tag) for tag in ALIGNED_BLOCKS}
    frozen(root/"reward-influence-v2.json",result)
    for tag,updates in result.items():
        for row in updates:
            if row["influence"]:
                print(tag,row["parent"],sorted(row["influence"].items(),
                      key=lambda pair:pair[1]["restore"]["relative_change"])[:2])
