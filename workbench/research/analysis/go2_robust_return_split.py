"""Where does the training preference for a walking action originate?"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from .go2_robust_acceptance_registry import fingerprint, read, require
from ..experiments.go2_robust_context import matched, head


def split_pair(a, b, n):
    """Positive gap favors enabling. The transition into release is still walking."""
    options = []
    for x in (a,b):
        i, = x["experiment"]
        o = x["options"][i]
        start = int(o[0])
        require(start < n <= len(x["reward"]), "pair cannot cover the walking interval")
        first = float(x["reward"][start:n].sum())
        last = float(x["reward"][n:].sum())
        require(abs(first+last-x["returns"][i]) < 1.e-9, "reward attribution mismatch")
        options.append((o, first, last))
    options.sort(key=lambda t:t[0][2])
    (off, u, v), (on, w, z) = options
    require(off[2]==0 and on[2]==1 and off[0]==on[0] and off[1]==on[1]
            and np.array_equal(off[7:],on[7:]), "different intervention")
    return dict(head=head(int(on[1]), on[7:]), tick=int(on[0]), walk=w-u, brake=z-v,
                total=w-u+z-v, observation=on[7:].tolist())


def audit(folder):
    report = read(folder/"checks/training.json")
    def check(path):
        require(fingerprint(path)==report["files"][str(path.relative_to(folder.parent))],
                "training output changed")
        return path
    plan = read(check(folder/"plans"/(folder.name+".json")))
    by_name = {c["name"]:c for c in plan}
    pairs = defaultdict(list)
    for row in report["trials"]:
        case = by_name[row["case"]]
        if row["used"] and case["train_block"]==0:
            with np.load(check(folder/"results"/(case["name"]+".credit.npz")),allow_pickle=False) as z:
                pairs[case["robust"]["noise"]].append((case,dict(z)))
    out = []
    for key,pair in pairs.items():
        require(len(pair)==2 and matched(pair)[1]==["",""], "unmatched pair")
        (c,a),(_,b)=pair
        out.append(dict(pair=key,cmd=c["key"],n=c["n"],target=c["robust"]["explore"],
                        **split_pair(a,b,c["n"])))
    return out


def summary(rows):
    states = defaultdict(Counter)
    for r in rows:
        if r["total"]:
            states[r["head"],tuple(r["observation"])][np.sign(r["total"])] += 1
    return dict(pairs=len(rows), unique_states=len(states),
                conflicting_states=sum(len(x)>1 for x in states.values()),
                unavoidable_sign_errors=sum(min(x[-1],x[1]) for x in states.values()),
                stop_larger=sum(abs(r["brake"])>abs(r["walk"]) for r in rows),
                sign_flip=sum(r["walk"]*r["total"]<0. for r in rows),
                absolute_walk=sum(abs(r["walk"]) for r in rows),
                absolute_brake=sum(abs(r["brake"]) for r in rows))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("folders",nargs="+",type=Path)
    args=parser.parse_args()
    for folder in args.folders:
        rows=audit(folder)
        stats=summary(rows)
        print(folder.name,stats)
        (folder/"checks/return_split.json").write_text(
            json.dumps(dict(summary=stats,rows=rows),indent=2,allow_nan=False)+"\n")
