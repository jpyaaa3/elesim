"""Compare reward functions on identical, measured, non-precision trajectories."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_public_record import frozen
from .go2_gen2_screen import digest, require
from ..experiments.go2_robust_reward import reward
from ..support.go2_gen2_criteria import criteria
from ..support.go2_gen2_screen import ALIGNED_BLOCKS


def comparison(z):
    c = json.loads(str(z["case"]))
    rules = criteria(c)
    horizon = c["n"] + c["tail"]
    rows = z["rows"]
    require(not c.get("push") and not c.get("events") and c["path"]=="D2"
            and c["robust"]["mode"]=="gen2", "unsupported intervention")
    if c["tail"] != rules.tail:
        return dict(excluded="unmeasured_tail")
    if len(rows) != horizon+1 or str(z["fault"]):
        return dict(excluded="incomplete")
    args = rows, z["knee_z"], z["robust_targets"]
    kw = dict(placement_phases=z["robust_phase"],fault=False,horizon=horizon)
    old = reward(*args, **kw)
    new = reward(*args, **kw, rules=rules)
    changed = np.flatnonzero(abs(old-new)>1e-9)
    mask = rows[c["n"]+1:,9].astype(bool)
    info, errors = rules.stand(mask.tolist())
    return dict(old=float(old.sum()),new=float(new.sum()),delta=float((new-old).sum()),
                stand_old=bool(info["final_hold"]>=100 and not np.any(mask[:-1]&~mask[1:])),
                stand_v2=not errors,hold=info["final_hold"],
                first_change=int(changed[0]+1) if len(changed) else None,
                last_bonus_delta=float(new[-1]-old[-1]),profile=rules.name)


def summary(rows):
    full = [x for x in rows.values() if "excluded" not in x]
    return dict(total=len(rows),complete=len(full),
                unmeasured=sum(x.get("excluded")=="unmeasured_tail" for x in rows.values()),
                incomplete=sum(x.get("excluded")=="incomplete" for x in rows.values()),
                recovered=sum(x["stand_v2"] and not x["stand_old"] for x in full),
                lost=sum(x["stand_old"] and not x["stand_v2"] for x in full),
                reordered=sum((x["old"]-y["old"])*(x["new"]-y["new"])<0
                              for name,x in rows.items() if "excluded" not in x and name.endswith("-1")
                              for y in [rows.get(name[:-1]+"-1",{})] if "old" in y),
                changed=sum(x["first_change"] is not None for x in full))


def audit(root, trial):
    folder = root/("jobs-"+trial)/"optimized/work/trials"
    pins = json.loads((folder/"receipt.json").read_text())["files"]
    training = trial.startswith("aligned16-")
    scores = {}
    for file, pin in pins.items():
        name = Path(file).stem
        if not file.endswith(".npz") or file.endswith(".credit.npz") or name.startswith("base-"):
            continue
        path = folder/"results"/file
        require(digest(path)==pin,"changed trajectory")
        with np.load(path) as z:
            if "case" not in z:
                require(training and name.startswith(trial[10:]+"-v"),"missing case")
                continue
            row = comparison(z)
            if training and "old" in row:
                credit = folder/"results"/(name+".credit.npz")
                require(digest(credit)==pins[credit.name],"changed old reward")
                with np.load(credit) as old:
                    np.testing.assert_allclose(old["reward"].sum(),row["old"],rtol=0,atol=1e-9)
            scores[name] = row
    require(scores,"empty panel")
    return dict(summary=summary(scores),scores=scores)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    trials = sys.argv[2:] or ["aligned16-"+k for k in ALIGNED_BLOCKS]
    for trial in trials:
        result = audit(root,trial)
        print(trial,result["summary"],flush=True)
        frozen(root/(trial+"-reward-compare.json"),result)
