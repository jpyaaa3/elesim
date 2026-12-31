"""Offline first position PD demand, before force limiting and solver integration."""
import json
from pathlib import Path
import sys

import numpy as np
from .go2_gen2_leg_authority import continuity
from .go2_gen2_screen import digest,require,STAND_FILE,STAND
from .go2_gen2_public_record import frozen
from .go2_robust_acceptance_trials import LEG,audit_targets


def measure(z,ref,role):
    c=json.loads(str(z["case"]))
    writes=z["write"]
    r=z["rows"]
    require(c["path"]=="D2" and not str(z["fault"]) and c.get("gain",1)==1
            and "physical" not in c and len(writes)==c["n"]+c["tail"],"wrong experiment")
    k=continuity(writes,z["source"],c["n"])
    audit_targets(z,c,role)
    kp=ref["kp"][LEG]
    kd=ref["kd"][LEG]
    q,dq=r[k,20:32][LEG],r[k,32:44][LEG]
    target=z["robust_targets"]
    before=writes[k-1,7:]
    after=kp*(writes[k,7:]-q)-kd*dq
    # Use the same two recorded states. Removing residuals here does not
    # predict the counterfactual robot motion; compare separate OFF runs.
    correction=kp*target[k,14:26][LEG]
    old_dq=r[k-1,32:44][LEG]
    old_pd=20*(target[k-1,26:38][LEG]-r[k-1,20:32][LEG])-.5*old_dq
    old=np.clip(old_pd,np.clip(-23.5*(1+old_dq/30),-23.5,0),np.clip(23.5*(1-old_dq/30),0,23.5))
    net=correction-(before-old)
    return dict(tick=k,delay=k-c["n"],phase=str(z["robust_phase"][k]),
                pd_jump_nm=float(abs(after-before).max()),residual_change_nm=float(abs(net).max()),
                prior_force_step_nm=float(abs(before-writes[k-2,7:]).max()),
                max_dq_step_rad_s=float(abs(r[k+1,32:44]-r[k,32:44]).max()))


def audit(root,split):
    require(digest(STAND_FILE)==STAND,"changed gains")
    ref=dict(np.load(STAND_FILE))
    records={}
    for i in range(4):
        job=root/f"jobs-dev16{split.lower()}{i}"
        scores=json.loads((job/"screen.json").read_text())
        require(len(scores)==16,"incomplete batch")
        for name,tags in scores.items():
            require(name.startswith(split+"-") and name not in records,"wrong split")
            row=records[name]={}
            for seed in ("226101","226102"):
                for role in ("dr","off"):
                    tag=role+seed
                    path=job/f"optimized/work/trials/results/{tag}-{name}.npz"
                    pin=digest(path)
                    require(pin==tags[tag]["sha256"],"changed file")
                    with np.load(path) as z:
                        row[tag]=dict(sha256=pin,**measure(z,ref,"on" if role=="dr" else "off"))
    return records


if __name__=="__main__":
    root=Path(sys.argv[1])
    split=sys.argv[2]
    records=audit(root,split)
    frozen(root/f"servo-edge-{split}.json",records)
    for tag in next(iter(records.values())):
        print(tag,max(records,key=lambda name:records[name][tag]["pd_jump_nm"]))
        for key in ("prior_force_step_nm","pd_jump_nm","residual_change_nm","max_dq_step_rad_s"):
            print(key,np.round(np.percentile([v[tag][key] for v in records.values()],[50,95,100]),4))
