"""Exposed, zero-noise regression. Never include these cases in A/B."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from .go2_gen2_screen import screen, require, STAND_FILE
from .go2_gen2_public_record import frozen
from .go2_gen2_development import collect
from .go2_gen2_aligned import validate_inputs
from ..support.go2_gen2_retention import materialize


def detail(z, ref):
    c = json.loads(str(z["case"]))
    n = c["n"]
    r = z["rows"]
    feet = r[:,44:56].reshape(-1,4,3)
    rot = Rotation.from_euler("xyz",r[:,4:7],degrees=True).inv().as_matrix()
    local = np.einsum("tij,tfj->tfi",rot,feet-r[:,None,1:4])
    error = np.linalg.norm(local[:,:,:2]-ref["feet"][:,:2],axis=2)
    last = np.flatnonzero(error[n+1:].max(axis=1)>.01)
    k,i = np.unravel_index(r[:,28:32].argmax(),r[:,28:32].shape)
    return dict(last_xy_bad=int(last[-1]+1) if last.size else 0,
                mm_at_121=(error[n+121]*1000).tolist() if len(r)>n+121 else None,
                calf_max=float(r[k,28+i]),calf_tick=int(k),calf_leg=("FL","FR","RL","RR")[i])


def audit(root):
    trial = "history16"
    plans = root/trial/"plans"
    dest = root/("jobs-"+trial)
    validate_inputs(root,trial)
    require(json.loads((plans/"public.json").read_text())==materialize(root),"changed history")
    scores = screen(root,plans/"public.json",plans/"d2.json",trial)
    frozen(dest/"screen.json",scores)
    panels,report = collect(root,[trial],"public_history")
    reference = json.loads((root/"jobs-support16/stage-zero-motion.json").read_text())
    for panel in panels:
        tag = "dr"+str(panel.seed)
        require(reference["seeds"][tag]["bundle"]==panel.bundle,"changed policy")
    ref = dict(np.load(STAND_FILE))
    records = {}
    for key,data in scores.items():
        for tag,x in data.items():
            with np.load(x["raw"]) as z:
                records[key,tag] = dict(detail(z,ref),status=x["status"],hold=x.get("final_hold"),
                                        cause=x["reason"],first=x["first_violation"])
    report["details"] = {k:{t:records[k,t] for t in roles} for k,roles in scores.items()}
    report["scope"] = "exposed regression only"
    frozen(dest/"history.json",report)
    print({tag:r["passed"] for tag,r in report["seeds"].items()},report["stop"],flush=True)
    return not report["stop"]


if __name__=="__main__":
    sys.exit(0 if audit(Path(sys.argv[1])) else 2)
