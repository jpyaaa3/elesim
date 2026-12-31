"""Audit the two physical braking windows and fresh CTS admission independently."""
from pathlib import Path
import sys
import json
import numpy as np

from .go2_gen2_restart import dispatch_metrics
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import verify, digest, require, STAND_FILE, STAND, NATIVE, GPU, rescore
from .go2_gen2_terminal import replay_trace
from .go2_gen2_motionload import support, rates
from .go2_gen2_training_motion import calibration
from ..support.go2_gen2_criteria import criteria
from ..experiments.go2_gen2_restart_clock import restart_clock
from ..support.go2_gen2_full_stop import plan


def admission(c,rows,dispatch,write):
    a,b,end=restart_clock(c)
    require(len(rows)==end+c["tail"]+1 and len(write)==len(rows)-1,"restart horizon")
    require(dispatch.shape == (len(write), 6), "dispatch ticks")
    gain = np.asarray(c["scales"])
    expected = None
    if c.get("gen2_stage_two") is True:
        from ..experiments.go2_gen2_loaded_gait import TurnTracker
        from .go2_gen2_last_contact import sample

        # This controller freezes the tracker during both ramp and placement.
        # The first admitted tick after Stand continues its 48-sample history.
        tracker = TurnTracker()
        expected = np.zeros((len(write), 3))
        for k in np.flatnonzero(dispatch[:, 1] == -1):
            expected[k] = tracker.command(rows[k, 56:59], sample(rows[k])) * gain
    stats=dispatch_metrics(rows[:-1,56:59],dispatch,gain,expected)
    require([s["start"] for s in stats["segments"]]==[0,b],"restart command missing")
    intermediate,issues=criteria(c).restart(rows[a+1:b+1,9].astype(bool).tolist(),a)
    first=stats["segments"][1]["first"]
    if first is not None:
        require(first%2==0 and write[first,1]==0 and rows[first-4:first+1,9].all()
                and np.all(write[first:end,1]==0),"unconfirmed or interrupted restart")
    return dict(intermediate=intermediate,issues=issues,dispatch=stats,
                restarted_on_time=bool(not issues and first==b and not stats["blocked"]))


def audit(root):
    folder=root/"jobs-full22/optimized"
    m=verify(folder)
    path=root/"full22/plans/d2.json"
    data=folder/"work/trials"
    require(m["accepted"] and m["complete"] and m["executor"]["gpu_uuid"]==GPU
            and m["inputs"]["cases"]["."]["sha256"]==digest(path)
            and NATIVE in json.loads((data/"engine.json").read_text()).values()
            and digest(STAND_FILE)==STAND,"unverified experiment")
    cases=plan()
    pins=json.loads((data/"receipt.json").read_text())["files"]
    require(json.loads(path.read_text())==cases and set(pins)=={c["name"]+".npz" for c in cases},
            "changed restart plan")
    info=calibration(root,True)
    with np.load(STAND_FILE) as f:
        ref=dict(f)
    results={}
    for c in cases:
        p=data/"results"/(c["name"]+".npz")
        require(digest(p)==pins[p.name],"changed trial")
        motion=rescore(p,c,ref,"D2",v2=True)
        row=results[c["key"]]=dict(sha256=pins[p.name],motion=motion,passed=False)
        with np.load(p) as z:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and
                    str(z["plan_hash"])==digest(path),"changed controller")
            if str(z["fault"]):
                continue
            row.update(admission(c,z["rows"],z["gen2_dispatch"],z["write"]))
            row.update(damping=replay_trace(z,ref),torque=support(z,c,info),rates=rates(z,c))
            q=z["arm_measured"]
            span=q[200]-q[0]
            row.update(rail_mm=float(span[0]*1000),bend_deg=float(np.degrees(span[2:7].sum())))
            row["passed"]=bool(motion["status"]=="PASS" and motion["independent"] and motion["solver_free"]
                and row["restarted_on_time"] and bool(z["arm_tracking_ok"]) and not len(z["domain_contacts"])
                and row["torque"]["readback"] and row["rates"]["complete"]
                and abs(row["rail_mm"]-55)<=2 and abs(row["bend_deg"]-np.degrees(.55))<=2)
    frozen(folder.parent/"restart-v2.json",dict(public_only=True,promote=False,results=results))
    print([key for key,row in results.items() if not row["passed"]])


if __name__=="__main__":
    audit(Path(sys.argv[1]))
