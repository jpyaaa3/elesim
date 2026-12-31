"""Causal motor contrast for four exposed cases. No stage or retention credit."""
import json
from pathlib import Path
import sys
import numpy as np

from .go2_gen2_axis import delivery
from .go2_gen2_public_record import frozen
from .go2_gen2_screen import GPU,NATIVE,STAND,STAND_FILE,digest,require,verify,replay,rescore
from .go2_gen2_terminal import replay_trace
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_trials import masked_requests
from ..support.go2_gen2_brake_masks import originals,registered,MASKS


def braking(z,n):
    rows=z["rows"]
    p=rows[n:]
    if not len(p):
        return None
    distance=1000*np.linalg.norm(p[:,1:3]-p[0,1:3],axis=1)
    return dict(peak_mm=float(distance.max()),peak_tick=int(n+distance.argmax()),
                release_loads=p[0,10:14].tolist(),release_speed=p[0,14:17].tolist(),
                trajectory_mm={str(k):float(distance[k]) for k in (12,24,29,48,80,120) if k<len(p)},
                roll=float(np.max(abs(p[:,4]))),pitch=float(np.max(abs(p[:,5]))),
                order=list(dict.fromkeys(str(ph) for ph in z["robust_phase"][n:] if ph.startswith("place_"))))


def onset(z,n,mask):
    raw=z["robust_policy_raw"]
    writes=z["write"]
    entry=int(z["entry"])
    require(entry>=n and mask in MASKS,"missing brake or invalid mask")
    start={"off_walk":0,"off_prebrake":n-48,"off_decel":n,"off_land":entry}[mask]
    # Only the first change is predictable without rerunning closed-loop physics.
    start+=start%2
    request,affected=masked_requests(raw,writes,n,mask)
    changed=np.flatnonzero(np.any(request!=z["robust_targets"][:,2:14],axis=1))
    require(bool(len(changed))==bool(len(affected)) and
            (not len(changed) or changed[0]==affected[0]>=start),"wrong mask onset")
    return start,int(changed[0]) if len(changed) else None


def compare(before,after,n,mask):
    effect=contrast(before,after,role=mask)
    start,expected=onset(before,n,mask)
    require(effect["first_request"]==expected,"unexpected intervention tick")
    np.testing.assert_array_equal(before["rows"][:start+1],after["rows"][:start+1])
    np.testing.assert_array_equal(before["write"][:start],after["write"][:start])
    return dict(first_eligible=start,effect=effect,brake=braking(after,n))


def check_job(root,trial):
    job=root/("jobs-"+trial)/"optimized"
    meta=verify(job)
    data=job/"work/trials"
    pin=digest(root/trial/"plans/d2.json")
    require(meta["accepted"] and meta["complete"] and meta["executor"]["gpu_uuid"]==GPU
            and meta["inputs"]["cases"]["."]["sha256"]==pin
            and NATIVE in json.loads((data/"engine.json").read_text()).values(),"unverified run")
    inputs={k:v for k,v in meta["inputs"].items() if k!="cases"}
    return data/"results",json.loads((data/"receipt.json").read_text())["files"],inputs,pin


def audit(root):
    weights=registered(root/"phase28")
    out,files,inputs,pin=check_job(root,"phase28")
    require(digest(STAND_FILE)==STAND,"changed stand")
    with np.load(STAND_FILE) as z:
        ref=dict(z)
    sources={}
    report={}
    seen=set()
    for trial,c in originals(root):
        if trial not in sources:
            sources[trial]=check_job(root,trial)
        src,prev,expected,original_pin=sources[trial]
        require(inputs==expected,"different physics, controller, or weights")
        tag=c["gen2_screen"]
        model=Path(weights[tag])
        name=c["name"]
        old=src/(name+".npz")
        require(digest(old)==prev[old.name] and digest(model)==c["robust"]["sha256"],"changed original")
        record=report[name]=dict(source=trial,sha256=prev[old.name],masks={})
        with np.load(old) as before:
            require(json.loads(str(before["case"]))==dict(c,boot=True)
                    and str(before["plan_hash"])==original_pin,"changed control")
            record["brake"]=braking(before,c["n"])
            record["motion"]=rescore(old,c,ref,"candidate",v2=True)
            for mask in MASKS:
                case=dict(c,name=mask+"-"+name,ablate=mask)
                p=out/(case["name"]+".npz")
                require(digest(p)==files[p.name] and p.name not in seen,"missing or duplicate mask")
                seen.add(p.name)
                with np.load(p) as z:
                    require(json.loads(str(z["case"]))==dict(case,boot=True)
                            and str(z["plan_hash"])==pin and str(z["rl_checkpoint"])==digest(model),
                            "unregistered mask")
                    replay(z,model,ref["feet"])
                    rec=compare(before,z,c["n"],mask)
                    rec.update(sha256=files[p.name],motion=rescore(p,c,ref,mask,v2=True))
                    if not str(z["fault"]):
                        rec["terminal"]=replay_trace(z,ref)
                        if c.get("dynamic"):
                            rec["arm"]=delivery(c,z)
                    record["masks"][mask]=rec
    require(len(seen)==32 and seen==set(files),"incomplete coverage")
    frozen(out.parents[3]/"phase28.json",dict(exposed=True,promotion=False,results=report))
    return report


if __name__=="__main__":
    print(len(audit(Path(sys.argv[1]))))
