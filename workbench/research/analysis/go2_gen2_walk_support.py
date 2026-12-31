"""Score the changed plant against repeatability controls, separately from policy credit."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .go2_gen2_ideal import STAND_FILE, STAND, GPU, NATIVE, verify, digest, require, write_json, rescore, inspect
from ..support.go2_gen2_ideal_plan import walk_support_plan
from ..experiments.go2_gen2_support import StaticSupport

PLAN="d4ae1af5983b5675ffeb29f375be6460876ca54657aca7b82811b162b0538b56"


def intervention(z,c,empty):
    n=len(z["write"])
    log=z["g2_support"]
    warm=c.get("settle",180)
    require(log.shape==(warm+n+1,17) and z["arm_log"].shape==(n,3,14)
            and np.isfinite(log).all(),"missing support trace")
    np.testing.assert_array_equal(z["g2_mass"],empty["mass"])
    np.testing.assert_array_equal(z["links"],empty["links"])
    np.testing.assert_array_equal(z["arm_joint_names"],empty["arm_names"])
    mode=c["gen2_walk_support"]
    require(mode in ("gravity","restore"),"unknown support mode")
    angles=z["rows"][:,4:7]
    direction=Rotation.from_euler("xyz",angles,degrees=True).inv().apply([0.,0.,1.])
    np.testing.assert_allclose(log[warm:,:3],direction,atol=2.e-6,rtol=0)
    request=log[:,3:]
    expected=log[:,:3]@z["g2_basis"].T if mode=="gravity" else np.zeros_like(request)
    np.testing.assert_allclose(request,expected,atol=1.e-9,rtol=0)
    # Recompute actual gravity moments from recorded link poses every fourth tick.
    model=StaticSupport(json.loads(str(empty["case"]))["robot_xml"],empty)
    gravity=np.stack([model.effort(p,q) for p,q in zip(z["pos"],z["quat"],strict=True)])
    phim=log[warm::4,:3]@z["g2_basis"].T
    np.testing.assert_allclose(phim,gravity,atol=2.e-5,rtol=0)
    commanded=request[warm:warm+n]
    observed=z["arm_log"][:,1]
    require(np.isfinite(observed).all(),"nonfinite motor readback")
    delta=abs(observed-commanded)
    return dict(peak_effort=float(abs(commanded).max()),readback_error=float(delta.max()),
                readback_confirmed=bool(np.all(delta<2e-5)),
                gravity_replay_error=float(abs(phim-gravity).max()),
                final_min_load=float(z["rows"][-100:,10:14].min()))


def diagnostic_protocol(old,new):
    """Only for offline replay. Never establish wire or release equivalence."""
    if old==new:
        return "identical"
    filename="elesim_protocol/contracts.py"
    require(set(old)==set(new) and [k for k in old if old[k]!=new[k]]==[filename]
            and old[filename]==dict(bytes=14679,sha256="bf50cb948b8a34f89f2dfed4b7759b78bce63e8abbf190d3e546e36e0dd909b2")
            and new[filename]==dict(bytes=14696,sha256="6b5d49eda1509e8b48dcb9c28023abb7958d9e09b1f1976dd347fa1b79bd018a"),
            "unexpected protocol delta")
    return "offline_only_planner_startup_description_changed"


def audit(root,registry):
    plan=registry/"walkload/plans/d2.json"
    cases=walk_support_plan()
    job=root/"jobs-walkload07"/"optimized"
    m=verify(job)
    prior=root/"jobs-ideal01"/"optimized"
    earlier=inspect(prior)
    ref=verify(prior)
    require(m["accepted"] and m["complete"] and m["executor"]["gpu_uuid"]==GPU
            and m["inputs"]["cases"]["."]["sha256"]==digest(plan)==PLAN
            and json.loads(plan.read_text())==cases,"walk plan")
    protocol=diagnostic_protocol(ref["inputs"]["protocol_source"],m["inputs"]["protocol_source"])
    for key in ("sim_source","model","sim_yaml","arm_camera","engine"):
        require(m["inputs"][key]==ref["inputs"][key],"different "+key)
    data=job/"work/trials"
    require(digest(STAND_FILE)==STAND and NATIVE in json.loads((data/"engine.json").read_text()).values(),
            "changed stand or engine")
    files=json.loads((data/"receipt.json").read_text())["files"]
    require(set(files)=={c["name"]+".npz" for c in cases} and len(files)==48,"missing trial")
    empty_job=root/"jobs-supportempty03"/"optimized"
    require(verify(empty_job)["accepted"],"support calibration")
    with np.load(empty_job/"work/trials/results/supportempty.npz") as archive:
        empty=dict(archive)
    with np.load(STAND_FILE) as archive:
        stand=dict(archive)
    result={tag:{} for tag in ("repeat","restore","gravity")}
    for c in cases:
        tag,name=c["name"].split("-",1)
        p=data/"results"/(c["name"]+".npz")
        require(digest(p)==files[p.name],"bad trial receipt")
        with np.load(p) as z:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==PLAN,
                    "changed registration")
            if tag=="repeat":
                with np.load(prior/"work/trials/results"/(name+".npz")) as a:
                    for key in ("rows","write","arm_log","stages","source"):
                        np.testing.assert_array_equal(z[key],a[key])
                detail=dict(matched=True)
            else:
                detail=intervention(z,c,empty)
        score=rescore(p,c,stand,"D2",windows=[(150,350)])
        result[tag][name]=dict(score=score,physics=detail,sha256=files[p.name],
                               prior_pass=earlier[name]["status"]=="PASS")
    write_json(job.parent/"walk-support.json",result)
    write_json(job.parent/"walk-comparison.json",dict(protocol=protocol,matched=len(result["repeat"])))
    for tag,panel in result.items():
        failed=[(k,x["score"]["reason"],x["score"]["first_violation"]) for k,x in panel.items()
                if x["score"]["status"]!="PASS"]
        print(tag,len(panel)-len(failed),len(panel),failed)
    return result


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:3]))
