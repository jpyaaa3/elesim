"""Check D2 motion with a prescribed, internally supported arm. No policy credit."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_ideal import GPU,NATIVE,STAND,STAND_FILE,verify,require,digest,write_json,rescore
from .go2_gen2_first import screen
from .go2_gen2_axis import delivery
from .go2_gen2_moving import rate_error,encoder_contrast
from .go2_gen2_walk_support import diagnostic_protocol
from ..support.go2_gen2_ideal_plan import moving_support_plan
from ..experiments.go2_gen2_arm_table import joint_series,compile_table,apply
from ..experiments.go2_gen2_physics import trajectory
from ..experiments.go2_gen2_support import StaticSupport


PLAN="b592841347ef5cb693deccc101341168cef4504662f72834adca460e3fafb411"


def rates(z,c):
    _,requested,_=joint_series(trajectory(c))
    actual=z["arm_log"][:,0]
    start=c.get("gen2_brake_sweep", {}).get("start", 0)
    half=start+c["gen2_probe"]["half_ticks"]
    end=min(len(requested),len(actual))
    out={"complete":end==len(requested)}
    if end>1:
        out["encoders"]=encoder_contrast(trajectory(c),z["arm_measured"],actual)
    for name,lo,hi in (("outward",start+1,half+1),("return",half+1,len(requested))):
        if lo<end:
            window=slice(lo,min(end,hi))
            out[name]=rate_error(requested[window],actual[window])
    return out


def passive_replay(mode, v, info):
    if mode in ("gravity","inverse"):
        return np.zeros_like(v)
    limits={"viscous":0,"carriage":2,"proximal":7,"friction":14}
    require(mode in limits and v.shape[-1]==14,"unregistered arm resistance")
    coulomb=np.where(np.arange(14)<limits[mode],info["frictionloss"],0.)
    return v*info["damping"]+np.sign(v)*coulomb


def filmed_gravity(z,xml,info,gravity,up):
    # Pose samples are AFTER writing q[k], but before the prescribed substeps.
    # The gravity map at k+1 uses q[k]. Keep the actual body orientation at k.
    model=StaticSupport(xml,info)
    ticks=np.arange(0,len(up)-1,4)
    p,q=z["pos"],z["quat"]
    require(len(p)==len(q)==len(up[::4]),"wrong film clock")
    measured=np.array([model.effort(p[k//4],q[k//4]) for k in ticks])
    correct=apply(gravity[ticks+1],up[ticks])
    np.testing.assert_allclose(measured,correct,atol=2.e-5,rtol=0.)
    return dict(samples=len(ticks),post_command_error=float(abs(measured-correct).max()),
                incoming_difference=float(abs(measured-apply(gravity[ticks],up[ticks])).max()))


def support(z,c,info):
    n=len(z["write"])
    warm=c.get("settle",180)
    mode=c["gen2_dynamic_support"]
    for k,key in (("mass","g2_mass"),("arm_names","arm_joint_names"),("links","links")):
        np.testing.assert_array_equal(info[k],z[key])
    q=trajectory(c)
    target=q[np.minimum(np.arange(n+1),len(q)-1)]
    np.testing.assert_array_equal(target[:-1],z["arm_target"])
    _,v,_=joint_series(target)
    np.testing.assert_array_equal(z["g2_motion"][:,:2],np.c_[np.arange(n),np.any(v[:-1],axis=1)])
    log=z["g2_support"]
    require(log.shape==(warm+n+1,17) and np.isfinite(log).all(),"invalid arm timing")
    up=Rotation.from_euler("xyz",z["rows"][:,4:7],degrees=True).inv().apply([0.,0.,1.])
    np.testing.assert_allclose(log[warm:,:3],up,atol=2.e-6,rtol=0)
    np.testing.assert_allclose(log[:warm,3:],log[:warm,:3]@z["g2_basis"].T,atol=1.e-9,rtol=0)
    # The 06 metrology run independently evaluated these coefficients on
    # actual link poses. Compare the complete support trace, including the tail.
    xml=json.loads(str(info["case"]))["robot_xml"]
    g,m=compile_table(xml,info,target)
    np.testing.assert_allclose(g[0],z["g2_basis"],atol=2.e-5,rtol=0)
    expected=apply(g,log[warm:,:3])
    if mode!="gravity":
        expected+=m
    expected+=passive_replay(mode,v,info)
    np.testing.assert_array_equal(z["g2_passive"],np.stack([info["damping"],info["frictionloss"]]))
    np.testing.assert_allclose(log[warm:,3:],expected,atol=1.e-9,rtol=0)
    observed=z["arm_log"][:,1]
    require(observed.shape==(n,14) and n>0 and np.isfinite(observed).all(),"missing servo sample")
    err=abs(observed-expected[:-1])
    return dict(max_effort_error=float(err.max()),readback=bool(err.max()<2.e-5),
                gravity_check=filmed_gravity(z,xml,info,g,log[warm:,:3]),
                commanded_ticks=int(np.any(v[:-1],axis=1).sum()))


def audit(root,registry):
    src=registry/"first/plans/d2.json"
    plan=registry/"motionload/plans/d2.json"
    cases=moving_support_plan(src)
    require(digest(plan)==PLAN and json.loads(plan.read_text())==cases,"unregistered motion panel")
    prior=root/"jobs-first01/optimized"
    screen(prior,src)
    ref=verify(prior)
    job=root/"jobs-motionload10/optimized"
    m=verify(job)
    data=job/"work/trials"
    require(m["complete"] and m["accepted"] and m["executor"]["gpu_uuid"]==GPU and
            m["inputs"]["cases"]["."]["sha256"]==PLAN and digest(STAND_FILE)==STAND and
            NATIVE in json.loads((data/"engine.json").read_text()).values(),"changed provenance")
    protocol=diagnostic_protocol(ref["inputs"]["protocol_source"],m["inputs"]["protocol_source"])
    for name in ("sim_source","model","sim_yaml","arm_camera","engine"):
        require(m["inputs"][name]==ref["inputs"][name],"changed "+name)
    files=json.loads((data/"receipt.json").read_text())["files"]
    require(len(files)==32 and set(files)=={c["name"]+".npz" for c in cases},"missing scene")
    base=root/"jobs-passiveempty09/optimized"
    require(verify(base)["accepted"],"missing passive coefficients")
    folder=base/"work/trials"
    p=folder/"results/passiveempty.npz"
    require(digest(p)==json.loads((folder/"receipt.json").read_text())["files"][p.name],"mass source")
    with np.load(p) as a, np.load(STAND_FILE) as b:
        info={k:a[k] for k in ("mass","links","arm_names","centers","tensors","case","damping","frictionloss")}
        stand=dict(b)
    report={}
    for c in cases:
        mode,name=c["name"].split("-",1)
        path=data/"results"/(c["name"]+".npz")
        require(digest(path)==files[path.name],"receipt")
        with np.load(path) as z:
            require(json.loads(str(z["case"]))==dict(c,boot=True) and str(z["plan_hash"])==PLAN,"case")
            if mode=="repeat":
                with np.load(prior/"work/trials/results"/(name+".npz")) as original:
                    for key in ("rows","write","arm_log","source","arm_measured","stages"):
                        np.testing.assert_array_equal(z[key],original[key])
                evidence=dict(repeated=True)
            else:
                evidence=support(z,c,info)
            report.setdefault(mode,{})[name]=dict(arm=delivery(c,z),physics=evidence,rates=rates(z,c),
                contacts=len(z["domain_contacts"]),score=rescore(path,c,stand,"D2"))
    write_json(job.parent/"motionload.json",report)
    write_json(job.parent/"motion-comparison.json",dict(protocol=protocol,matched=len(report["repeat"])))
    return report


if __name__=="__main__":
    for mode,panel in audit(*map(Path,sys.argv[1:])).items():
        print(mode,[(k,x["score"]["reason"],x["score"]["first_violation"]) for k,x in panel.items()
                    if x["score"]["status"]!="PASS" or not x["arm"]["reached"]
                    or not x["physics"].get("readback",True) or x["contacts"]])
