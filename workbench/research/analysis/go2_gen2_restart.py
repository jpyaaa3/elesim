"""Replay the public command trace. Distinguish CTS ramp from fresh inference."""
import json
from pathlib import Path
import sys

import numpy as np

from .go2_gen2_ideal import STAND_FILE, STAND, write_json
from .go2_compound_score import commanded, solver_audit, velocity
from .go2_gen2_walk_support import diagnostic_protocol
from .go2_gen2_route import GPU, NATIVE, digest, measure, require, verify
from ..support.go2_gen2_route_plan import restart_panel


def dispatch_metrics(cmd, log, gain, expected=None):
    """Charge a request until a corresponding fresh CTS sample reaches the motor path."""
    n=len(cmd)
    require(log.shape==(n,6) and np.isfinite(log).all()
            and np.array_equal(log[:,0],np.arange(n)),"dispatch ticks")
    age,call=log[:,1:3].T
    require(np.all((age>=-1)&(age==np.floor(age))) and np.isin(call,[0,1]).all()
            and not call[1::2].any(),"control clock")
    free=age==-1
    require(np.all(call[free & (np.arange(n)%2==0)]==1),"missing live policy call")
    # The driver command fixes segment boundaries even when the walking
    # controller continuously corrects the target passed to CTS.
    if expected is None:
        expected = cmd * gain
    require(expected.shape == (n, 3) and np.isfinite(expected).all(), "invalid dispatch target")
    np.testing.assert_allclose(log[free,3:],expected[free],atol=1e-10,rtol=0)
    bounds=np.r_[0,np.flatnonzero(np.diff(cmd,axis=0).any(1))+1,n]
    result=[]
    for a,b in zip(bounds[:-1],bounds[1:]):
        if not cmd[a].any():
            continue
        hits=np.flatnonzero(free[a:b]&call[a:b].astype(bool))
        result.append(dict(start=int(a),end=int(b),first=int(a+hits[0]) if hits.size else None,
                           blocked=int((~free[a:b]).sum()),calls=int(len(hits))))
    return dict(active=int(cmd.any(1).sum()),blocked=sum(x["blocked"] for x in result),
                missed=sum(x["first"] is None for x in result),segments=result)


def compare(parent,repeat,resume,stand):
    for k in ("rows","write","arm_log","stages","source"):
        require(np.array_equal(parent[k],repeat[k]),"reference changed: "+k)
    result={}
    for mode,z in (("repeat",repeat),("resume",resume)):
        c=json.loads(str(z["case"]))
        r=z["rows"]
        n=len(z["write"])
        require(len(r)==n+1 and np.array_equal(r[:,56:59],commanded(c,n))
                and np.array_equal(r[:,56:59],parent["rows"][:len(r),56:59]),
                "different input timeline")
        record=result[mode]=dict(fault=str(z["fault"]),ticks=n)
        if record["fault"]:
            continue
        require(all(solver_audit(z,c,z["write"])),"motor source")
        record["dispatch"]=dispatch_metrics(r[:-1,56:59],z["gen2_dispatch"],np.asarray(c["scales"]))
        record["motion"]=measure(z,stand)
        v=velocity(r)
        for seg in record["dispatch"]["segments"]:
            a,b=seg["start"],seg["end"]
            window=v[max(a,b-50):b]
            seg.update(window_ticks=len(window),tail_mean=window.mean(0).tolist(),
                       target=r[a,56:59].tolist(),
                       mean_abs_yaw_rate=float(abs(window[:,2]).mean()))
    if result["resume"]["fault"]:
        return result
    cmd=repeat["rows"][:-1,56:59]
    tick,age=repeat["gen2_dispatch"][:,:2].T
    eligible=cmd.any(1)&(tick%2==0)&(age>0)&(age<24)
    start=int(np.argmax(eligible)) if eligible.any() else len(cmd)
    require(np.array_equal(repeat["rows"][:start+1],resume["rows"][:start+1])
            and np.array_equal(repeat["write"][:start],resume["write"][:start]),"early divergence")
    if start<len(cmd):
        require(np.array_equal(resume["gen2_dispatch"][start,1:3],[-1,1]),"ignored restart")
        diff=np.flatnonzero(np.any(repeat["write"][:,7:]!=resume["write"][:,7:],axis=1))
        require(diff.size and diff[0]==start,"restart did not reach leg command")
        result["first_motor_change"]=start
    return result


def load_runs(root,panels):
    runs={}
    for j,(trial,p) in enumerate(panels):
        job=root/("jobs-"+trial)/"optimized"
        m=verify(job)
        if j==0:
            baseline=m["inputs"]
        else:
            protocol=diagnostic_protocol(baseline["protocol_source"],m["inputs"]["protocol_source"])
            for field in ("sim_source","model","sim_yaml","arm_camera","engine"):
                require(m["inputs"][field]==baseline[field],"changed "+field)
        data=job/"work/trials"
        require(m["complete"] and m["accepted"] and m["executor"]["gpu_uuid"]==GPU
                and m["inputs"]["cases"]["."]["sha256"]==digest(p)
                and NATIVE in json.loads((data/"engine.json").read_text()).values(),"run provenance")
        files=json.loads((data/"receipt.json").read_text())["files"]
        cases=json.loads(p.read_text())
        require(set(files)=={x["name"]+".npz" for x in cases},"incomplete result set")
        for case in cases:
            path=data/"results"/(case["name"]+".npz")
            require(digest(path)==files[path.name],"bad receipt")
            with np.load(path) as z:
                require(json.loads(str(z["case"]))==dict(case,boot=True),"wrong commands")
                runs[case["name"]]=dict(z)
    return runs,protocol


def audit(root,registry):
    src=registry/"route/plans/d2.json"
    plan=registry/"resume/plans/d2.json"
    panel=restart_panel(src)
    require(json.loads(plan.read_text())==panel and digest(STAND_FILE)==STAND,"plan or stand")
    runs,protocol=load_runs(root,(("route01",src),("resume08",plan)))
    with np.load(STAND_FILE) as stand:
        report={x["name"]:compare(runs[x["name"]],runs["repeat-"+x["name"]],
                                  runs["resume-"+x["name"]],stand) for x in json.loads(src.read_text())}
    write_json(root/"jobs-resume08/restart.json",report)
    write_json(root/"jobs-resume08/restart-comparison.json",dict(protocol=protocol,matched=len(report)))
    return report


if __name__=="__main__":
    for name,data in audit(*map(Path,sys.argv[1:])).items():
        print(name,[(d["fault"] or (d["dispatch"]["blocked"],d["dispatch"]["missed"],
                                    d["motion"]["issues"])) for d in (data["repeat"],data["resume"])])
