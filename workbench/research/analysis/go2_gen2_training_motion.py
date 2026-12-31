"""Rescore exploration rollouts. These measurements cannot promote a candidate."""
import json
from pathlib import Path
import sys
from collections import Counter

import numpy as np
from .go2_gen2_screen import STAND_FILE, rescore, write_json, replay, require
from .go2_gen2_train import inspect
from .go2_gen2_terminal import replay_trace
from .go2_gen2_walk_support import intervention
from .go2_gen2_motionload import support
from .go2_gen2_pair import verify, digest


def calibration(root, dynamic):
    job = root / ("jobs-passiveempty09" if dynamic else "jobs-supportempty03") / "optimized"
    require(verify(job)["accepted"], "missing arm calibration")
    folder = job / "work/trials"
    path = folder / "results" / ("passiveempty.npz" if dynamic else "supportempty.npz")
    receipt = json.loads((folder / "receipt.json").read_text())["files"]
    require(digest(path) == receipt[path.name], "changed calibration")
    keys = ["mass", "links", "arm_names", "centers", "case"]
    if dynamic:
        keys.extend(["tensors", "damping", "frictionloss"])
    with np.load(path) as z:
        return {key:z[key] for key in keys}


def audit(job, plan):
    gradient=inspect(job,plan)
    folder=job/"work/trials/results"
    expected=json.loads(plan.read_text())
    supported = any("gen2_terminal" in c or "gen2_walk_support" in c
                    or "gen2_dynamic_support" in c for c in expected)
    references = {}
    loaded = any("gen2_carry" in c for c in expected)
    if loaded:
        from .go2_gen2_carry import analyze
        from ..experiments.go2_gen2_credit_clock import contract
        require(all(c.get("stratum") in ("load_arm","load") and contract(c).name=="random"
                    for c in expected),"mixed training plants")
        baseline = job.parent.parent/"jobs-supporthugzero04/optimized"
        require(verify(baseline)["accepted"],"missing unloaded transport calibration")
        folder0 = baseline/"work/trials"
        p0 = folder0/"results/supporthugzero.npz"
        require(digest(p0)==json.loads((folder0/"receipt.json").read_text())["files"][p0.name],
                "changed unloaded calibration")
        with np.load(p0) as z:
            unloaded = {k:z[k] for k in ("mass","links","centers","tensors")}
        unloaded["resistance"] = calibration(job.parent.parent,True)
    if supported:
        require(all(c.get("gen2_terminal")=="angular135" for c in expected),
                "inconsistent training brake")
        for dynamic in {bool(c.get("dynamic")) for c in expected if "gen2_carry" not in c}:
            references[dynamic] = calibration(job.parent.parent, dynamic)
    with np.load(STAND_FILE) as z:
        stand=dict(z)
    out={}
    failures=[]
    replayed=0
    for c in expected:
        p=folder/(c["name"]+".npz")
        if not p.exists():
            continue
        with np.load(p) as z:
            rows=z["rows"]
            if c.get("stratum")=="arm_switch" or c.get("train_budget")==15360:
                from .go2_compound_score import commanded
                require(np.array_equal(rows[:,56:59],commanded(c,len(rows)-1)),"missing arm switch command")
            if len(rows)<=c["n"]+c["tail"] and not str(z["fault"]):
                result=dict(status="TRUNCATED",reason="budget_cut",ticks=len(rows)-1)
            else:
                paired = c.get("credit_version")==2
                result=rescore(p,c,stand,"candidate",v2=paired,training_clock=paired)
            result["stratum"]=c["stratum"]
            case=json.loads(str(z["case"]))
            parent=job/"work/trials"/Path(case["robust"]["path"]).relative_to("/bench/run/trials")
            replay(z,parent,stand["feet"])
            replayed+=1
            if supported:
                result["damping"] = replay_trace(z,stand)
                if loaded:
                    result["transport"] = analyze(z,case,unloaded)
                    require(result["transport"]["bounded"],"missing or unverified load exposure")
                    evidence = result["transport"]["arm"]
                elif c.get("dynamic"):
                    evidence = support(z,c,references[True])
                    require(evidence["readback"], "moving arm effort not delivered")
                else:
                    require(c.get("gen2_walk_support")=="gravity","unloaded training arm")
                    evidence = intervention(z,c,references[False])
                    require(evidence["readback_confirmed"], "Home arm effort not delivered")
                result["effort"] = evidence
            if c.get("dynamic"):
                target=np.asarray(c["gen2_probe"]["q"])
                actual=z["arm_measured"]
                axis=c["gen2_probe"]["axis"]
                measured=(actual[:,0],actual[:,1],actual[:,2:7].mean(1),actual[:,7:12].mean(1))[axis]
                tol=.002 if axis==0 else np.deg2rad(2.)/(5 if axis>1 else 1)
                require(np.array_equal(z["arm_target"],target[np.minimum(np.arange(len(actual)),len(target)-1)]),
                        "arm command changed")
                result.update(arm_track=bool(z["arm_tracking_ok"]),axis=axis,
                              span=float(np.ptp(measured)),desired_span=float(np.ptp(target[:,axis])),
                              reached=bool(len(actual)>=len(target) and
                                           abs(np.ptp(measured)-np.ptp(target[:,axis]))<=tol))
                if c.get("stratum")=="arm_switch":
                    axes=np.flatnonzero(np.ptp(target,axis=0)).tolist()
                    require(axes==c["gen2_probe"]["axes"] and axis in axes,"changed active axes")
                    spans=np.ptp(np.column_stack((actual[:,:2],actual[:,2:7].mean(1),
                                                  actual[:,7:12].mean(1))),axis=0)
                    limits=np.array([.002,*np.deg2rad([2.,.4,.4])])
                    result["axis_spans"]=spans.tolist()
                    result["reached"]=result["reached"] and bool(
                        np.all(abs(spans-np.ptp(target,axis=0))<=limits))
            if result["reason"]=="stand_revoked":
                k=result["first_violation"]
                row=rows[k]
                failures.append(dict(name=c["name"],key=c["key"],tick=k,age=k-c["n"],
                                     phase_before=z["robust_phase"][k-1].item(),
                                     min_load_n=float(row[10:14].min()),
                                     speed=float(np.linalg.norm(row[14:17])),
                                     angular=float(np.linalg.norm(row[17:20])),
                                     previous_delta=float(abs(z["robust_targets"][k-1,14:26]).max())))
            out[c["name"]]=result
    report=dict(gradient=gradient,counts=dict(Counter(v["status"] for v in out.values())),
                scope="exploration only", replayed=replayed,revoked=failures,
                arm_trials=sum("axis" in v for v in out.values()),
                arm_delivered=sum(v.get("reached",False) and v.get("arm_track",False) for v in out.values()))
    write_json(job.parent/"training-motion.json",out)
    write_json(job.parent/"training-audit.json",report)
    return report


if __name__=="__main__":
    report=audit(*map(Path,sys.argv[1:]))
    print(report["counts"],report["replayed"],report["arm_trials"],report["arm_delivered"])
