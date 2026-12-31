"""Measure realized v2 residuals and paired motion. Does not grant promotion."""
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

from .go2_gen2_axis import delivery
from .go2_gen2_public_record import ROLES, frozen
from .go2_gen2_screen import STAND, STAND_FILE, digest, require, rescore
from .go2_robust_acceptance_contribution import contrast
from .go2_robust_acceptance_independent import _motion
from .go2_robust_acceptance_trials import LEG
from ..support.go2_gen2_criteria import registered
from ..support.go2_gen2_screen import ALIGNED_PANELS, resolve


def realized(rows, targets, release, *, dispatch=None):
    """Compare the two motor demands at identical measured state before every write."""
    require(len(rows) == len(targets)+1 and 0 < release < len(targets), "incomplete authority timeline")
    q, dq = rows[:-1,20:32], rows[:-1,32:44]
    low = np.clip(-23.5*(1+dq/30), -23.5, 0)
    high = np.clip(23.5*(1-dq/30), 0, 23.5)
    pos = targets[:,1] == 1

    def output(target):
        torque = np.clip(20*(target-q)-.5*dq, low, high)
        return np.where(pos[:,None], target, torque[:,LEG])

    delta = np.abs(output(targets[:,38:50])-output(targets[:,26:38])).max(axis=1)
    active = delta > 1e-8
    walking = np.arange(len(delta)) < release
    if dispatch is not None:
        # A Stand restart includes a second position-control interval before
        # final release. Count a blocked restart as braking until CTS resumes.
        require(dispatch.shape == (len(delta),6) and np.isfinite(dispatch).all()
                and np.array_equal(dispatch[:,0],np.arange(len(delta))), "dispatch timeline")
        age = dispatch[:,1]
        require(np.all((age>=-1)&(age==np.floor(age))) and not (age[release:]<0).any(),
                "invalid release age")
        walking = age == -1
        require(rows[:-1,56:59][walking].any(1).all(),"cruise during neutral")
    require(not pos[walking].any(), "position mode during cruise")
    masks = dict(walk=walking, decel=~walking & ~pos, landing=~walking & pos)
    return {phase:dict(ticks=int(mask.sum()), active=int((mask & active).sum()),
                       peak=float(delta[mask].max(initial=0)),unit="rad" if phase=="landing" else "Nm")
            for phase, mask in masks.items()}


def stats(sample, control):
    keys = ("tracking_error","stable_tick","unloaded_ms","brake_slip_mm","brake_peak_mm","brake_net_deg")
    lost, wins, pairs = [], [], []
    for k, x in sample.items():
        y = control[k]
        if x["passed"] and y["passed"]:
            pairs.append({field:x[field]-y[field] for field in keys})
        elif y["passed"]:
            lost.append(k)
        elif x["passed"]:
            wins.append(k)
    return dict(lost=lost, recovered=wins, common=len(pairs),
                median_delta={k:median(row[k] for row in pairs) for k in keys} if pairs else {},
                worst_delta={k:max(row[k] for row in pairs) for k in keys} if pairs else {})


def inspect(root, trial):
    public = root/trial/"plans/public.json"
    require(digest(public)==ALIGNED_PANELS[trial] and digest(STAND_FILE)==STAND,"changed panel or Stand")
    weights = {k:digest(Path(v)) for k,v in resolve(root/trial).items()}
    return compare(root, trial, weights)


def compare(root, trial, weights, transport=None, *, previous=False):
    labels = set(ROLES)
    if previous:
        labels.update(("prev226101","prev226102"))
    public = root/trial/"plans/public.json"
    plans = root/trial/"plans/d2.json"
    plan_hash = digest(plans)
    planned = {c["name"]: c for c in json.loads(plans.read_text())}
    with np.load(STAND_FILE) as raw:
        ref = dict(raw)
    data = root/("jobs-"+trial)/"optimized/work/trials"
    files = json.loads((data/"receipt.json").read_text())["files"]
    cases = json.loads(public.read_text())
    require(len(files)==len(cases)*len(labels)==len(planned),"missing roles")
    groups = {}
    for raw in cases:
        c = registered(raw)
        key = c["name"]
        group = c.get("stratum",key.split("-")[0])
        records = groups.setdefault(group,{t:{} for t in labels})
        paths = {}
        for tag in sorted(labels):
            name=tag+"-"+key
            path=paths[tag]=data/"results"/(name+".npz")
            require(digest(path)==files[path.name],"changed record")
            role = "D2" if tag=="base" else "off" if tag.startswith("off") else "candidate"
            x = rescore(path,c,ref,role,v2=True)
            with np.load(path) as z:
                actual=json.loads(str(z["case"]))
                require(actual==dict(planned[name],boot=True) and str(z["plan_hash"])==plan_hash,
                        "unregistered execution")
                require(actual.get("gain",1.)==1. and "physical" not in actual, "unsupported gain")
                _motion(z,c,x,ref)
                rows=z["rows"]
                x["unloaded_ms"]=int((rows[1:,10:14].sum(axis=1)<1.).sum())*10
                if transport is None:
                    require("gen2_carry" not in c, "missing transport measurement")
                    x["reached"]=delivery(c,z)["reached"] if c.get("dynamic") else True
                else:
                    x["transport"]=transport(z,c,tag,ref)
                    x["reached"]=x["transport"]["bounded"]
                x["passed"]=x["status"]=="PASS" and bool(x["reached"])
                if role != "D2":
                    parent="dr"+tag[3:] if role=="off" else tag
                    require(str(z["rl_checkpoint"])==weights[parent],"checkpoint mismatch")
                    if x["execution"]=="finished":
                        dispatch=z["gen2_dispatch"] if c.get("gen2_restart")=="stand" else None
                        x["authority"]=realized(rows,z["robust_targets"],c["n"],dispatch=dispatch)
                        if role=="off":
                            require(not any(y["active"] for y in x["authority"].values()),"active off")
                records[tag][key]=dict(x,sha256=files[path.name])
        for pin in ("initial_hash","environment_hash","command_hash"):
            require(len({r[key][pin] for r in records.values()})==1,"unmatched "+pin)
        for seed in ("226101","226102"):
            tag="dr"+seed
            with np.load(paths[tag]) as a,np.load(paths["off"+seed]) as b,np.load(paths["base"]) as d:
                records[tag][key]["effect"]=contrast(a,b,role="off")
                for field in ("rows","write"):
                    np.testing.assert_array_equal(b[field],d[field])
    result={}
    for group, roles in groups.items():
        result[group]={}
        for seed in ("226101","226102"):
            dr=roles["dr"+seed]
            result[group][seed]=dict(
                passed=sum(x["passed"] for x in dr.values()), total=len(dr),
                next_tick=sum(x["effect"]["next_tick"] for x in dr.values()),
                changed_load=sum(x["effect"]["load_changed"] for x in dr.values()),
                authority={phase:sum(x.get("authority",{}).get(phase,{}).get("active",0)>0
                                     for x in dr.values()) for phase in ("walk","decel","landing")},
                off=stats(dr,roles["off"+seed]),nominal=stats(dr,roles["nom"+seed]))
            if previous:
                result[group][seed]["previous"] = stats(dr, roles["prev"+seed])
    return dict(analysis_only=True,trial=trial,plan=plan_hash,weights=weights,summary=result,records=groups)


if __name__=="__main__":
    root=Path(sys.argv[1])
    trial=sys.argv[2]
    result=inspect(root,trial)
    frozen(root/(trial+"-credit-v2.json"),result)
    print(json.dumps(result["summary"],allow_nan=False))
