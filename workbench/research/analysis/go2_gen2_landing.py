"""Reconstruct swing and stance blend from measurements on both D2 branches."""
from pathlib import Path
import sys
import json

import numpy as np
from .go2_gen2_last_contact import sample
from .go2_gen2_restart import (STAND,STAND_FILE,require,digest,measure,solver_audit,
                               write_json,load_runs,commanded,restart_panel)
from ..experiments.go2_gen2_landing import LoadedFinish,Landing,BrakedLanding
from ..support.go2_gen2_route_plan import landing_panel


def replay(z,ref,*,shadow=False,glide=False):
    case=json.loads(str(z["case"]))
    n=case["n"]
    rows,writes=z["rows"],z["write"]
    require(np.array_equal(rows[:,56:59],commanded(case,len(rows)-1)),"effective commands")
    out=dict(fault=str(z["fault"]),release=n,changes=[],touchdown=[])
    if out["fault"]:
        return out
    require(all(solver_audit(z,case,writes)),"motor ownership")
    if not shadow:
        out.update(measure(z,ref),recovery=int(rows[:,7].sum()))
    x,y,yaw=rows[n-1,56:59]
    if x or not y:
        return out
    require(abs(y)>=case["lateral_limit"] and not yaw and not case.get("lateral_support"),
            "expected full-speed lateral stop")
    active=shadow or case.get("gen2_landing",False)
    brake=glide or case.get("gen2_glide",False)
    finish=(BrakedLanding if brake else Landing if active else LoadedFinish)(ref,z["stand"])
    goals=writes[:,7:].copy()
    windows=[]
    for k in range(n+24,len(writes)):
        s=sample(rows[k])
        value=finish.command(s,z["trace"][k,15:27])
        if value is None:
            require(writes[k,1]==0,"missing CTS")
            continue
        require(writes[k,1]==1 and finish.phase==z["stages"][k] and not finish.fault,"landing phase")
        if not shadow:
            np.testing.assert_allclose(value,writes[k,7:],rtol=0.,atol=1.e-9)
        elif abs(value-writes[k,7:]).max()>1.e-9:
            out["changes"].append(k)
        goals[k]=value
        if finish.leg is not None and finish.step==finish.swing_ticks-2:
            windows.append((k,finish.leg,finish.phase))
    for start,i,phase in windows:
        exits=np.flatnonzero(z["stages"][start:]!=phase)
        if not exits.size or start+exits[0]>=len(writes):
            continue
        end=start+int(exits[0])
        delta=np.diff(goals[start:end+1,3*i:3*i+3],axis=0)
        out["touchdown"].append(dict(leg=int(i),start=start,end=end,
            peak_rad=float(abs(delta).max()),travel_rad=float(np.linalg.norm(delta,axis=1).sum()),
            last_rad=float(abs(delta[-1]).max()),end_load_n=float(rows[end,10+i])))
    if active:
        out["decisions"]=np.asarray(finish.decisions).tolist()
    if brake:
        trace=finish.brake.export()
        indices=np.flatnonzero(np.any(trace[:,15:27],axis=1))
        peak=float(np.abs(trace[:,15:27]).max(initial=0))
        require(peak<=.005000000001 and len(indices)<=16,"horizontal damping limits")
        out["pulse"]=dict(ticks=len(indices),peak_rad=peak)
    if not shadow:
        out["settle_speed"]=None
        ids=np.flatnonzero(z["stages"][n:]=="settle")
        if ids.size:
            out["settle_speed"]=float(np.linalg.norm(rows[n+ids[0],14:17]))
        out["speed_at_121"]=float(np.linalg.norm(rows[n+121,14:17]))
    return out


def audit(root,registry,shadow_only=False):
    source=registry/"route/plans/d2.json"
    prior=registry/"resume/plans/d2.json"
    new=registry/"landing/plans/d2.json"
    require(json.loads(prior.read_text())==restart_panel(source) and digest(STAND_FILE)==STAND,"prior")
    require(json.loads(new.read_text())==landing_panel(source),"landing registration")
    panels=(("route01",source),("resume08",prior)) if shadow_only else (("resume08",prior),("landing11",new))
    runs,protocol=load_runs(root,panels)
    if not shadow_only:
        require(protocol=="identical","changed protocol")
    with np.load(STAND_FILE) as z:
        ref=dict(z)
    results={}
    for c in restart_panel(source):
        if c["gen2_restart"]!="resume":
            continue
        name=c["name"]
        base=runs[name]
        item=results[name]=dict(before=replay(base,ref),shadow=replay(base,ref,shadow=True))
        if shadow_only:
            continue
        control=runs["control-"+name]
        new_run=runs["landing-"+name]
        for k in ("rows","write","arm_log","stages","source","gen2_dispatch"):
            np.testing.assert_array_equal(control[k],base[k])
        item["after"]=replay(new_run,ref)
        if item["after"]["fault"]:
            continue
        first=next(iter(item["shadow"]["changes"]),len(base["write"]))
        require(np.array_equal(base["rows"][:first+1],new_run["rows"][:first+1])
                and np.array_equal(base["write"][:first],new_run["write"][:first]),
                "early trajectory change")
        if first<len(base["write"]):
            require(np.any(base["write"][first,7:]!=new_run["write"][first,7:]),"no command change")
    job="jobs-resume08/landing-shadow.json" if shadow_only else "jobs-landing11/landing.json"
    write_json(root/job,results)
    return results


if __name__=="__main__":
    for name,item in audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]==["--shadow"]).items():
        print(name,item["shadow"]["changes"][:1],
              [(x.get("final_hold"),x.get("issues"),x.get("fault")) for k,x in item.items() if k!="shadow"])
