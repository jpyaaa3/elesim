"""Current frozen block on the original 32 stops. Never certifies the full goal."""
import json
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np

from .go2_gen2_screen import screen, require,digest,verify,write_json
from .go2_gen2_shortlist import compare,ROLES
from .go2_gen2_phase import phase
from .go2_gen2_screen_report import matched
from .go2_gen2_panels import Measurement,Panel,paired_motion
from ..support.go2_gen2_ideal_plan import ideal_plan


def damping_gate(previous, current):
    require(set(previous)==set(current),"different public panel")
    for key,row in current.items():
        require(set(row)==set(previous[key])==ROLES,"unpaired damping")
        for role,x in row.items():
            old=previous[key][role]
            for field in ("initial_hash","command_hash","environment_hash","weights"):
                require(x[field]==old[field],"unmatched "+field)
            require(old["status"]!="PASS" or x["status"]=="PASS","damping regression")
            if old["status"]!="PASS" and x["status"]=="PASS":
                d=x["damping"]
                require(d["ticks"]>0 and d["before"]["lost"] is not None
                        and d["after"]["lost"] is None and d["after"]["first"] is not None
                        and d["after"]["first"]<=d["before"]["first"]
                        and d["after"]["angular_max"]<d["before"]["angular_max"],
                        "delayed or unproven damping")


def inputs(root, terminal=False):
    check=root/("jobs-terminal02" if terminal else "jobs-screen01")
    current=json.loads((check/"screen.json").read_text())
    candidates=compare(current)
    if terminal:
        from .go2_gen2_screen_report import audit as validate
        validate(root,"terminal02")
        damping_gate(json.loads((root/"jobs-screen01/screen.json").read_text()),current)
    require(all(candidates["dr"+str(seed)]["screen_only"] for seed in (226101,226102)),
            "one or both candidates failed public screen")
    return candidates


def confirm_support(root,registry,scores):
    """Compare fixed-control commands through the first damping intervention."""
    from .go2_gen2_walk_support import audit as walk_audit
    reference=walk_audit(root,registry)["gravity"]
    require(set(scores)==set(reference),"unsupported public sample")
    lost=[]
    for key,roles in scores.items():
        row=roles["base"]
        p=root/"jobs-walkload07/optimized/work/trials/results"/("gravity-"+key+".npz")
        with np.load(p) as old,np.load(row["raw"]) as new:
            k=row["damping"]["first"]
            if k is None:
                k=len(old["write"])
                require(k==len(new["write"]),"different length without intervention")
            np.testing.assert_array_equal(old["rows"][:k+1],new["rows"][:k+1])
            np.testing.assert_array_equal(old["write"][:k],new["write"][:k])
        if reference[key]["score"]["status"]=="PASS" and row["status"]!="PASS":
            lost.append(key)
    return lost


def audit(root,public,terminal=False,supported=False):
    if supported:
        terminal=True
    inputs(root,terminal)
    trial="support12" if supported else "foundation02" if terminal else "foundation01"
    earlier=verify(root/("jobs-terminal02" if terminal else "jobs-screen01")/"optimized")
    job=root/("jobs-"+trial)
    m=verify(job/"optimized")
    require(set(m["inputs"])==set(earlier["inputs"]),"changed input list")
    for name,val in earlier["inputs"].items():
        if supported and name=="research":
            from ..support.go2_gen2_screen import SUPPORT_INPUTS
            old=verify(root/"jobs-walkload07/optimized")["inputs"]["research"]
            override={k:old[k] for k in SUPPORT_INPUTS}
            require(all(x["sha256"]==SUPPORT_INPUTS[k] for k,x in override.items())
                    and m["inputs"][name]=={**val,**override},"unexpected controller or arm source")
        elif name!="cases":
            require(m["inputs"][name]==val,"changed source, plant, engine or weights: "+name)
    scores=screen(root,public,root/trial/"plans/d2.json",trial)
    write_json(job/"screen.json",scores)
    plan=ideal_plan()
    lost=[]
    if supported:
        plan=[dict(c,gen2_walk_support="gravity") for c in plan]
        require(json.loads(public.read_text())==plan,"different supported scene")
        lost=confirm_support(root,public.parents[2],scores)
    require({c["name"] for c in plan}==set(scores) and all(set(x)==ROLES for x in scores.values()),
            "unpaired foundation")
    report=dict(roles={},phase={},motion_only=False,gravity_reference_losses=lost)
    groups={t:{k:v[t] for k,v in scores.items()} for t in ROLES}
    panels=[]
    for tag,items in sorted(groups.items()):
        summary=report["roles"][tag]=dict(passed=sum(x["status"]=="PASS" for x in items.values()),
            errors={k:[x["first_violation"],x["reason"]] for k,x in items.items() if x["status"]!="PASS"},
            vs_base=matched(items,groups["base"]))
        if not tag.startswith("dr"):
            continue
        seed=int(tag[2:])
        off=groups["off"+tag[2:]]
        summary["vs_off"]=matched(items,off)
        summary["vs_nominal"]=matched(items,groups["nom"+tag[2:]])
        summary["physical_changes"]=sum(x["effect"]["applied"] for x in items.values())
        summary["unconfirmed"]=[]
        scenes=[]
        records=report["phase"][tag]={}
        for c in plan:
            name=c["name"]
            x=items[name]
            with np.load(x["raw"]) as z:
                r=z["rows"]
                if len(r)>c["n"]:
                    records[name]=phase(r[:c["n"]+1,10:14])
                else:
                    summary["unconfirmed"].append(name)
                unsafe=int(np.count_nonzero(r[:,8]))
            valid=x["execution"]=="finished" and not x["fault"] and x["ticks"]==c["n"]+220
            scenes.append(Measurement(sha256(json.dumps(c,sort_keys=True).encode()).hexdigest(),c["key"],
                "home",x["sha256"],bool(valid),bool(x["solver_free"] and x["independent"]),
                max(x["roll"],x["pitch"]),x["recovery_ticks"],unsafe,tuple(x["stand_after_release"]),
                x["status"]=="PASS",groups["base"][name]["status"]=="PASS" or off[name]["status"]=="PASS"))
        weights={x["weights"] for x in items.values()}
        require(len(weights)==1,"mixed weights")
        panels.append(Panel(seed,"public",weights.pop(),tuple(scenes)))
    try:
        require(not lost,"fixed D2 lost a supported reference")
        paired_motion(0,panels,(226101,226102))
        require(all(report["roles"]["dr"+str(s)]["physical_changes"]>0 for s in (226101,226102)),
                "no measured policy effect")
        report["motion_only"]=True
    except ValueError as e:
        report["rejection"]=str(e)
    write_json(job/"foundation.json",report)
    return report


if __name__=="__main__":
    result=audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]==["--terminal"],sys.argv[3:]==["--supported"])
    print(result["motion_only"],result.get("rejection"))
    for tag,row in result["roles"].items():
        print(tag,row["passed"],row["errors"])
