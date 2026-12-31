"""Raw diagnostic summary. Trim changes preparation, so no RL contribution credit."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


GROUPS = ("empty","tip","matched","cylinder")
COMMANDS = {"WQ","WE","SQ","SE","AQ","AE","DQ","DE"}
VARIANTS = ("carry17","front39","retry40","trim41")


def metrics(rows, release, pitch_ref):
    if rows.shape[1]!=59 or not np.array_equal(rows[:,0],np.arange(len(rows))):
        raise ValueError("broken physical clock")
    if not np.isfinite(rows).all() or not np.isin(rows[:,9],(0.,1.)).all():
        raise ValueError("invalid state")
    end = len(rows)-1
    if end>release+300:
        raise ValueError("unexpected observation window")
    hold=int(np.cumprod(rows[release+1:,9][::-1]).sum()) if end==release+300 else 0
    pitch=rows[:,5]-pitch_ref
    return dict(initial=bool(rows[0,9]),start_pitch_deg=float(pitch[0]),
                final_pitch_deg=float(pitch[-1]) if end==release+300 else None,
                deadline_pitch_deg=float(pitch[release+201]) if end>=release+201 else None,
                terminal_hold=hold,settled_ms=10*(301-hold) if hold else None)


def panel(root,variant,group,pitch_ref):
    folder=root/("jobs-"+variant+group)
    report=json.loads((folder/"carry.json").read_text())
    if report.get("promote") is not False or set(report["results"])!=COMMANDS:
        raise ValueError("not an eight-command diagnostic")
    records={}
    for path in sorted(folder.glob("optimized/work/trials/results/*.npz")):
        with np.load(path,allow_pickle=False) as z:
            case=json.loads(str(z["case"]))
            key=case["key"]
            record=report["results"][key]
            m=record["motion"]
            if (key in records or case["n"]!=385 or case["tail"]!=300
                    or path.stem!=case["name"] or sha256(path.read_bytes()).hexdigest()!=record["sha256"]):
                raise ValueError("unregistered static run")
            out=metrics(z["rows"],385,pitch_ref)
            if out["initial"]==any(label=="preparation" for _,label in m["violations"]):
                raise ValueError("inconsistent preparation")
            if record["passed"] and (not out["initial"] or out["terminal_hold"]<100 or m["violations"]
                    or m["fault"] or not record["evidence"]["bounded"]):
                raise ValueError("unexplained pass")
            if variant=="trim41" and "trim" not in record["evidence"]:
                raise ValueError("missing compensation replay")
            records[key]=dict(out,passed=record["passed"],roll=m["roll"],pitch=m["pitch"],
                              fault=m["fault"],violations=m["violations"],plan=str(z["plan_hash"]),
                              sha256=record["sha256"])
    if set(records)!=COMMANDS:
        raise ValueError("incomplete raw traces")
    return records


def summary(root,variant,pitch_ref):
    rows={g+"/"+k:v for g in GROUPS for k,v in panel(root,variant,g,pitch_ref).items()}
    return dict(passed=sum(x["passed"] for x in rows.values()),
                prepared=sum(x["initial"] for x in rows.values()),
                hold100=sum(x["terminal_hold"]>=100 for x in rows.values()),
                faults=[k for k,x in rows.items() if x["fault"]],records=rows)


if __name__=="__main__":
    root,ref,out=map(Path,sys.argv[1:4])
    if sha256(ref.read_bytes()).hexdigest()!="66f9c60c49e4184efc6c39d67ec5beceabe0044ec46b20a4f0f19790e77e7223":
        raise ValueError("changed reference")
    with np.load(ref) as z:
        pitch=float(np.rad2deg(z["rpy"][1]))
    reports={}
    for tag in VARIANTS:
        result=summary(root,tag,pitch)
        if reports:
            old=reports["carry17"]["records"]
            cur=result["records"]
            if any(old[k]["plan"]!=cur[k]["plan"] for k in cur):
                raise ValueError("changed environment")
            result["lost_vs_original"]=[k for k in cur if old[k]["passed"] and not cur[k]["passed"]]
            result["recovered_vs_original"]=[k for k in cur if not old[k]["passed"] and cur[k]["passed"]]
        reports[tag]=result
        print(tag,{k:v for k,v in result.items() if k!="records"})
    with out.open("x") as f:
        json.dump(dict(diagnostic_only=True,rl_credit=False,promotion=False,reports=reports),
                  f,allow_nan=False,indent=2)
