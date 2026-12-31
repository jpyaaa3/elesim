"""Summarize only previously audited, fully paired screens. No promotion."""
import json
from pathlib import Path
import sys
from statistics import median

from .go2_gen2_pair import require,digest,write_json
from .go2_gen2_shortlist import compare,ROLES

METRICS=("tracking_error","stable_tick","no_support_ticks","single_or_less_ticks",
         "brake_peak_mm","brake_slip_mm","brake_net_deg")


def matched(left,right):
    require(set(left)==set(right) and left,"missing paired result")
    wins=[]
    losses=[]
    shared=[]
    differences={}
    for key in sorted(left):
        a,b=left[key],right[key]
        for field in ("initial_hash","environment_hash","command_hash"):
            require(a[field]==b[field],"unmatched "+field)
        ok,prior=(r["status"]=="PASS" and r.get("arm_delivery",{}).get("reached",True) for r in (a,b))
        if ok and prior:
            shared.append(key)
            differences[key]={name:a[name]-b[name] for name in METRICS}
        elif ok:
            wins.append(key)
        elif prior:
            losses.append(key)
    summary={key:median(x[key] for x in differences.values()) for key in METRICS} if shared else {}
    return dict(recovered=wins,lost=losses,common=len(shared),delta_median=summary,delta=differences)


def audit(root,trial):
    job=root/("jobs-"+trial)
    scores=json.loads((job/"screen.json").read_text())
    report=compare(scores)
    roles={tag:{k:v[tag] for k,v in scores.items()} for tag in ROLES}
    terminal=trial in ("terminal01","terminal02")
    if terminal:
        previous=json.loads((root/"jobs-screen01/screen.json").read_text())
        compare(previous)
    rows=[]
    for tag,panel in sorted(roles.items()):
        current=report[tag]
        current["vs_base"]=matched(panel,roles["base"])
        current["issues"]={}
        for key,item in panel.items():
            path=job/"optimized/work/trials/results"/(tag+"-"+key+".npz")
            require(digest(path)==item["sha256"] and Path(item["raw"]).resolve()==path.resolve(),"missing raw")
            if key in current["failed"]:
                current["issues"][key]=[item["first_violation"],item["reason"] or "arm_delivery"]
            rows.append(dict(job=trial,case=key,role=tag,scope="public_screen",motion=item))
        if tag.startswith("dr"):
            for peer in ("off","nom"):
                current["vs_"+peer]=matched(panel,roles[peer+tag[2:]])
        if terminal:
            baseline={k:v[tag] for k,v in previous.items()}
            current["vs_undamped"]=matched(panel,baseline)
            actions={}
            for key,item in panel.items():
                require(baseline[key]["weights"]==item["weights"],"unmatched checkpoint")
                effect=item["damping"]
                if effect["ticks"]:
                    a,b=effect["after"],effect["before"]
                    require(a["first"]==item["first_stand"] and b["first"]==baseline[key]["first_stand"],
                            "stand onset mismatch")
                    actions[key]=dict(effect,angular_delta=a["angular_max"]-b["angular_max"],
                                      speed_delta=a["speed_max"]-b["speed_max"])
            current["damping"]=actions
    write_json(job/"paired-screen.json",report)
    dest=job/"scores.jsonl"
    content="".join(json.dumps(x,allow_nan=False)+"\n" for x in rows)
    if dest.exists():
        require(dest.read_text()==content,"conflicting screen evidence")
    else:
        with dest.open("x") as f:
            f.write(content)
    for tag,s in sorted(report.items()):
        print(tag,s["passed"],"lost",s["lost"],"recovered",s["recovered"],"unsafe",s["unsafe"],s.get("screen_only"))
    return report


if __name__=="__main__":
    audit(Path(sys.argv[1]),sys.argv[2])
