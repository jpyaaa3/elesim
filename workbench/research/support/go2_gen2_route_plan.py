"""Reconstruct physical-time inputs for public translation probes from observed events."""
from pathlib import Path
import json

from workbench.research.experiments.go2_repair_evaluation import controller
from workbench.research.experiments.go2_compound_domains import certify_arm


def route(c, end=None):
    src=c["gen2_stream"]
    events=src["events"]
    switches=[]
    prev=None
    for e in events:
        if end is not None and e["tick"]>=end:
            break
        if e["body"]["source"]!="go2_teleop":
            raise ValueError("fixed-foot command has its own controller")
        cmd=e["effective"][0]
        if cmd!=prev:
            switches.append([e["tick"],cmd])
            prev=cmd
    if any(prev):
        if end is not None:
            raise ValueError("cut within motion")
        switches.append([events[-1]["tick"]+50,[0.,0.,0.]])
    n,zero=switches.pop()
    if any(zero) or switches[0][0]!=0:
        raise ValueError("missing start/stop")
    initial=switches.pop(0)[1]
    key=events[0]["key"]
    case=dict(name="route-"+c["name"],n=n,tail=220,cmd=initial,key=key,switch=switches,
              gen2_route=src["summary"]["manifest"],gen2_ideal=True,arm_diagnostics=True)
    if c["roll"]:
        if c["start"]:
            raise ValueError("roll reserved for independent WASD")
        case.pop("gen2_ideal")
        case.update(gen2_first=True,domain="gen2-arm",dynamic=True,
                    arm_certificate=certify_arm(),gen2_probe=dict(c["roll"],half_ticks=150))
    return controller(case,"D2")


def restart_panel(source):
    """Paired command replays with identical inputs and servo settings."""
    from hashlib import sha256
    raw=source.read_bytes()
    if sha256(raw).hexdigest()!="d44f470daee3f37a25f5f377a30cf0072079f9e64470ee10f4d7359ec99f5c96":
        raise ValueError("changed effective commands")
    return [dict(c,name=mode+"-"+c["name"],gen2_restart=mode)
            for c in json.loads(raw) for mode in ("repeat","resume")]


def landing_panel(source):
    """Match the accepted-command variant of each public rapid change."""
    return [dict(c,name=label+"-"+c["name"],**flag)
            for c in restart_panel(source) if c["gen2_restart"]=="resume"
            for label,flag in (("control",{}),("landing",dict(gen2_landing=True)))]


def plans(root):
    def read(job):
        return json.loads((root/job/"plans/d2.json").read_text())
    long=read("stream")
    result=[route(long[1],1074),route(long[0],177)]
    result.extend(route(c) for c in read("segments") if c["name"] not in ("shift","pivot","release"))
    return result


if __name__=="__main__":
    print(json.dumps(plans(Path("local/go2-gen2-1222g1")),allow_nan=False))


def glide_panel(source):
    """Keep the seven paired replays and repeat static-Home cases with gravity."""
    rows=[]
    for c in landing_panel(source):
        if not c.get("gen2_landing"):
            continue
        for label,arm in (("prior",{}),("gravity",dict(gen2_walk_support="gravity"))):
            if arm and not c.get("gen2_ideal"):
                continue
            for variant,flag in (("control",{}),("pulse",dict(gen2_glide=True))):
                rows.append(dict(c,name=f"{label}-{variant}-"+c["name"],**arm,**flag))
    return rows
