"""Match request, leased motion and effective Sim stream before 100 Hz replay."""
from pathlib import Path
import json
import sys

from elesim_protocol import SimMappingConfig
from elesim_sim.control_state import SimulationStateSource
from workbench.tools.bench.runner import verify
from workbench.tools.bench.evidence import digest, write_json
from .go2_robust_acceptance_registry import require


def events(root, role):
    rows = [json.loads(s) for s in (root/(role+".jsonl")).read_text().splitlines()]
    require(rows and all(a['t']<=b['t'] for a,b in zip(rows,rows[1:])),role+" timestamps")
    return rows


def collect(run):
    m = verify(run)
    require(m["accepted"] and m["complete"],"failed run")
    root=run/"work/dds"
    ui,pilot,sim=[events(root,r) for r in ("ui","pilot","sim")]
    require(all(x["event"]=="submit" for x in ui),"UI error")
    inputs={r["request"]:r for r in ui}
    dispatch=[r for r in pilot if r["event"]=="dispatch"]
    sent=[r for r in pilot if r["event"]=="motion"]
    require(len(inputs)==len(ui)==len(dispatch)==len(sent) and
            set(inputs)=={r["request"] for r in sent}=={r["request"] for r in dispatch}
            and all(r["ok"] for r in dispatch),"dispatch gap")
    by_seq={r["seq"]:r for r in sent}
    require(len(by_seq)==len(sent),"duplicate motion sequence")
    state=SimulationStateSource(SimMappingConfig(),clock=lambda:clock,home_gait_enabled=True)
    rx=[]
    last=-1
    for x in sim:
        clock=x['t']/1e9
        if x["event"]=="receive":
            seq=x["seq"]
            require(x["lease_ok"] and x["source"]=="pilot-g2" and seq>last,"lease or order")
            last=seq
            tx=by_seq[seq]
            req=inputs[tx["request"]]
            require(tx["body"]==x["body"] and x["body"]["source"]!="manual_arm","wire changed")
            state.apply_target(x["body"])
            rx.append(dict(x,key=req["key"],request=tx["request"],ui_ns=req["t"],tx_return_ns=tx["t"]))
        effective=json.loads(json.dumps(state.gait_motion()))
        require(effective==x["effective"],f"mailbox mismatch {x} vs {effective}")
    require(rx and sim[-1]["effective"][:2]==[[0.,0.,0.],None],"missing expiry")
    missing=sorted(set(by_seq)-{r["seq"] for r in rx})
    start=rx[0]["t"]
    for r in rx:
        r["tick"]=(r["t"]-start+9999999)//10000000
    expiry=next(x for x in sim if x['t']>rx[-1]['t'] and x['effective'][1] is None)
    summary=dict(accepted=True,scope="DDS to Sim mailbox, no physics",manifest=digest(run/"manifest.json"),
        sent=len(sent),received=len(rx),missing=missing,expiry_ms=(expiry['t']-rx[-1]['t'])/1e6,
        duplicates_on_grid=len(rx)-len({r["tick"] for r in rx}))
    return dict(summary=summary,events=rx,steps=rx[-1]["tick"]+300)


if __name__=="__main__":
    job=Path(sys.argv[1])
    saved=collect(job)
    write_json(job.parent/(job.name+"-stream.json"),saved)
    print(saved["summary"])
