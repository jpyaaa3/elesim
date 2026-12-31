"""Join isolated DDS events to their offline physical replays without claiming live parity."""
import json
from pathlib import Path
import sys

import numpy as np

from elesim_protocol import SimMappingConfig
from elesim_sim.control_state import SimulationStateSource
from .go2_gen2_dds import collect
from .go2_gen2_stream import inspect
from .go2_gen2_pair import digest, require, verify, write_json

PHASES=("command_and_arm","controller","physics","contacts_and_restore","cycle")


def timing(rows):
    if not len(rows):
        return None
    ms=rows[:,-5:]
    require(np.all(ms>=0.) and np.isfinite(ms).all(), "invalid clock")
    np.testing.assert_allclose(ms[:,:4].sum(1),ms[:,4],atol=1e-6,rtol=0)
    def summary(v):
        p=np.percentile(v,[50,95,99,100])
        return dict(ticks=len(v),p50=p[0],p95=p[1],p99=p[2],maximum=p[3],
                    over_10ms=int((v>10).sum()))
    return {name:summary(v) for name,v in zip(PHASES,ms.T)}


def join(z, stream, name):
    rows,history=z["rows"],z["history"]
    origin=stream["events"][0]["t"]
    clock=0.
    sim=SimulationStateSource(SimMappingConfig(),clock=lambda:clock,home_gait_enabled=True)
    events=stream["events"]
    out=[]
    idx=0
    mismatch=[]
    for k,(r,h) in enumerate(zip(rows,history,strict=True)):
        begin=idx
        while idx<len(events) and events[idx]["tick"]==k:
            event=events[idx]
            clock=(event["t"]-origin)/1e9
            sim.apply_target(event["body"])
            require(json.loads(json.dumps(sim.gait_motion()))==event["effective"],"changed DDS payload")
            idx+=1
        require(idx>0,"missing first input")
        clock=k*.01
        u,request,seq,segment,circle=sim.gait_motion()
        if not (np.array_equal(u,r[18:21]) and seq==r[21] and h[0]==(request or "") and h[1]==(segment or "")):
            mismatch.append(k)
        last=events[idx-1]
        transition=k>0 and h[5]!=history[k-1,5]
        expires=(idx==begin and k>0 and h[0]=="" and history[k-1,0]!="")
        out.append(dict(run=name,tick=k,physics_end_ms=10*(k+1),
            arrivals=events[begin:idx],last_received_seq=last["seq"],
            target_seq=int(r[21]),source=last["source"],velocity=r[18:21].tolist(),
            request=h[0],segment=h[1],phase=h[2],mode=h[3],reason=h[4],
            no_refresh_request_end=bool(expires),writer=h[5],write_kind=h[6],inference=h[7],
            stage=h[8],fault_reason=h[9],writes=int(r[22]),transition=bool(transition),
            recovery=bool(r[24] or r[25]),fault=bool(r[23]),arm=z["arm"][k].tolist(),
            leg_output=z["output"][k].tolist(),load_n=r[14:18].tolist(),ms=r[-5:].tolist()))
    require(idx==len(events)==len({e["seq"] for e in events}),"unconsumed or repeated input")
    return out,mismatch


def audit(root,plan):
    job=root/"jobs-stream01"/"optimized"
    reports=inspect(job,plan)
    m=verify(job)
    data=job/"work/trials"
    sim=Path("payload/runtime/docker/sim/app")
    for name in ("elesim_sim/control_state.py","elesim_sim/simulation/genesis/control_state.py"):
        require(digest(sim/name)==m["inputs"]["sim_source"][name]["sha256"],"mailbox source")
    require(m["inputs"]["research"]["go2_gen2_stream.py"]["sha256"]==
            "07a05efbe40815f1d6a8c8ef82875e733ae92106baafc312ee562b67c8e68205","column layout")
    for c in json.loads(plan.read_text()):
        name=c["name"]
        source=root/("jobs-"+name.split("-")[0])
        stream=collect(source)
        require(stream==c["gen2_stream"],"changed DDS run")
        dm=verify(source)
        for key in ("sim_source","protocol_source"):
            require(dm["inputs"][key]==m["inputs"][key],"different "+key)
        raw=data/"results"/(name+".npz")
        with np.load(raw) as archive:
            z=dict(archive)
        trace,mismatch=join(z,stream,name)
        dest=job.parent/"timeline"/name
        dest.mkdir(parents=True,exist_ok=True)
        content="".join(json.dumps(x,allow_nan=False)+"\n" for x in trace)
        path=dest/"command_trace.jsonl"
        if path.exists():
            require(content==path.read_text(),"trace changed")
        else:
            with path.open("x") as f:
                f.write(content)
        rows=z["rows"]
        healthy=np.arange(len(rows)) < next((r["tick"] for r in trace if r["fault"]),len(rows))
        transitions=np.array([r["transition"] for r in trace])
        stamp=dict(run=name,scope="isolated DDS then offline replay",live=False,dt_ms=10,
            gpu=m["executor"]["gpu_uuid"],dds_manifest=digest(source/"manifest.json"),
            physical_manifest=digest(job/"manifest.json"),engine=json.loads((data/"engine.json").read_text()),
            plan=digest(plan),trial=digest(raw),trace=digest(path),timing_fields=PHASES,
            physical_timing_ms=dict(all=timing(rows),pre_fault=timing(rows[healthy]),
                    pre_fault_switch=timing(rows[healthy&transitions]),pre_fault_same=timing(rows[healthy&~transitions])))
        parity=dict(mailbox=stream["summary"],replayed_ticks=len(rows),first_mismatch=next(iter(mismatch),None),
                    mismatch_count=len(mismatch),fault_tick=reports[name]["first_fault"],
                    unknown=["live integrated latency","live motor authority","live contact response"],
                    integrated_pass=False)
        write_json(dest/"runtime_manifest.json",stamp)
        write_json(dest/"parity.json",parity)
        print(name,parity["first_mismatch"],parity["fault_tick"],stamp["physical_timing_ms"]["pre_fault"]["cycle"])
        require(not mismatch,"different effective commands")


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:3]))
