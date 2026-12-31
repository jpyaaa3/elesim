"""Public three-process real-RMW command diagnostic. Excludes rendering and physics."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from elesim_protocol import (CAPABILITY_MOTION_ARM, CAPABILITY_MOTION_GO2, CAPABILITY_OPERATOR_CONTROL,
                             DdsRuntimeSettings, EndpointDescriptor, PeerClient, SimMappingConfig)

UI, PILOT, SIM = "ui-g2", "pilot-g2", "sim-g2"
KEYS = {"W":(.8,0.,0.),"WQ":(.8,0.,.8),"SE":(-.8,0.,-.8),"D":(0.,-.35,0.),
        "Q":(0.,0.,.8),"E":(0.,0.,-.8),"S":(-.8,0.,0.),"A":(0.,.35,0.),"release":(0.,0.,0.)}
STEPS = [("WQ",12),("release",2),("pause",2.),("W",12),("release",2),("pause",2.),
         ("W",9),("WQ",9),("SE",9),("release",2),("D",8),("release",2),("pause",2.),
         ("Q",8),("E",8),("release",2),("pause",2.),
         *[(d,n) for key in ("forward","backward","left","right")
           for d,n in ((key,6),("release",2),("pause",1.))],
         ("W",5),("A",5),("S",5),("D",5),("release",2),("pause",2.),
         ("W",12)]
SETTINGS = DdsRuntimeSettings(system_id="elesim_g2_bench",domain_id=177,
    rmw_implementation="rmw_cyclonedds_cpp",security_profile="trusted-network",heartbeat_timeout_s=4.)


def record(event, **kwargs):
    print(json.dumps(dict(t=time.monotonic_ns(),event=event,**kwargs),allow_nan=False),file=log,flush=True)


def ui():
    from elesim_ui.operator_session import OperatorSession
    session = OperatorSession(ui_id=UI,pilot_id=PILOT,settings=SETTINGS,snapshot_period_s=60.)
    try:
        while not (root/"ready").exists() or not session.status.dds_online:
            if time.monotonic()>deadline:
                raise TimeoutError(str(session.status))
            time.sleep(.05)
        time.sleep(1.)
        for key, count in STEPS:
            if key=="pause":
                time.sleep(count)
                continue
            for _ in range(count):
                vx,vy,wz=KEYS.get(key,KEYS["release"])
                req=session.submit("service_call","send_go2_velocity",vx=vx,vy=vy,wz=wz,
                    shift=key if key not in KEYS else None, on_error=lambda err:record("error",reason=str(err)))
                record("submit",key=key,request=req)
                session.dispatch_callbacks()
                time.sleep(.07)
        time.sleep(.95)
        session.dispatch_callbacks()
        (root/"done").touch()
    finally:
        session.close()


def pilot():
    from elesim_pilot.pick.client import ControlClient
    from elesim_pilot.pick.actions import ControlService
    from elesim_pilot.connection import canonical_motion_payload
    from elesim_pilot.operator import OperatorDispatcher
    peer=PeerClient(EndpointDescriptor(PILOT,"pilot",(CAPABILITY_OPERATOR_CONTROL,)),settings=SETTINGS)
    service=SimpleNamespace(client=ControlClient(),_sim_reset_lock=threading.RLock(),
                            _sim_reset_in_progress=threading.Event())
    service.send_go2_velocity=ControlService.send_go2_velocity.__get__(service)
    dispatcher=OperatorDispatcher(None,service)
    lease=""
    last=0.
    def transmit(message,*,force):
        body=canonical_motion_payload(message)
        if not lease or body.get("source")=="manual_arm":
            raise ValueError("invalid Sim route")
        result=peer.send("motion_command",target_id=SIM,lease_id=lease,payload=body)
        record("motion",request=request,seq=result.seq,body=body)
    service.client.attach_sender(transmit)
    try:
        while time.monotonic()<deadline and not (root/"done").exists():
            peer.heartbeat()
            if not lease and time.monotonic()-last>1. and peer.node.resolve(SIM):
                peer.send("select_target",payload={"target_id":SIM})
                last=time.monotonic()
            for msg in peer.receive(timeout_ms=10):
                if msg.message_type=="target_selected":
                    lease=msg.lease_id
                    record("selected",granted=bool(lease))
                    (root/"ready").touch()
                elif msg.message_type=="target_lost":
                    raise RuntimeError("motion lease lost")
                elif msg.message_type=="operator_intent":
                    request=msg.payload["request_id"]
                    if msg.payload["operation"]=="view_snapshot":
                        reply=dict(request_id=request,ok=False,error="snapshot outside diagnostic scope")
                    else:
                        reply=dispatcher.handle(msg.payload)
                        record("dispatch",request=request,ok=reply["ok"],error=reply.get("error"))
                    peer.send("operator_result",target_id=msg.source_id,payload=reply)
    finally:
        peer.close()


def sim():
    from elesim_sim.control_state import SimulationStateSource
    from elesim_sim.endpoint import SimEndpoint
    state=SimulationStateSource(SimMappingConfig(),home_gait_enabled=True)
    sink=SimEndpoint(endpoint_id=SIM,state=state,streams={})
    peer=PeerClient(EndpointDescriptor(SIM,"sim",(CAPABILITY_MOTION_ARM,CAPABILITY_MOTION_GO2)),settings=SETTINGS)
    try:
        while time.monotonic()<deadline and not (root/"done").exists():
            peer.heartbeat()
            for msg in peer.receive(timeout_ms=10):
                sink.handle_envelope(peer,msg)
                if msg.message_type=="motion_command":
                    record("receive",seq=msg.seq,lease_ok=bool(sink.active_lease and msg.lease_id==sink.active_lease),
                           source=msg.source_id,body=msg.payload,effective=state.gait_motion())
            record("sample",effective=state.gait_motion())
    finally:
        peer.close()


def parent():
    if set(os.listdir("/sys/class/net"))!={"lo"}:
        raise RuntimeError("expected isolated loopback")
    procs=[]
    try:
        for role in ("sim","pilot","ui"):
            procs.append(subprocess.Popen(["bash","-ec",
                'source /opt/ros/humble/setup.bash; source /opt/elesim/ros/install/setup.bash; exec "$@"',
                "dds",sys.executable,"-B",__file__,*sys.argv[1:],role]))
        while any(p.poll() is None for p in procs):
            if time.monotonic()>deadline or any(p.poll() not in (None,0) for p in procs):
                raise RuntimeError([p.poll() for p in procs])
            time.sleep(.1)
        if any(p.returncode for p in procs):
            raise RuntimeError([p.returncode for p in procs])
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=3)
    records=[json.loads(x) for p in root.glob("*.jsonl") for x in p.read_text().splitlines()]
    received=[r for r in records if r["event"]=="receive"]
    counts={k:sum(r["event"]==k for r in records) for k in ("submit","motion","dispatch","receive","error")}
    print(counts,flush=True)
    if not received or not all(x["lease_ok"] for x in received):
        raise RuntimeError("no valid leased stream")
    (root/"result.json").write_text(json.dumps(dict(accepted=True,scope="collection only",counts=counts)))


if __name__=="__main__":
    root=Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    deadline=time.monotonic()+60
    if len(sys.argv)==4:
        parent()
    else:
        role=sys.argv[4]
        if role in ("ui","pilot"):
            sys.path.insert(0,sys.argv[2 if role=="ui" else 3])
        with (root/(role+".jsonl")).open("x") as log:
            {"ui":ui,"pilot":pilot,"sim":sim}[role]()
