"""Inspect a demo deployment with the UI stopped. No control buttons or write RPCs.

Run only for an operator-approved connection test with the arm supported.
The UI identity is exclusive. Closing it can revoke a lease and request a stop.
"""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import time


def observe():
    from elesim_protocol.demo import MEASURED_ARM, TICKET_TTL_S
    from elesim_ui.config import load_config
    from elesim_ui.demo_session import DemoSession
    from elesim_ui.peer_runtime import UiPeerHub
    from elesim_ui.sim_session import SIMULATION_STREAMS, UiSimSession

    class Readback(DemoSession):
        def submit(self, operation, **fields):
            if operation != "view_snapshot" or fields.keys() - {"request_timeout_s", "displayed_ticket"}:
                raise ValueError("Only operator view snapshots are permitted")
            return super().submit(operation, **fields)

        def command(self, *args, **kwargs):
            raise RuntimeError("Motion disabled for the entire readback")

    cfg = load_config("/demo/runtime.yaml")
    if (cfg.dds.system_id, cfg.dds.domain_id, cfg.endpoint_id, cfg.pilot_id, cfg.sim_id) != (
            "elesim_demo", 42, "ui-main", "pilot-main", "sim-default"):
        raise ValueError("Expected the installed demo graph")
    with ExitStack() as stack:
        hub = UiPeerHub(endpoint_id=cfg.endpoint_id, settings=cfg.dds)
        stack.callback(hub.close)
        ui = Readback(ui_id=cfg.endpoint_id, pilot_id=cfg.pilot_id, peer=hub.channel("operator"),
                      pilot_stale_s=TICKET_TTL_S, snapshot_period_s=.05)
        stack.callback(ui.close)
        sim = UiSimSession(ui_id=cfg.endpoint_id, sim_id=cfg.sim_id, peer=hub.channel("sim"))
        stack.callback(sim.close)
        start = next_report = time.monotonic()
        received = set()
        frames = {s: set() for s in SIMULATION_STREAMS}
        seen = 0
        while time.monotonic() - start < 42:
            now = time.monotonic()
            peers = hub.discover(role="robot")
            if len(peers) > 1 or (peers and (peers[0].identity.endpoint_id != "robot-go2"
                    or MEASURED_ARM not in peers[0].descriptor.capabilities
                    or "demo.fixture.v1" in peers[0].descriptor.capabilities)):
                raise RuntimeError("Unrecognized Robot")
            link, data = ui.view()
            host = data.get("current_host_state")
            path = data.get("arm_trajectory", {})
            arm = path.get("arm_command", {})
            if (path.get("phase") not in {None, "idle", "cancelled", "completed", "failed"}
                    or path.get("sport_moving") or arm.get("torque") or getattr(host, "torque_enabled", False)):
                raise RuntimeError("Unexpected motion state during readback. Check locally.")
            stamp = getattr(host, "go2_base_timestamp_s", None)
            legs = getattr(host, "go2_leg_q", None)
            if link.pilot_online and arm.get("fresh"):
                seen += 1
            if (link.pilot_online and arm.get("fresh") and data.get("demo_ticket") and peers
                    and arm.get("owner") == cfg.pilot_id and arm.get("torque") is False
                    and data.get("active_endpoint") == "robot-go2" and len(legs or ()) == 12 and stamp):
                received.add(stamp)
            if sim.demo_mirror == "measured":
                for s in SIMULATION_STREAMS:
                    v = sim.frame_version(s)
                    if v is not None and sim.frame(s) is not None:
                        frames[s].add(v)
            if now >= next_report:
                row = dict(s=round(now-start, 1), pilot=link.pilot_online, robot=bool(peers),
                           arm=arm.get("measured"), current_ma=arm.get("currents"), limits=arm.get("limits"),
                           torque=arm.get("torque"), fault=getattr(host, "safety_fault", None),
                           base=getattr(host, "go2_base_pos", None), rpy=getattr(host, "go2_base_rpy", None),
                           legs=len(legs or ()), mirror=sim.demo_mirror, frames={s: len(a) for s,a in frames.items()},
                           fresh_views=seen, measured_samples=len(received), blocked=path.get("blocked") or link.last_error)
                print("[readback]", json.dumps(row), flush=True)
                next_report = now + 1.
            if now - start > 12 and len(received) >= 30 and min(map(len, frames.values())) >= 5:
                print("[readback] measured arm, Go2 and both updating mirror streams. No operator commands.", flush=True)
                return 0
            time.sleep(.05)
        print("[readback] incomplete. No operator commands.", flush=True)
        return 1


def launch():
    from installer.demo.containers import Services, bind
    from installer.demo.engine import invoke, output
    from installer.demo.ownership import Installation
    from installer.demo.site import Site

    class Monitor(Services):
        def _start(self, role, service, image_id):
            if role != "ui":
                raise ValueError("Only the UI role may observe")
            service["volumes"] = [m for m in service["volumes"] if m["target"] == "/demo"]
            service["volumes"].append(bind(Path(__file__).resolve(), "/readback.py"))
            service["entrypoint"] = ["/bin/bash", "-ec", "source /opt/ros/humble/setup.bash && "
                                     "source /opt/elesim/ros/install/setup.bash && "
                                     "exec python3 -Bu /readback.py"]
            service["command"] = []
            return super()._start(role, service, image_id)

    os.umask(0o077)
    inst = Installation(os.environ.get("ELESIM_DEMO_HOME", Path.home()/".local/share/elesim-demo"))
    with inst.lock():
        site = Site.load(inst.root/"site.yaml")
        services = Monitor(inst, inst.current())
        services.up(site, ["ui"])
        ident = services._owned("ui")["Id"]
    try:
        invoke([*services.docker, "logs", "-f", ident])
        return int(output([*services.docker, "wait", ident]))
    finally:
        with inst.lock():
            if services._owned("ui")["Id"] == ident:
                services.down(["ui"])


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("The readback accepts no commands")
    raise SystemExit(observe() if Path(__file__) == Path("/readback.py") else launch())
