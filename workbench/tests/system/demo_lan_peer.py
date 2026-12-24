"""An operator snapshot echo for an isolated, private Desktop LAN trial."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import time

import yaml
from elesim_protocol import (
    CAPABILITY_OPERATOR_CONTROL, DdsRuntimeSettings, EndpointDescriptor,
    OperatorViewSnapshot, PeerClient,
)


def exchange(settings):
    if settings.domain_id != 43 or settings.system_id != "elesim_demo_trial":
        raise ValueError("Rehearsal only")
    peer = PeerClient(EndpointDescriptor("pilot-main", "pilot", (CAPABILITY_OPERATOR_CONTROL,)),
                      settings=settings)
    try:
        end = time.monotonic()+16
        count = 0
        while time.monotonic() < end:
            peer.heartbeat()
            for message in peer.receive(timeout_ms=20):
                if message.message_type != "operator_intent" or message.source_id != "ui-main":
                    continue
                payload = message.payload
                if payload["operation"] != "view_snapshot":
                    continue
                peer.send("operator_result", target_id=message.source_id,
                          payload={"request_id": payload["request_id"], "ok": True,
                                   "result": OperatorViewSnapshot({}, {"arm_trajectory": {
                                       "phase": "idle", "blocked": "Desktop LAN rehearsal",
                                   }}).to_payload()})
                count += 1
                if count == 10:
                    print("[desktop] 10 snapshot requests answered", flush=True)
                    return
        raise RuntimeError(f"Only {count} requests received from trial UI")
    finally:
        peer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--address")
    parser.add_argument("--desktop")
    args = parser.parse_args()
    if not args.address and not args.desktop:
        if os.environ.get("ELESIM_DEMO_TRIAL") != "1" or not os.environ.get("DEMO_EXTERNAL"):
            raise ValueError("Expected Desktop trial UI")
        raw = yaml.safe_load(Path("/demo/runtime.yaml").read_bytes())
        return exchange(DdsRuntimeSettings.from_mapping(raw["dds"], endpoint_id="pilot-main"))
    from installer.demo.site import Site, local_interface
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        site = path/"site.yaml"
        site.write_text(yaml.safe_dump(dict(network="lan", scenario="cylinder_100",
                          hosts=dict(ui=args.desktop, pilot=args.address, robot=args.address, sim=args.address))))
        graph = Site.load(site).rehearsal().graph("pilot", local_interface(args.address))
        conf = path/"cyclonedds.xml"
        conf.write_text(graph.xml())
        exchange(DdsRuntimeSettings(system_id="elesim_demo_trial", domain_id=graph.domain,
                    network_interface=graph.interface, vendor_config=str(conf),
                    discovery_mode="static", static_peers=graph.peers))


if __name__ == "__main__":
    main()
