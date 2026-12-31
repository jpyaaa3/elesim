"""Public host probe for the Gen2 Pilot → Sim command boundary.

Run with the Pilot, Sim and protocol source roots on PYTHONPATH. Transport is
in-memory. No UI, lease, physics, motor, or DDS acceptance evidence is produced.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from types import SimpleNamespace

from elesim_pilot.connection import canonical_motion_payload
from elesim_pilot.pick.actions import ControlService
from elesim_pilot.pick.client import ControlClient
from elesim_protocol import SimMappingConfig, SimQ
from elesim_sim.control_state import SimulationStateSource

ZERO = (0., 0., 0.)
VELOCITY = {
    "W": (.8, 0., 0.), "S": (-.8, 0., 0.), "A": (0., .35, 0.), "D": (0., -.35, 0.),
    "WQ": (.8, 0., .8), "SE": (-.8, 0., -.8), "Q": (0., 0., .8), "E": (0., 0., -.8),
    "release": ZERO, "approach": (.18, 0., 0.), "park": ZERO,
}
SHIFT = {"Ctrl+W": "forward", "Ctrl+A": "left", "Ctrl+S": "backward", "Ctrl+D": "right"}


@dataclass(frozen=True)
class Event:
    ms: int
    action: str
    gait: str | None
    effective: str = "release"


def scenarios():
    yield "release", [
        Event(0, "W", "forward", "W"), Event(250, "W", "forward", "W"),
        Event(400, "release", "brake"), Event(901, "sample", "brake"),
        Event(950, "revoke", None),
    ]
    for key, gait in [("W", "forward"), ("WQ", None)]:
        yield "expiry-" + key, [
            Event(0, key, gait, key), Event(400, "slider", gait, key),
            Event(499, "sample", gait, key), Event(500, "sample", None),
        ]
    yield "rapid", [
        Event(0, "W", "forward", "W"), Event(150, "WQ", "brake", "WQ"),
        Event(300, "SE", "brake", "SE"), Event(450, "release", "brake"),
        Event(600, "D", "right", "D"),
    ]
    for moving in (False, True):
        events = []
        for i, (key, gait) in enumerate(zip("WASD", ("forward", "left", "backward", "right"))):
            events.append(Event(150*i, key, gait, key))
            if moving:
                events.append(Event(150*i+75, "slider" if i % 2 else "return", gait, key))
        yield "wasd-slider" if moving else "wasd", events
    yield "pivot", [Event(0, "Q", "ccw", "Q"), Event(150, "E", "cw", "E")]
    for key, shift in SHIFT.items():
        yield key, [Event(0, key, "shift_" + shift), Event(500, "sample", None)]
    yield "automatic", [Event(0, "approach", None, "approach"), Event(250, "park", None)]


def probe(name, events):
    clock_ms = 0
    state = SimulationStateSource(SimMappingConfig(), clock=lambda: clock_ms/1000, home_gait_enabled=True)
    client = ControlClient()
    service = SimpleNamespace(_sim_reset_lock=threading.RLock(), _sim_reset_in_progress=threading.Event(),
                              client=client)
    delivered = []

    def receive(message, *, force):
        body = canonical_motion_payload(message)
        if body["source"] == "manual_arm":
            raise ValueError("Robot-only route")
        state.apply_target(body)
        delivered.append(body)

    client.attach_sender(receive)
    sequence = 0
    for event in events:
        key = event.action
        clock_ms = event.ms
        delivered.clear()
        expected_source = None
        if key == "revoke":
            state.revoke_control()
        elif key in ("return", "slider"):
            # Synthetic arm traffic at the command mailbox only. No Pilot path approval.
            expected_source = "slider"
            q = SimQ(-.10 if key == "slider" else -.11, 0., -.3, .3)
            client.send_target_q(q, source=expected_source)
            if state.estimate_q() != q:
                raise ValueError("arm mailbox mismatch")
        elif key != "sample":
            shift = SHIFT.get(key)
            manual = key not in ("approach", "park")
            expected_source = "teleop-shift_" + shift if shift else ("go2_teleop" if manual else "target")
            vx, vy, wz = ZERO if shift else VELOCITY[key]
            ControlService.send_go2_velocity(service, vx=vx, vy=vy, wz=wz, teleop=manual, shift=shift)
            sequence += 1

        velocity, gait, seq, segment, circle = state.gait_motion()
        expected_segment = "teleop-" + event.gait if event.gait else None
        if ([p["source"] for p in delivered] != ([] if expected_source is None else [expected_source])
                or (velocity, gait, seq, segment, circle)
                != (VELOCITY[event.effective], event.gait, sequence, expected_segment, None)):
            raise ValueError(f"{name} {event}: {delivered}, {state.gait_motion()}")
        yield dict(scope="host_mailbox_only", scenario=name, clock_ms=clock_ms, action=key,
                   tx_sequence=client.tx_seq, payload=delivered[0] if delivered else None,
                   velocity=list(velocity), gait=gait, segment=segment, gait_sequence=seq)


def records():
    for name, events in scenarios():
        yield from probe(name, events)


if __name__ == "__main__":
    for record in records():
        print(json.dumps(record, allow_nan=False))
