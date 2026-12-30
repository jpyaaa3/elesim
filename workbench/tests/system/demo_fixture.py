"""Non-actuating rehearsal peer. Only for the isolated exhibition trial graph."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
import math
import os
from pathlib import Path
import time

import yaml

from elesim_protocol import (
    CAPABILITY_GO2_SIT, CAPABILITY_MOTION_GO2, CAPABILITY_MOTION_ARM, CAPABILITY_ROBOT_STATE_MIRROR, DdsRuntimeSettings,
    CAPABILITY_STREAM_RGBD, DdsEncodedRgbdPublisher, EndpointDescriptor, PeerClient,
    MEDIA_KIND_RGBD, MEDIA_SECURITY_NONE, MEDIA_TRANSPORT_DDS, MediaStreamDescriptor,
    encoded_frame_from_rgbd,
)
from elesim_protocol.exhibition import MEASURED_ARM, SPORT_CAPABILITY, MAX_MEASUREMENT_AGE_S, demo_motion_body
from elesim_protocol.rgbd import RgbdFrame, RgbdIntrinsics


HOME = [-.12, 0., -math.radians(34.), math.radians(34.)]


def trial_settings():
    raw = yaml.safe_load(Path("/opt/elesim/config/runtime.installed.yaml").read_bytes())
    if (os.environ.get("ELESIM_DEMO_TRIAL") != "1" or raw["dds"]["system_id"] != "elesim_demo_trial"
            or raw["dds"]["domain_id"] != 43 or raw["runtime"]["endpoint_id"] != "pilot-main"):
        raise RuntimeError("Fixture requires a dedicated rehearsal Pilot")
    return DdsRuntimeSettings.from_mapping(raw["dds"], endpoint_id="robot-go2")


class Follower:
    def __init__(self, faults=()):
        self.lease = ""
        self.last = -1
        self.torque = False
        self.closed = False
        self.velocity = [0.] * 3
        self.move_until = 0.
        self.q = HOME[:]
        self.samples = deque(maxlen=20)
        self.count = 0
        self.worst_age = 0.
        self.faults = deque(faults)
        self.fault = ""
        self.index = 0
        self.until = 0.
        self.frame = None

    def receive(self, client, message):
        data = message.payload or {}
        if message.message_type == "lease_granted":
            if data["pilot_id"] != "pilot-main":
                raise RuntimeError("Unexpected controller in test network")
            self.lease = message.lease_id
            self.last = -1
            self.samples.clear()
            print("[fixture] lease opened", flush=True)
        elif message.message_type == "lease_revoked":
            self.lease = ""
            self.velocity = [0.] * 3
            print("[fixture] released", flush=True)
        elif message.message_type == "motion_command":
            ok, reason = self.apply(message)
            client.send("ack", target_id=message.source_id, lease_id=message.lease_id,
                        payload={"reply_to": message.message_id, "ok": ok, "reason": reason})

    def apply(self, msg):
        raw = msg.payload
        if raw["command"] == "estop":
            self.velocity = [0.] * 3
            self.torque = False
            return True, "fixture_estop"
        if (not self.lease or msg.lease_id != self.lease
                or msg.source_id != "pilot-main" or msg.seq <= self.last):
            return False, "fixture_route"
        self.last = msg.seq
        if raw["command"] == "torque_off":
            self.torque = False
            return True, "fixture_torque_off"
        body = demo_motion_body(raw)
        stamp = raw["demo_sample_s"]
        age = time.monotonic() - stamp
        if stamp not in self.samples or not 0 <= age <= MAX_MEASUREMENT_AGE_S:
            return False, "fixture_stale"
        self.worst_age = max(self.worst_age, age)
        if body["command"] == "torque_on":
            self.torque = True
        elif not self.torque and body.get("source") != "demo_sport":
            return False, "fixture_torque_off"
        if "q" in body:
            self.q = body["q"]
            self.count += 1
            if body["source"] == "manual_arm":
                self.index = 0
            else:
                self.index += 1
                if self.index == 45 and self.faults:
                    self.fault = self.faults.popleft()
                    self.until = time.monotonic()+1.1
                    print(f"[fixture] injected {self.fault} at goal {self.count}", flush=True)
        if "claw_closed" in body:
            self.closed = body["claw_closed"]
        if body.get("source") == "demo_sport":
            self.velocity = body.get("go2_vel", [0.]*3)
            self.move_until = time.monotonic() + .5
        if body.get("source") != "curobo" or self.count % 500 == 0:
            print(f"[fixture] {body} goals={self.count} max_age_ms={self.worst_age*1000:.1f}", flush=True)
        return True, "fixture_ok"

    def publish(self, client):
        stamp = time.monotonic()
        if stamp < self.until and self.fault == "silent":
            return
        wall = time.time()
        if stamp >= self.move_until:
            self.velocity = [0.] * 3
        vx, vy, wz = self.velocity
        state = dict(q=self.q, device="trial-no-hardware", q_source="measured",
                     lease_active=bool(self.lease), torque_enabled=self.torque, claw_closed=self.closed,
                     safety_fault="", measurement_time_s=wall, measurement_monotonic_s=stamp,
                     hardware_read_failures=0, go2_pose_source="measured",
                     imu_model={"id": "identity", "version": 1},
                     go2=dict(timestamp=wall, position=[0., 0., .32], rpy=[0.]*3,
                              leg_q=[0., .8, -1.6]*4, linear_velocity_body=[vx, vy, 0.],
                              angular_velocity=[0., 0., wz]),
                     motor_currents_ma={str(i): 0 for i in range(1, 5)},
                     motor_current_limits_ma={str(i): 4400 for i in range(1, 5)})
        if stamp < self.until and self.fault == "stale":
            state = self.frame
        else:
            self.frame = state
        if self.lease:
            self.samples.append(state["measurement_monotonic_s"])
            client.send("telemetry", target_id="pilot-main", lease_id=self.lease, payload=state)
        for peer in client.node.discover(role="sim", capability=CAPABILITY_ROBOT_STATE_MIRROR):
            client.send("telemetry", target_id=peer.identity.endpoint_id, payload=state)


def connect(stack, stereo):
    topics = {"rgbd": "/elesim/robot_go2/rgbd/frame", "rgbd_right": "/elesim/robot_go2/rgbd/right"}
    streams = {}
    capabilities = [CAPABILITY_MOTION_ARM, MEASURED_ARM, "demo.fixture.v1",
                    CAPABILITY_GO2_SIT, CAPABILITY_MOTION_GO2, SPORT_CAPABILITY]
    if stereo:
        capabilities.append(CAPABILITY_STREAM_RGBD)
        streams = {key: MediaStreamDescriptor(transport=MEDIA_TRANSPORT_DDS, media_kind=MEDIA_KIND_RGBD,
                   endpoint=value, security=MEDIA_SECURITY_NONE, format="encoded-rgbd-v1")
                   for key, value in topics.items()}
    settings = trial_settings()
    client = PeerClient(EndpointDescriptor("robot-go2", "robot", tuple(capabilities), streams=streams),
                        settings=settings)
    stack.callback(client.close)
    frames = []
    if stereo:
        import numpy as np
        intrinsics = RgbdIntrinsics(350., 350., 320., 240., 640, 480)
        boot = client.node.identity.boot_id
        for index, topic in enumerate(topics.values()):
            pub = DdsEncodedRgbdPublisher(topic, endpoint_id="robot-go2", boot_id=boot, settings=settings)
            stack.callback(pub.close)
            color = np.zeros((480, 640, 3), dtype=np.uint8)
            color[:, :, index*2] = 210
            color[::20, :, 1] = 185
            depth = None if index else np.full((480,640), 1500, dtype=np.uint16)
            local = RgbdFrame(color, depth, .001 if not index else 0., intrinsics, 1, time.time())
            frame = encoded_frame_from_rgbd(local, source_id="robot-go2", source_boot_id=boot)
            frames.append((pub,frame))
    return client, frames


def run(seconds, faults, stereo):
    stack = ExitStack()
    robot = Follower(faults)
    end, next_at = time.monotonic() + seconds, 0.
    try:
        client, frames = connect(stack, stereo)
        seq, next_frame = 0, 0.
        while time.monotonic() < end:
            client.heartbeat()
            for message in client.receive(timeout_ms=8):
                robot.receive(client, message)
            if robot.fault == "restart":
                stack.close()
                robot.fault = robot.lease = ""
                robot.torque = False
                robot.samples.clear()
                time.sleep(3.)
                client, frames = connect(stack, stereo)
                seq = 0
            if time.monotonic() >= next_at:
                robot.publish(client)
                next_at = time.monotonic() + .05
            if frames and time.monotonic() >= next_frame:
                seq += 1
                stamp = time.time()
                for publisher, frame in frames:
                    if not publisher.publish(replace(frame, seq=seq, ts=stamp)):
                        raise RuntimeError(publisher.last_drop_reason)
                next_frame = time.monotonic() + .08
    finally:
        stack.close()
        print(f"[fixture] {robot.count} goals max_age_ms={robot.worst_age*1000:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=120.)
    parser.add_argument("--faults", nargs="*", choices=("stale", "silent", "restart"), default=[])
    parser.add_argument("--stereo", action="store_true")
    args = parser.parse_args()
    run(args.seconds, args.faults, args.stereo)
