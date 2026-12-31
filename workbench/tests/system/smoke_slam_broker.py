"""Loopback Cyclone DDS smoke for a synthetic wrist camera and Pilot mapping.

Run as a module in an environment with the ROS 2 and EleSim ROSIDL overlays.
Only encoded image topics are created. All endpoints use separate ROS contexts
in this process. No discovery peer, motion lease or device is needed.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.session import Route, SlamSession
from elesim_pilot.slam.source import BrokerSource
from elesim_pilot.vision.perception_bridge.hand_eye import camera_world_transform
from elesim_pilot.vision.rgbd.edge import DdsRgbdRelay
from elesim_protocol import (
    DdsEncodedRgbdPublisher, DdsRuntimeSettings, RgbdFrame, RgbdIntrinsics,
    encoded_frame_from_rgbd, rgbd_from_encoded_frame,
)
from workbench.research.experiments.slam.room import Room, pose


# Humble already selects lo with ROS_LOCALHOST_ONLY. Listing it again
# causes CycloneDDS to refuse a duplicate interface.
_LOOPBACK = """<CycloneDDS><Domain><General>
<AllowMulticast>false</AllowMulticast></General><Discovery>
<ParticipantIndex>auto</ParticipantIndex><Peers><Peer address="127.0.0.1"/></Peers>
</Discovery></Domain></CycloneDDS>"""


def _frames(wrist, source, boot):
    room = Room(17)
    K = np.array([[260., 0., 159.5], [0., 260., 119.5], [0., 0., 1.]])
    for seq, roll in zip((1, 3, 4, 5, 6), (0., .02, .04, .06, .08)):
        q = (-.08, roll, 0., 0.)
        camera = camera_world_transform(wrist.arm.context, q, wrist.arm.mount,
                                        parent_frame=wrist.arm.parent_frame)
        bgr, depth = room.camera(camera, K, (240, 320))
        # Deliberately unrelated simulator pose. It must never seed estimation.
        frame = RgbdFrame(
            color_bgr=bgr, depth_raw=np.rint(depth * 1000).astype(np.uint16),
            depth_scale=.001, intrinsics=RgbdIntrinsics(260., 260., 159.5, 119.5, 320, 240),
            seq=seq, ts=1234. + seq / 8., arm_q=q, camera_world_origin=(30., -10., 80.),
            camera_world_look=(0., 0., 1.), camera_world_right=(1., 0., 0.))
        yield encoded_frame_from_rgbd(frame, source_id=source, source_boot_id=boot,
                                      color_codec="jpeg", depth_codec="png",
                                      calibration_id="c" * 64)


def _wait(session, source, condition, *, publish=None):
    # Both DDS hops use volatile best-effort depth 1. Repeat the same sample
    # while discovering readers, never advance based on a publisher's return.
    deadline = time.monotonic() + 12.
    retry = 0.
    while True:
        state = session.status()
        now = time.monotonic()
        if state["phase"] == "failed" or now > deadline:
            raise RuntimeError(f"SLAM {state['phase']} after {state['frames']} frames: "
                               f"{state['reason']!r}, source={source.diagnostics}")
        if condition(state):
            return state
        if publish is not None and now >= retry:
            if not publish():
                raise RuntimeError("encoded publication failed")
            retry = now + .2
        time.sleep(.01)


def _capture(session, source, writer, frames, laser=None):
    readers = {"rgbd": source}
    if laser is not None:
        readers["lidar"] = laser
    route = Route(source.source, source.boot, "sim", tuple(readers), readers.__getitem__)
    session.bind(route)
    session.start("auto" if laser is not None else "rgbd")
    for i, frame in enumerate(frames, 1):
        if i == 2:
            skipped = replace(frame, seq=2, ts=1234.25)
            if not writer.publish(replace(skipped, source_boot_id=uuid4().hex)):
                raise RuntimeError("could not publish stale boot probe")
            # Leave the old-boot sample a reader cycle before sending a second
            # invalid sample, this time without measured capture-time joints.
            time.sleep(.15)
            missing = replace(skipped, metadata=replace(frame.metadata, arm_q=None))
            _wait(session, source, lambda _: "arm_q" in source.diagnostics["last_error"],
                  publish=lambda: writer.publish(missing))
        if laser is not None and i == 1:
            state = _wait(session, source, lambda _: source.diagnostics["accepted"] == 1,
                          publish=lambda: writer.publish(frame))
            if state["frames"] or state["mode"] != "auto":
                raise AssertionError("published an unconstrained initial pose")
            continue
        _wait(session, source, lambda state: state["frames"] >= i,
              publish=lambda: writer.publish(frame))
    session.finish()
    state = _wait(session, source, lambda status: status["phase"] == "ready")
    if state["frames"] != len(frames) or not state["points"] or not state["path"]:
        raise AssertionError("incomplete map preview")
    if source.diagnostics["gaps"] != 1 or source.diagnostics["accepted"] != len(frames):
        raise AssertionError(source.diagnostics)


def _verify(directory, wrist, frames):
    meta, stream = read_recording(directory / "sensors")
    first = frames[0]
    if ((meta["source"], meta["boot"], meta["calibration"]) !=
            (first.source_id, first.source_boot_id, wrist.digest)):
        raise AssertionError("recording lost its source, boot or wrist calibration")
    camera = json.loads((directory / "camera.json").read_text())
    if camera["calibration"] != first.metadata.calibration_id:
        raise AssertionError("camera calibration mismatch")
    mounts = []
    for obs, sample in zip(stream, frames, strict=True):
        expected = rgbd_from_encoded_frame(sample)
        if (obs.seq, obs.stamp) != (sample.seq, sample.ts):
            raise AssertionError("wrong sequence or capture timestamp")
        intr = expected.intrinsics
        np.testing.assert_array_equal(obs.K, [[intr.fx, 0., intr.cx], [0., intr.fy, intr.cy], [0., 0., 1.]])
        np.testing.assert_array_equal(obs.q, sample.metadata.arm_q)
        np.testing.assert_array_equal(obs.bgr, expected.color_bgr)
        np.testing.assert_allclose(obs.depth_m, expected.depth_raw * .001, rtol=2e-7)
        mounts.append(wrist(obs.q))
    report = json.loads((directory / "map/report.json").read_text())
    if report["sensor_digest"] != meta["sha256"] or report["failed"] or not report["points"]:
        raise AssertionError(report)
    with np.load(directory / "map/estimate.npz", allow_pickle=False) as estimate:
        np.testing.assert_array_equal(estimate["seq"], [f.seq for f in frames])
        bodies = estimate["bodies"]
        np.testing.assert_allclose(bodies[0], np.eye(4), atol=1e-9)
        np.testing.assert_allclose(estimate["cameras"], bodies @ np.stack(mounts), atol=1e-9)
        report["max_body_displacement_m"] = float(np.linalg.norm(bodies[:, :3, 3], axis=1).max())
    return report


def probe(root, data, domain, *, automatic=False):
    from elesim_pilot.slam.laser import LidarSource

    system = "slam_" + uuid4().hex[:12]
    vendor = root / "cyclonedds.xml"
    vendor.write_text(_LOOPBACK)
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
    source, boot = "sim_" + system, uuid4().hex
    camera_topic, broker_topic = f"/{system}/sim/rgbd", f"/{system}/pilot/rgbd/frame"
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", pose((.315, 0., .087)))
    frames = list(_frames(wrist, source, boot))
    reader = BrokerSource(broker_topic, settings, source, boot, role="sim", wrist_digest=wrist.digest)
    laser = (LidarSource(broker_topic, settings, source, boot, role="sim", wrist_digest=wrist.digest)
             if automatic else None)
    with (
        closing(DdsEncodedRgbdPublisher(
            camera_topic, settings=settings, endpoint_id=source, boot_id=boot)) as writer,
        closing(DdsRgbdRelay(
            camera_topic, broker_topic, source_format="encoded-rgbd-v1",
            endpoint_id="pilot_" + system, settings=settings,
            expected_source_id=source, expected_boot_id=boot)) as relay,
        closing(SlamSession(root, wrist)) as session,
    ):
        relay.start()
        _capture(session, reader, writer, frames, laser)
    directory, = root.glob("slam-*")
    report = _verify(directory, wrist, frames)
    selection = json.loads((directory/"camera.json").read_text())
    if selection["mode"] != "rgbd" or (automatic and "no fresh pair" not in selection["selection_reason"]):
        raise AssertionError("missing RGB-D selection")
    return dict(report, domain=domain, system=system, published=writer.published,
                requested=selection["requested_mode"], selection_reason=selection["selection_reason"],
                diagnostics=reader.diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, default=182)
    parser.add_argument("--auto", action="store_true", help="advertise a silent LiDAR before RGB-D")
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    if any(importlib.util.find_spec(name) is None for name in ("rclpy", "elesim_interfaces")):
        parser.error("source the ROS 2 and generated EleSim interface overlays")
    cv2.setNumThreads(1)
    with TemporaryDirectory(prefix="elesim-slam-broker-") as tmp:
        report = probe(Path(tmp), args.data, args.domain, automatic=args.auto)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
