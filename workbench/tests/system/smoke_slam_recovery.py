"""ROS 2 loopback with usable images but no usable range for 19 captures.

One endpoint per trial, no commands or leases. Pace publications and wait for
each observation to separate registration from best-effort transport loss.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.laser import LidarSource
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import replay
from elesim_pilot.slam.session import Route, SlamSession
from elesim_pilot.slam.source import BrokerSource
from elesim_protocol import DdsEncodedRgbdPublisher, DdsRuntimeSettings, RgbdFrame, RgbdIntrinsics
from elesim_protocol import encoded_frame_from_rgbd
from elesim_protocol.environment_artifact import EnvironmentArtifact
from elesim_protocol.lidar import DdsLidarPublisher, LidarScan
from workbench.research.experiments.slam.perturb_rooms import LASER, PLATE, generate
from workbench.tests.system.smoke_slam_broker import _LOOPBACK, _wait


def _packet(frame, source, boot, mode):
    depth = np.rint(frame.depth_m * 1000).astype(np.uint16) if mode == "rgbd" else None
    raw = RgbdFrame(frame.bgr, depth, .001,
                    RgbdIntrinsics(260., 260., 159.5, 119.5, 320, 240),
                    seq=frame.seq+1, ts=frame.stamp, arm_q=tuple(frame.q))
    return encoded_frame_from_rgbd(raw, source_id=source, source_boot_id=boot,
                                   calibration_id="c"*64, color_codec="jpeg", depth_codec="png")


def _check_exports(session, reader, root):
    from elesim_sim.simulation.environment_collision import _split_shells

    session.export(0., 0., .32, 0.)
    initial = _wait(session, reader, lambda s: s["phase"] == "exported")
    original = root / initial["scene_reference"]
    result = initial
    if initial["collision_patches"] > initial["collision_limit"]:
        if not initial["patch_retry"]:
            raise AssertionError("no admissible export proposal for the recovery fixture")
        session.export(*initial["export_placement"], initial["scene_revision"])
        result = _wait(session, reader, lambda s: s["phase"] == "exported")
        if (result["collision_patches"] != initial["patch_retry"]["kept_patches"]
                or result["omitted_patch_area_m2"] != initial["patch_retry"]["omitted_area_m2"]
                or result["scene_revision"] == initial["scene_revision"]):
            raise AssertionError("export changed the accepted loss budget")
    preserved = EnvironmentArtifact.load(original, expected_frame="world")
    chosen = EnvironmentArtifact.load(root / result["scene_reference"], expected_frame="world")
    if (preserved.revision != initial["scene_revision"] or chosen.revision != result["scene_revision"]
            or preserved.trajectory_file.read_bytes() != chosen.trajectory_file.read_bytes()):
        raise AssertionError("the original or trajectory changed across exports")
    split = _split_shells(chosen.collision_file.read_bytes())
    shells = 1 if split is None else split.count(b"\no shell_")
    if shells != result["collision_patches"] or shells > result["collision_limit"]:
        raise AssertionError("Sim and Pilot disagree on the collision budget")
    return dict(original=preserved.revision, revision=chosen.revision,
                patches=initial["collision_patches"], proposal=initial["patch_retry"], shells=shells)


def _capture(root, mode, wrist, settings, frames, export):
    topic = f"/{settings.system_id}/sim/rgbd"
    source, boot = "sim_" + settings.system_id, uuid4().hex
    reader = (LidarSource if mode == "lidar" else BrokerSource)(
        topic, settings, source, boot, role="sim", wrist_digest=wrist.digest)
    args = dict(settings=settings, endpoint_id=source, boot_id=boot)
    with ExitStack() as stack:
        camera = stack.enter_context(closing(DdsEncodedRgbdPublisher(topic, **args)))
        if mode == "lidar":
            writer = stack.enter_context(closing(DdsLidarPublisher(**args)))
        session = stack.enter_context(closing(SlamSession(root, wrist)))
        session.bind(Route(source, boot, "sim", (mode,), {mode: reader}.__getitem__))
        session.start(mode)
        tick = time.monotonic()
        for frame in frames:
            time.sleep(max(0., tick - time.monotonic()))
            tick = time.monotonic() + 1/15.
            image = _packet(frame, source, boot, mode)
            if mode == "lidar":
                _wait(session, reader, lambda _: reader.diagnostics["last_image_seq"] == image.seq,
                      publish=lambda: camera.publish(image))
                scan = LidarScan(source, boot, image.seq, frame.stamp, "laser", LASER, frame.lidar,
                                 frame.stamp, "sim", 0., deskewed=True)
                deliver = lambda: writer.publish(scan)
            else:
                deliver = lambda: camera.publish(image)
            state = _wait(session, reader, lambda s: s.get("rgb_frames") == image.seq,
                          publish=lambda: reader.diagnostics["accepted"] >= image.seq or deliver())
            if 10 <= frame.seq < 29:
                if state["phase"] != "lost" or state["frames"] != 10 or state["revision"] != 10:
                    raise AssertionError("a distance-free observation changed the map")
            elif state["phase"] != "tracking":
                raise AssertionError(f"tracking failed at {frame.seq} ({state['reason']})")
        if state["recoveries"] != 1 or state.get("path_breaks") != [10]:
            raise AssertionError("live view omitted the gap")
        session.finish()
        final = _wait(session, reader, lambda s: s["phase"] == "ready")
        if final["frames"] != 15 or final["recoveries"] != 1 or final.get("path_breaks") != [10]:
            raise AssertionError("inconsistent optimized preview")
        if export:
            final["export"] = _check_exports(session, reader, root)
    directory, = root.glob("slam-*")
    return directory, final


def probe(root, mode, wrist, domain, *, export=False):
    system = "restart_" + uuid4().hex[:10]
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(root/"dds.xml"))
    _, frames = read_recording(root/"fixture/sensors")
    directory, final = _capture(root/mode, mode, wrist, settings, frames, export)
    meta, stored = read_recording(directory/"sensors")
    if meta["count"] != 34 or (mode == "lidar" and "depth_m" in meta["channels"]):
        raise AssertionError("unexpected captured channels or observation count")
    for i, frame in enumerate(stored):
        if frame.seq != i+1:
            raise AssertionError("incorrect capture sequence")
    online = json.loads((directory/"map/report.json").read_text())
    replay(directory/"sensors", directory/"replay", wrist, mode)
    offline = json.loads((directory/"replay/report.json").read_text())
    if offline != online or [s for s, _ in online["failed"]] != list(range(11, 30)):
        raise AssertionError(f"replay or failed frame accounting mismatch: {online!r}, {offline!r}")
    with (np.load(directory/"map/estimate.npz", allow_pickle=False) as live,
          np.load(directory/"replay/estimate.npz", allow_pickle=False) as saved,
          np.load(root/"fixture/evaluation/truth.npz", allow_pickle=False) as truth):
        np.testing.assert_array_equal(live["seq"], [*range(1, 11), *range(30, 35)])
        for key in ("bodies", "cameras", "seq", "points"):
            np.testing.assert_array_equal(live[key], saved[key])
        expected = truth["bodies"][live["seq"]-1]
        error = np.linalg.norm(live["bodies"][:, :3, 3] - expected[:, :3, 3], axis=1)
    return dict(mode=mode, source=system, digest=meta["sha256"], channels=meta["channels"],
                tracked=online["tracked"], observations=meta["count"], recoveries=online["recoveries"],
                path_breaks=final["path_breaks"], replay_identical=True, export=final.get("export"),
                restart_error_m=float(error[10]), max_error_m=float(error.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--domain", type=int, default=186)
    parser.add_argument("--export", action="store_true", help="check Pilot exports against Sim shell counts")
    parser.add_argument("--modes", nargs="+", choices=("rgbd", "lidar"), default=["rgbd", "lidar"])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    os.environ["ROS_LOCALHOST_ONLY"] = "1"
    wrist = Wrist(args.data/"models/arm/default.json",
                  args.data/"calibration/cameras/zed_mini.hand_eye.json", PLATE)
    with TemporaryDirectory(prefix="elesim-recovery-") as tmp:
        root = Path(tmp)
        (root/"dds.xml").write_text(_LOOPBACK)
        generate(root/"fixture", wrist, "range_outage", 17)
        for mode in args.modes:
            print(json.dumps(probe(root, mode, wrist, args.domain, export=args.export), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
