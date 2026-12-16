"""Compare in-process and spawned Sim hand-eye writers on real loopback DDS."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
import uuid

import numpy as np

from elesim_protocol import DdsRuntimeSettings
from elesim_protocol.encoded_rgbd import DdsEncodedRgbdSubscriber, rgbd_from_encoded_frame
from elesim_sim.vision.sim_camera.publisher import SimCameraPublisher
from elesim_sim.vision.sim_camera.publisher_process import SimCameraPublisherProcess
from elesim_sim.vision.sim_camera.types import SimCameraFrame, SimCameraIntrinsics


_LOOPBACK = """<CycloneDDS><Domain><General><Interfaces>
<NetworkInterface name="lo" multicast="false"/></Interfaces>
<AllowMulticast>false</AllowMulticast></General><Discovery>
<ParticipantIndex>auto</ParticipantIndex><Peers><Peer address="127.0.0.1"/></Peers>
</Discovery></Domain></CycloneDDS>"""


def _frames() -> list[SimCameraFrame]:
    width, height = 1280, 720
    y, x = np.indices((height, width), dtype=np.uint16)
    color = np.stack((x // 6, y // 3, (x + y) // 8), axis=2).astype(np.uint8)
    depth = 500 + x + y
    frame = SimCameraFrame(
        color, depth, 0.001, SimCameraIntrinsics(900, 901, 640, 360, width, height),
        camera_world_origin=(0.1, 0.2, 0.3),
        camera_world_look=(0.0, 0.0, 1.0),
        camera_world_right=(1.0, 0.0, 0.0),
    )
    # The render receiver produces owned, contiguous arrays. Alternate two
    # distinct images to catch a stale slot even when metadata is correct.
    mirrored = replace(frame, color_bgr=color[:, ::-1].copy(), depth_raw=depth[:, ::-1].copy())
    return [
        replace(frame if i % 2 else mirrored, seq=i, ts=123456.125 + i,
                arm_q=(i / 100, 0.0, 0.5, -0.5))
        for i in range(1, 32)
    ]


def _exchange(writer, reader, frames):
    # Volatile best-effort writers may publish before DDS discovery completes.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if not writer.publish(frames[0]):
            raise RuntimeError("warm-up publication failed")
        sample = reader.recv_latest(timeout_ms=100)
        if sample is not None and sample.seq == frames[0].seq:
            break
    else:
        raise RuntimeError("RGB-D loopback discovery timed out")
    samples = []
    cpu, wall = [], []
    for frame in frames[1:]:
        started = time.perf_counter_ns()
        thread = time.thread_time_ns()
        ok = writer.publish(frame)
        cpu.append((time.thread_time_ns() - thread) / 1e6)
        wall.append((time.perf_counter_ns() - started) / 1e6)
        if not ok:
            raise RuntimeError(f"publication failed at {frame.seq}")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            sample = reader.recv_latest(timeout_ms=100)
            if sample is not None and sample.seq == frame.seq:
                break
        else:
            raise RuntimeError(f"missing frame {frame.seq}")
        if sample.ts != frame.ts or sample.metadata.arm_q != frame.arm_q:
            raise AssertionError(f"incorrect capture metadata at {frame.seq}")
        np.testing.assert_array_equal(rgbd_from_encoded_frame(sample).depth_raw, frame.depth_raw)
        samples.append(sample)
    stats = {
        "frames": len(samples),
        "caller_cpu_mean_ms": float(np.mean(cpu)),
        "publish_call_mean_ms": float(np.mean(wall)),
        "publish_call_p95_ms": float(np.percentile(wall, 95)),
    }
    if isinstance(writer, SimCameraPublisherProcess):
        stats["including_warmup"] = writer.diagnostics()
    print(type(writer).__name__, json.dumps(stats), flush=True)
    return samples


def main() -> None:
    system = "sim_rgbd_" + uuid.uuid4().hex[:12]
    with tempfile.TemporaryDirectory(prefix="elesim-rgbd-") as temp:
        vendor = Path(temp) / "cyclonedds.xml"
        vendor.write_text(_LOOPBACK)
        settings = DdsRuntimeSettings(system_id=system, domain_id=175, vendor_config=str(vendor))
        options = dict(
            settings=settings, endpoint_id="sim", boot_id="boot-rgbd",
            wire_format="encoded-rgbd-v1", color_codec="jpeg", depth_codec="png",
            jpeg_quality=85, calibration_id="hand-eye-test",
        )
        frames = _frames()
        received = []
        for name, factory, dimensions in (
            ("original", SimCameraPublisher, {}),
            ("spawn", SimCameraPublisherProcess, {"width": 1280, "height": 720}),
        ):
            topic = f"/{system}/{name}/rgbd"
            with closing(DdsEncodedRgbdSubscriber(
                topic, endpoint_id="pilot", expected_source_id="sim",
                expected_boot_id="boot-rgbd", settings=settings,
            )) as reader, closing(factory(topic, **options, **dimensions)) as writer:
                received.append(_exchange(writer, reader, frames))
        if received[0] != received[1]:
            raise AssertionError("encoded pixels or metadata differ across the two DDS paths")
    print("RGB-D loopback passed with identical JPEG, PNG and capture metadata")


if __name__ == "__main__":
    main()
