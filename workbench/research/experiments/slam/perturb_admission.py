"""S09 replay of encoded packet faults before the recording boundary.

Each trial gets a new Pilot source. Only the DDS subscriber is substituted.
Shipped consumers never receive malformed samples from the recording reader.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from elesim_pilot.slam import source
from elesim_pilot.slam.recording import read_recording
from elesim_protocol import RgbdFrame, RgbdIntrinsics, encoded_frame_from_rgbd


def _packet(frame, image, baseline, depth=None):
    height, width = image.shape[:2]
    k = frame.K
    sample = RgbdFrame(color_bgr=image, depth_raw=depth, depth_scale=.001,
                       intrinsics=RgbdIntrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], width, height),
                       seq=1, ts=1., arm_q=tuple(frame.q))
    return encoded_frame_from_rgbd(
        sample, source_id="synthetic", source_boot_id="boot1", color_codec="jpeg",
        depth_codec="png", calibration_id=f"zedm-v1:r0:b{round(baseline * 1e6)}:" + "c" * 64)


def _fault(frame, label, side):
    if label == "reboot":
        return replace(frame, source_boot_id="boot2", seq=0, ts=.01)
    if label == "foreign_source":
        return replace(frame, source_id="other")
    if label == "clock_reversal":
        return replace(frame, ts=.95)
    if label == "clock_forward":
        return replace(frame, ts=101.)
    if label == "wrong_calibration":
        key = frame.metadata.calibration_id[:-1] + "f"
        return replace(frame, metadata=replace(frame.metadata, calibration_id=key))
    if label == "missing_q":
        return replace(frame, metadata=replace(frame.metadata, arm_q=None))
    if label == "eye_sequence_mismatch" and side == "right":
        return replace(frame, seq=3)
    return frame


class _Inbox:
    def __init__(self):
        self.sample = None

    def connect(self):
        pass

    def close(self):
        pass

    def recv_latest(self, *, timeout_ms):
        value, self.sample = self.sample, None
        return value


def admission(sensors, mode):
    if mode == "lidar":
        return {"unverified": "no live LiDAR broker or clock in this fixture"}
    meta, stream = read_recording(sensors)
    first = next(stream)
    stereo = mode == "stereo"
    depth = None if stereo else np.rint(first.depth_m * 1000).astype(np.uint16)
    packets = {"left": _packet(first, first.bgr, meta["baseline_m"], depth)}
    labels = ["reboot", "foreign_source", "wrong_calibration", "missing_q",
              "clock_reversal", "clock_forward"]
    if stereo:
        packets["right"] = _packet(first, first.right_bgr, meta["baseline_m"])
        labels.append("eye_sequence_mismatch")
    inbox = {name: _Inbox() for name in packets}

    def start(boot):
        reader = source.BrokerSource("left", None, "synthetic", boot, role="robot",
                                     right_topic="right" if stereo else "")
        with patch.object(source, "DdsEncodedRgbdSubscriber", lambda topic, **kw: inbox[topic]):
            reader.start()
        return reader

    def deliver(reader, seq, label=None):
        for side, packet in packets.items():
            inbox[side].sample = _fault(replace(packet, seq=seq, ts=.9 + .1 * seq), label, side)
        return reader.read(timeout_s=.001) is not None

    results = {}
    for label in labels:
        with closing(start("boot1")) as reader:
            if not deliver(reader, 1):
                raise RuntimeError(reader.diagnostics)
            accepted = deliver(reader, 2, label)
            reason = reader.diagnostics["last_error"]
            results[label] = dict(accepted_fault=accepted, reason=reason,
                                  next_valid_accepted=deliver(reader, 4))
    with closing(start("boot2")) as reader:
        results["reboot"]["new_session_accepted"] = deliver(reader, 1, "reboot")
    return results
