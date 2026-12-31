"""The hand-eye writer borrows one frame until its DDS call completes."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
import multiprocessing as mp
import os
import time

import numpy as np
import pytest

from elesim_sim.media.dispatch import FrameDispatchWorker
from elesim_sim.vision.sim_camera.publisher_process import SimCameraPublisherProcess
from elesim_sim.vision.sim_camera.types import SimCameraFrame, SimCameraIntrinsics


class _Pixels(np.ndarray):
    def __reduce_ex__(self, protocol):
        raise AssertionError("the writer must never pickle image pixels")


def _frame(seq: int) -> SimCameraFrame:
    return SimCameraFrame(
        color_bgr=np.full((3, 5, 3), seq, np.uint8).view(_Pixels),
        depth_raw=np.full((3, 5), 1000 + seq, np.uint16).view(_Pixels),
        depth_scale=0.001,
        intrinsics=SimCameraIntrinsics(5.0, 4.0, 2.5, 1.5, 5, 3),
        seq=seq,
        ts=123.0 + seq,
        arm_q=(float(seq), -0.25, 1.5, 0.0),
        camera_world_origin=(0.1, 0.2, 0.3),
        camera_world_look=(0.0, 0.0, 1.0),
        camera_world_right=(1.0, 0.0, 0.0),
    )


class _Writer:
    def __init__(self, topic, *, endpoint_id, boot_id, blocked=None, resume=None, **_):
        assert endpoint_id == "sim"
        assert boot_id == "boot"
        self.bound_endpoint = topic
        self.blocked, self.resume = blocked, resume
        self.seen = []

    def publish(self, frame):
        self.seen.append(frame.seq)
        if frame.seq == 1 and self.blocked is not None:
            self.blocked.set()
            assert self.resume.wait(4)
        if frame.seq == 3:
            assert self.seen == [1, 3]
        if frame.seq == 4:
            return False
        if frame.seq == 5:
            raise ValueError("encoder failure")
        if frame.seq == 6:
            time.sleep(60)
        if frame.seq == 7:
            os._exit(9)
        assert not frame.color_bgr.flags.writeable
        assert not frame.depth_raw.flags.writeable
        expected = _frame(frame.seq)
        np.testing.assert_array_equal(frame.color_bgr, expected.color_bgr)
        np.testing.assert_array_equal(frame.depth_raw, expected.depth_raw)
        assert replace(frame, color_bgr=None, depth_raw=None) == replace(
            expected, color_bgr=None, depth_raw=None
        )
        return True

    def close(self):
        pass


def _publisher(factory=_Writer, **kwargs):
    return SimCameraPublisherProcess(
        "/test", endpoint_id="sim", boot_id="boot", width=5, height=3,
        publisher_factory=factory, **kwargs,
    )


def test_outstanding_frame_is_immutable_and_pending_frame_is_latest_only():
    context = mp.get_context("spawn")
    blocked, resume = context.Event(), context.Event()
    publisher = _publisher(partial(_Writer, blocked=blocked, resume=resume), publish_timeout_s=5)
    pid = publisher.diagnostics()["pid"]
    assert pid != os.getpid()
    dispatcher = FrameDispatchWorker(("eye",), lambda stream, frame: publisher.publish(frame))
    dispatcher.start()
    try:
        first = _frame(1)
        assert dispatcher.submit("eye", first)
        assert blocked.wait(2)
        first.color_bgr.fill(0)
        first.depth_raw.fill(0)
        assert dispatcher.submit("eye", _frame(2))
        assert dispatcher.submit("eye", _frame(3))
        assert not dispatcher.flush("eye", timeout_s=0.02)
        resume.set()
        assert dispatcher.flush("eye", timeout_s=3), dispatcher.stats()
        assert dispatcher.stats()["eye"]["overwritten"] == 1
        assert publisher.published == 2
        assert publisher.diagnostics()["slot_bytes"] == 75
        for seq in (4, 5):
            assert dispatcher.submit("eye", _frame(seq))
            assert not dispatcher.flush("eye")
        assert dispatcher.stats()["eye"]["failed"] == 2
        assert publisher.dropped == 2
        assert dispatcher.submit("eye", _frame(8))
        assert dispatcher.flush("eye")
    finally:
        resume.set()
        dispatcher.close()
        publisher.close()
        publisher.close()
    assert pid not in {p.pid for p in mp.active_children()}


def test_slot_rejects_broadcasts_and_implicit_conversions():
    publisher = _publisher()
    frame = _frame(1)
    try:
        for invalid in (
            replace(frame, color_bgr=frame.color_bgr[:1]),
            replace(frame, depth_raw=frame.depth_raw.astype(np.float32)),
            replace(frame, intrinsics=replace(frame.intrinsics, width=6)),
        ):
            with pytest.raises(ValueError):
                publisher.publish(invalid)
        assert publisher.publish(frame)
    finally:
        publisher.close()


class _EncodedWriter(_Writer):
    def publish(self, frame):
        expected = _frame(frame.seq)
        assert frame.color_payload == expected.color_bgr.tobytes()
        assert frame.metadata.arm_q == expected.arm_q
        assert frame.has_depth == (frame.seq == 3)
        assert frame.depth_payload == (expected.depth_raw.tobytes() if frame.has_depth else b"")
        return True


def test_encoded_color_only_slot_omits_depth_and_keeps_rgbd_default():
    for depth in (False, True):
        publisher = _publisher(_EncodedWriter, wire_format="encoded-rgbd-v1",
                               color_codec="raw", depth_codec="raw", send_depth=depth)
        try:
            assert publisher.diagnostics()["slot_bytes"] == 15 * (5 if depth else 3)
            if depth:
                assert publisher.publish(_frame(3))
            else:
                assert publisher._depth is None
                assert publisher.publish(replace(_frame(1), depth_raw=None))
                assert publisher.publish(replace(_frame(2), depth_raw=np.broadcast_to(np.uint16(0), (3, 5))))
                with pytest.raises(ValueError, match="intrinsics"):
                    publisher.publish(replace(_frame(2), intrinsics=replace(_frame(2).intrinsics, width=6)))
        finally:
            publisher.close()


def test_raw_slot_preserves_shaped_depth_for_legacy_writer():
    publisher = _publisher(wire_format="raw-rgbd-v1", send_depth=False)
    try:
        assert publisher.diagnostics()["slot_bytes"] == 75
        assert publisher.publish(_frame(1))
    finally:
        publisher.close()


@pytest.mark.parametrize("seq, error", [(6, TimeoutError), (7, RuntimeError)])
def test_lost_ack_retires_slot_and_reaps_child(seq, error):
    publisher = _publisher(publish_timeout_s=0.4)
    pid = publisher.diagnostics()["pid"]
    try:
        with pytest.raises(error):
            publisher.publish(_frame(seq))
        with pytest.raises(RuntimeError, match="closed"):
            publisher.publish(_frame(1))
        assert pid not in {p.pid for p in mp.active_children()}
    finally:
        publisher.close()


def test_startup_failure_is_visible_and_reaped():
    before = {p.pid for p in mp.active_children()}
    with pytest.raises(RuntimeError, match="unsupported RGB-D wire format"):
        _publisher(wire_format="invalid")
    assert {p.pid for p in mp.active_children()} <= before
