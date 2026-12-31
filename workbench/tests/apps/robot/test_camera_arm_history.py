"""Camera metadata uses only brackets from the Robot process's own encoders."""
from functools import partial
import math
import multiprocessing as mp
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol import DdsRuntimeSettings
from elesim_robot.camera import arm_history
from elesim_robot.camera.process import CameraPublisherProcess


def clock():
    return SimpleNamespace(monotonic=lambda: 100., time=lambda: 1000.)


def test_local_monotonic_bracket_required_and_child_contention_drops_samples(monkeypatch):
    fake = clock()
    monkeypatch.setattr(arm_history, "time", fake)
    history = arm_history.CameraArmHistory(mp.get_context("spawn"))
    monkeypatch.setattr(history, "_WAIT_S", 0)
    left = (99.96, (.02, math.pi-.02, -.01, .03))
    right = (99.98, (.08, -math.pi+.02, -.03, .01))
    history.submit(left)
    assert history.at(999.97) is None
    with history._lock:
        history.submit(right)
    assert history.at(999.97) is None
    history.submit(right)
    assert history.at(999.97) == pytest.approx((.05, math.pi, -.02, .02))
    assert history.at(999.95) is None and history.at(1000.1) is None
    fake.time = lambda: 1000.01
    assert history.at(999.97) is None
    fake.time = lambda: 1000.
    history.submit(None)
    history.submit(right)
    assert history.at(999.97) is None
    history.submit((99.91, left[1]))
    history.submit(right)
    assert history.at(999.97) is None
    history.submit((99.4, left[1]))
    assert history.at(999.4) is None


class PairCamera:
    def __init__(self, ready, **kwargs):
        self.ready = ready
        self.count = 0

    def start(self):
        # This test double runs only in the spawned camera child.
        arm_history.time = clock()
        assert self.ready.wait(5)

    def optical_calibration_id(self, *, rotate_180):
        assert rotate_180
        return "zedm-v1:r180:b63000:" + "f"*64

    def capture(self, *, timeout_ms):
        self.count += 1
        if self.count > 2:
            raise RuntimeError("done")
        intr = SimpleNamespace(fx=4., fy=5., cx=.25, cy=.5, width=2, height=2)
        color = np.zeros((2, 2, 3), np.uint8)
        return SimpleNamespace(
            color_bgr=color, right_color_bgr=color, depth_raw=np.ones((2, 2), np.uint16),
            depth_scale=.001, intrinsics=intr, right_intrinsics=intr, ts=999.97,
            image_timestamp=self.count == 1,
        )

    def stop(self):
        pass


class PairPublisher:
    def __init__(self, topic, *, received, **kwargs):
        self.topic, self.received = topic, received

    def publish(self, frame):
        self.received.put((self.topic, frame.seq, frame.ts, frame.metadata.calibration_id,
                           frame.metadata.arm_q, frame.metadata.cx))
        return True

    def close(self):
        pass


def test_spawned_camera_sends_matching_pose_on_both_eyes_without_using_fallback(monkeypatch):
    monkeypatch.setattr(arm_history, "time", clock())
    context = mp.get_context("spawn")
    ready, received = context.Event(), context.Queue(maxsize=4)
    camera = CameraPublisherProcess(
        "/left", right_topic="/right", backend="zed", endpoint_id="robot-a", boot_id="boot",
        dds_settings=DdsRuntimeSettings(), width=2, height=2, fps=30, rotate_180=True,
        wire_format="encoded-rgbd-v1", color_codec="raw",
        camera_factory=partial(PairCamera, ready=ready),
        publisher_factory=partial(PairPublisher, received=received),
    )
    try:
        camera.start()
        camera.submit_arm((99.96, (.02, 0., 0., 0.)))
        camera.submit_arm((99.98, (.04, .1, .2, .3)))
        ready.set()
        for seq in (1, 2):
            for topic in ("/left", "/right"):
                name, index, stamp, calibration, q, cx = received.get(timeout=8)
                assert (name, index, stamp, cx) == (topic, seq, 999.97, .75)
                assert calibration == "zedm-v1:r180:b63000:" + "f"*64
                if seq == 1:
                    assert q == pytest.approx((.03, .05, .1, .15))
                else:
                    assert q is None
    finally:
        camera.stop()
        received.close()
