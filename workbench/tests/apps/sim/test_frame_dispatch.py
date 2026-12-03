from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from elesim_sim.media import SharedFrameMailbox
from elesim_sim.media import FrameDispatchWorker
from elesim_sim.vision.frame_hub import FrameHub
from elesim_sim.runtime import SimScene, _advance_capture_deadline, _camera_publish_due


def test_frame_dispatch_worker_overwrites_while_consumer_is_busy() -> None:
    first_started = threading.Event()
    release_first = threading.Event()
    seen: list[tuple[str, int]] = []

    def consume(stream: str, frame: int) -> None:
        seen.append((stream, frame))
        if frame == 1:
            first_started.set()
            assert release_first.wait(timeout=2.0)

    worker = FrameDispatchWorker(("observer",), consume)
    worker.start()
    try:
        assert worker.submit("observer", 1)
        assert first_started.wait(timeout=2.0)
        assert worker.submit("observer", 2)
        assert worker.submit("observer", 3)
        release_first.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and seen[-1:] != [("observer", 3)]:
            time.sleep(0.01)
        assert seen == [("observer", 1), ("observer", 3)]
        assert worker.flush("observer", timeout_s=1.0) is True
        stats = worker.stats()["observer"]
        assert stats["submitted"] == 3
        assert stats["processed"] == 2
        assert stats["overwritten"] == 1
    finally:
        worker.close()


def test_frame_dispatch_flush_waits_for_submitted_startup_frame() -> None:
    seen: list[tuple[str, object]] = []

    def consume(stream: str, value: object) -> None:
        seen.append((stream, value))

    worker = FrameDispatchWorker(("observer",), consume)
    worker.start()
    try:
        assert worker.submit("observer", "first")
        assert worker.flush("observer", timeout_s=1.0) is True
        assert seen == [("observer", "first")]
    finally:
        worker.close()


def test_frame_dispatch_worker_contains_callback_failures() -> None:
    errors: list[str] = []
    processed = threading.Event()

    def consume(_stream: str, _frame: object) -> None:
        raise RuntimeError("publisher unavailable")

    def on_error(stream, exc):
        errors.append(f"{stream}:{exc}")
        processed.set()

    worker = FrameDispatchWorker(
        ("observer",),
        consume,
        on_error=on_error,
    )
    worker.start()
    try:
        assert worker.submit("observer", object())
        assert not worker.flush("observer")
        assert processed.wait(timeout=2.0)
        # A failure that completed before flush must still fail the barrier.
        assert not worker.flush("observer")
        assert errors == ["observer:publisher unavailable"]
        stats = worker.stats()["observer"]
        assert stats["failed"] == 1
        assert stats["processed"] == 1
        assert stats["last_error"] == "publisher unavailable"
    finally:
        worker.close()


def test_sim_scene_transport_sinks_do_not_block_camera_capture() -> None:
    class Frame:
        color_bgr = np.full((3, 4, 3), 17, dtype=np.uint8)

    class Camera:
        def capture(self, **_kwargs: object) -> Frame:
            return Frame()

    entered_publisher = threading.Event()
    release_publisher = threading.Event()

    class SlowPublisher:
        def publish(self, _frame: object) -> None:
            entered_publisher.set()
            assert release_publisher.wait(timeout=2.0)

    import multiprocessing as mp

    mailbox = SharedFrameMailbox.create(mp.get_context("fork"), width=4, height=3)
    scene = SimScene(
        hand_eye_enabled=True,
        frame_hub=FrameHub(("rgbd", "observer", "hand_eye_preview")),
        video_mailboxes={"hand_eye_preview": mailbox},
    )
    scene.eye_camera = Camera()
    scene.camera_publisher = SlowPublisher()
    scene.configure_frame_dispatchers()
    scene.start_frame_dispatchers()
    try:
        started = time.monotonic()
        scene.maybe_publish_camera(
            arm_q=None,
            max_hz=30.0,
            force=True,
            rgb_enabled=True,
            depth_enabled=False,
        )
        elapsed = time.monotonic() - started
        assert elapsed < 0.5
        assert entered_publisher.wait(timeout=2.0)

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and mailbox.stats()["sequence"] != 1:
            time.sleep(0.01)
        assert mailbox.stats()["sequence"] == 1
        assert scene.frame_hub.latest("hand_eye_preview") is not None
    finally:
        release_publisher.set()
        scene.close_frame_dispatchers()


def test_camera_rate_limit_requires_simulation_time_to_advance(monkeypatch) -> None:
    class Frame:
        color_bgr = np.zeros((3, 4, 3), dtype=np.uint8)

    class Camera:
        def __init__(self) -> None:
            self.captures = 0

        def capture(self, **_kwargs: object) -> Frame:
            self.captures += 1
            return Frame()

    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    camera = Camera()
    scene = SimScene(eye_camera=camera, hand_eye_enabled=True)

    scene.maybe_publish_camera(
        arm_q=None,
        max_hz=30.0,
        sim_time_s=0.0,
        force=True,
        depth_enabled=False,
    )
    now[0] = 102.0
    scene.maybe_publish_camera(
        arm_q=None,
        max_hz=30.0,
        sim_time_s=0.02,
        depth_enabled=False,
    )
    assert camera.captures == 1

    now[0] = 104.0
    scene.maybe_publish_camera(
        arm_q=None,
        max_hz=30.0,
        sim_time_s=0.04,
        depth_enabled=False,
    )
    assert camera.captures == 2


@pytest.mark.parametrize("step_hz,expected_frames", [(100, 250), (60, 180)])
def test_camera_cadence_tracks_slow_simulation_without_accumulating_frames(
    monkeypatch, step_hz, expected_frames,
) -> None:
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    last_wall = next_sim = 0.0
    frames = []
    for step in range(step_hz * 10):
        now[0] = 100.0 + step / step_hz
        sim_time = step * 0.01
        due, period, wall = _camera_publish_due(
            last_wall_s=last_wall, next_sim_s=next_sim, max_hz=30.0,
            sim_time_s=sim_time, force=False,
        )
        if due:
            frames.append(wall)
            last_wall = wall
            next_sim = _advance_capture_deadline(next_sim, sim_time, period)

    # At 0.6 RTF, advancing six simulated seconds in ten real seconds caps
    # capture at 18 frames per real second. The 100 Hz case is also quantized
    # by the strict wall-clock interval; a 30 Hz cap does not promise 30 FPS.
    assert len(frames) == expected_frames
    assert all(b - a >= 1.0 / 30.0 - 1e-9 for a, b in zip(frames, frames[1:]))


def test_hand_eye_capture_caches_frame_pose_without_another_genesis_readback() -> None:
    class Frame:
        color_bgr = np.zeros((3, 4, 3), dtype=np.uint8)
        camera_world_origin = (1.0, 2.0, 3.0)
        camera_world_look = (0.0, 1.0, 0.0)
        camera_world_right = (1.0, 0.0, 0.0)

    class Camera:
        def capture(self, **_kwargs: object) -> Frame:
            return Frame()

        def camera_axes_world(self) -> object:
            raise AssertionError("cached camera feedback must not query Genesis")

    scene = SimScene(eye_camera=Camera(), hand_eye_enabled=True)
    scene.maybe_publish_camera(
        arm_q=None,
        max_hz=30.0,
        force=True,
        depth_enabled=False,
    )

    origin, look, right = scene.camera_axes_world(hand_eye_path="unused")
    assert np.array_equal(origin, np.array([1.0, 2.0, 3.0]))
    assert np.array_equal(look, np.array([0.0, 1.0, 0.0]))
    assert np.array_equal(right, np.array([1.0, 0.0, 0.0]))
