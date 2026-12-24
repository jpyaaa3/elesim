from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np

from elesim_ui.sim_view import SimView
from elesim_ui.zed_preview import ZedCameraPreview, _decode_color


class FakeSubscriber:
    def __init__(self, *_args, **_kwargs) -> None:
        self.closed = False
        self.sent = False
        self.next_receive = threading.Event()

    def connect(self) -> None:
        pass

    def recv_latest(self, *, timeout_ms: int):
        if not self.sent:
            self.sent = True
            return SimpleNamespace(source_id="robot-go2")
        self.next_receive.set()
        time.sleep(min(timeout_ms / 1000.0, 0.01))
        return None

    def close(self) -> None:
        self.closed = True


def test_demo_preview_rejects_replay_and_retires_previous_robot_boot():
    subscriber = FakeSubscriber()
    packets = iter(SimpleNamespace(source_id="robot-go2", source_boot_id=boot, seq=seq)
                   for boot, seq in [("old", 7), ("current", 2), ("current", 2), ("current", 1)])

    def receive(**kwargs):
        frame = next(packets, None)
        if not frame:
            subscriber.next_receive.set()
            time.sleep(.01)
        return frame

    subscriber.recv_latest = receive
    boot = "current"
    now = 0.
    preview = ZedCameraPreview("/trial", endpoint_id="ui-test", settings=SimpleNamespace(),
                               subscriber_factory=lambda *_a, **_k: subscriber,
                               source_identity=lambda: ("robot-go2", boot), decoder=lambda f: f.seq,
                               max_age_s=.5, clock=lambda: now)
    preview.start()
    try:
        assert subscriber.next_receive.wait(1.)
        assert preview.frame_version == 1 and preview.frame == 2
        assert preview.status == "LIVE"
        boot = "restarted"
        assert preview.status == "STALE"
        boot, now = "current", .51
        assert preview.status == "STALE"
    finally:
        preview.close()


def test_zed_preview_receives_latest_frame_off_ui_thread() -> None:
    subscriber = FakeSubscriber()
    decoders = []
    color = SimpleNamespace(shape=(480, 640, 3))
    preview = ZedCameraPreview(
        "/elesim/pilot_main/rgbd/frame",
        endpoint_id="ui-test",
        settings=SimpleNamespace(),
        subscriber_factory=lambda *_args, **_kwargs: subscriber,
        decoder=lambda _frame: (decoders.append(threading.get_ident()), color)[1],
    )
    preview.start()
    try:
        # Publication is complete only after the decoder returns.
        assert subscriber.next_receive.wait(timeout=1.), preview.last_error
        assert len(decoders) == 1 and decoders[0] != threading.get_ident()
        assert preview.frame is color
        assert preview.frame_version == 1
        assert preview.source_id == "robot-go2"
        assert preview.status == "LIVE"
    finally:
        preview.close()
    assert subscriber.closed


def test_zed_camera_view_is_selected_when_available() -> None:
    preview = SimpleNamespace()
    right_preview = SimpleNamespace()

    view = SimView(zed_preview=preview, zed_right_preview=right_preview)

    assert view.state.camera_source == "zed"
    assert view.zed_right_preview is right_preview


def test_jpeg_color_is_decoded_to_bgr_for_the_ui_texture() -> None:
    import av
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, :, 2] = 220
    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width = 64
    encoder.height = 48
    encoder.pix_fmt = "yuvj420p"
    payload = bytes(
        encoder.encode(av.VideoFrame.from_ndarray(image, format="bgr24"))[0]
    )
    encoded = SimpleNamespace(
        color_codec="jpeg",
        color_encoding="bgr8",
        color_payload=payload,
        width=64,
        height=48,
    )

    decoded = _decode_color(encoded)

    assert decoded.shape == image.shape
    assert decoded.dtype == image.dtype
    np.testing.assert_allclose(decoded.mean(axis=(0, 1)), [0., 0., 220.], atol=8.)
