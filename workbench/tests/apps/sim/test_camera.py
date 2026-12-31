from __future__ import annotations

from pathlib import Path

import numpy as np
from elesim_protocol import RgbdIntrinsicsSample, RgbdSample

from elesim_sim.vision.sim_camera.mount import (
    Node9EyeInHandCamera,
    hand_eye_to_genesis_attach_T,
    load_hand_eye_offset_T,
)
from elesim_sim.vision.sim_camera.pose import (
    _link_world_transform,
    camera_axes_from_genesis_camera_object,
)
from elesim_sim.vision.sim_camera.publisher import SimCameraPublisher
from elesim_sim.vision.sim_camera.subscriber import SimCameraSubscriber
from elesim_sim.vision.sim_camera.types import SimCameraFrame, SimCameraIntrinsics


REPO_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "payload").is_dir())
CONFIG_DIR = REPO_ROOT / "payload" / "config" / "sim"
CALIBRATION_DIR = REPO_ROOT / "payload" / "data" / "calibration" / "cameras"


def test_hand_eye_capture_converts_rgb_and_depth() -> None:
    class Camera:
        @staticmethod
        def render(**_kwargs):
            rgb = np.full((3, 4, 3), [0., .5, 1.], dtype=np.float32)
            depth = np.full((3, 4), 1.25, dtype=np.float32)
            return rgb, depth, None, None

    intrinsics = SimCameraIntrinsics(
        fx=4.0,
        fy=4.0,
        cx=2.0,
        cy=1.5,
        width=4,
        height=3,
    )
    camera = Node9EyeInHandCamera(camera=Camera(), intrinsics=intrinsics)

    frame = camera.capture(prefer_gpu=False)

    assert frame.color_bgr.shape == (3, 4, 3)
    assert frame.color_bgr.dtype == np.uint8
    np.testing.assert_array_equal(frame.color_bgr[0, 0], [255, 127, 0])
    assert frame.depth_raw.shape == (3, 4)
    assert frame.depth_raw.dtype == np.uint16
    assert np.all(frame.depth_raw == 1250)


class _FakeTensor:
    def __init__(self, data) -> None:
        self._data = np.asarray(data, dtype=float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._data


class _FakeLink:
    def __init__(self, pos, quat_wxyz) -> None:
        self._pos = _FakeTensor(pos)
        self._quat = _FakeTensor(quat_wxyz)

    def get_pos(self):
        return self._pos

    def get_quat(self):
        return self._quat


def test_hand_eye_optical_axes_match_camera_calibration() -> None:
    calibration = CALIBRATION_DIR / "zed_mini.hand_eye.json"
    transform = load_hand_eye_offset_T(calibration)
    rotation = transform[:3, :3]
    np.testing.assert_allclose(rotation[:, 2], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(rotation[:, 0], [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(rotation[:, 1], [0.0, 0.0, -1.0], atol=1e-6)


def test_genesis_camera_object_matches_link_attachment() -> None:
    calibration = CALIBRATION_DIR / "zed_mini.hand_eye.json"
    link = _FakeLink([0.2, 0.0, 0.5], [1.0, 0.0, 0.0, 0.0])
    world_genesis = _link_world_transform(link) @ hand_eye_to_genesis_attach_T(calibration)

    class _FakeCamera:
        def get_transform(self):
            return world_genesis

    origin, look, right = camera_axes_from_genesis_camera_object(_FakeCamera(), axis_len_m=0.1)
    world_optical = load_hand_eye_offset_T(calibration).copy()
    world_optical[:3, 3] += [.2, 0., .5]
    np.testing.assert_allclose(origin, world_optical[:3, 3], atol=1e-6)
    np.testing.assert_allclose(look, world_optical[:3, :3] @ [0.0, 0.0, 0.1], atol=1e-6)
    np.testing.assert_allclose(right, world_optical[:3, :3] @ [0.1, 0.0, 0.0], atol=1e-6)


def test_hand_eye_pose_warning_is_reported_once(capsys) -> None:
    class _BrokenCamera:
        def move_to_attach(self) -> None:
            raise RuntimeError("camera pose unavailable")

    eye = Node9EyeInHandCamera(
        camera=_BrokenCamera(),
        intrinsics=SimCameraIntrinsics(100.0, 100.0, 1.0, 1.0, 2, 2),
    )

    assert eye.camera_axes_world() is None
    assert eye.camera_axes_world() is None

    output = capsys.readouterr().out
    assert output.count("camera_axes_world failed") == 1


def test_sim_camera_pub_sub_roundtrip() -> None:
    channel: dict[str, object] = {}

    class _Publisher:
        bound_endpoint = "/elesim/sim/rgbd/frame"
        published = 0
        dropped = 0

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def publish(self, frame) -> bool:
            channel["frame"] = RgbdSample(
                color_bgr=frame.color_bgr,
                depth_raw=frame.depth_raw,
                depth_scale=frame.depth_scale,
                intrinsics=RgbdIntrinsicsSample(
                    fx=frame.intrinsics.fx,
                    fy=frame.intrinsics.fy,
                    cx=frame.intrinsics.cx,
                    cy=frame.intrinsics.cy,
                    width=frame.intrinsics.width,
                    height=frame.intrinsics.height,
                ),
                seq=frame.seq,
                ts=frame.ts,
                source_id="sim-a",
                source_boot_id="boot-a",
                arm_q=frame.arm_q,
            )
            self.published += 1
            return True

        def close(self) -> None:
            pass

    class _Subscriber:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def connect(self) -> None:
            pass

        def recv_latest(self, *, timeout_ms: int):
            del timeout_ms
            return channel.pop("frame", None)

        def close(self) -> None:
            pass

    endpoint = "/elesim/sim/rgbd/frame"
    publisher = SimCameraPublisher(
        endpoint,
        endpoint_id="sim-a",
        publisher_factory=_Publisher,
    )
    subscriber = SimCameraSubscriber(
        endpoint,
        endpoint_id="pilot-a",
        subscriber_factory=_Subscriber,
    )
    subscriber.connect()
    try:
        height, width = 48, 64
        frame = SimCameraFrame(
            color_bgr=np.zeros((height, width, 3), dtype=np.uint8),
            depth_raw=np.full((height, width), 500, dtype=np.uint16),
            depth_scale=0.001,
            intrinsics=SimCameraIntrinsics(
                fx=50.0,
                fy=50.0,
                cx=32.0,
                cy=24.0,
                width=width,
                height=height,
            ),
            seq=1,
            ts=123.0,
            arm_q=(-.1, .2, -.3, .4),
        )
        assert publisher.publish(frame)
        received = subscriber.recv_latest(timeout_ms=100)
        assert received is not None
        assert received.color_bgr.shape == (height, width, 3)
        assert received.depth_raw.shape == (height, width)
        assert received.seq == 1
        assert received.arm_q == (-.1, .2, -.3, .4)
        assert received.ts == 123.0
        assert received.intrinsics == frame.intrinsics
        assert received.depth_scale == .001
        np.testing.assert_array_equal(received.depth_raw, 500)
    finally:
        publisher.close()
        subscriber.close()


def test_encoded_rgbd_identifies_hand_eye_and_intrinsics_without_tracking_frame_pose():
    from dataclasses import replace
    from types import SimpleNamespace

    frames = []
    def factory(*_args,**_kwargs):
        return SimpleNamespace(bound_endpoint='/rgbd',publish=lambda frame:frames.append(frame) or True)
    frame = SimCameraFrame(np.zeros((2,2,3),np.uint8),np.ones((2,2),np.float32),1.,
        SimCameraIntrinsics(2.,2.,.5,.5,2,2),seq=1,ts=1000.,arm_q=(0.,0.,0.,0.))
    def publish(seed, value):
        publisher = SimCameraPublisher('/rgbd',endpoint_id='sim',boot_id='boot',
            wire_format='encoded-rgbd-v1',color_codec='raw',calibration_id=seed,publisher_factory=factory)
        assert publisher.publish(value)
        return frames[-1].metadata.calibration_id
    initial = publish('hand-eye-a',frame)
    assert len(initial) == 64
    assert publish('hand-eye-a',replace(frame,seq=2,ts=1001.,arm_q=(0.,.1,0.,0.))) == initial
    assert publish('hand-eye-b',frame) != initial
    assert publish('hand-eye-a',replace(frame,intrinsics=replace(frame.intrinsics,fx=3.))) != initial


def test_publisher_prepares_only_selected_codecs_before_opening_dds(monkeypatch):
    from elesim_sim.vision.sim_camera import publisher

    events = []

    def encode(image, codec, **options):
        events.append((codec, str(image.dtype), options))

    def factory(topic, **kwargs):
        events.append("open")
        return type("Writer", (), {"bound_endpoint": topic})()

    monkeypatch.setattr(publisher, "encode_image_payload", encode)
    for wire, depth, expected in (
        ("raw-rgbd-v1", True, []),
        ("encoded-rgbd-v1", False, [("jpeg", "uint8", {"encoding": "bgr8", "quality": 75})]),
        ("encoded-rgbd-v1", True, [
            ("jpeg", "uint8", {"encoding": "bgr8", "quality": 75}),
            ("png", "uint16", {"encoding": "16uc1"}),
        ]),
    ):
        events.clear()
        SimCameraPublisher(
            "/test", endpoint_id="sim", wire_format=wire, send_depth=depth,
            jpeg_quality=75, depth_codec="png", publisher_factory=factory,
        )
        assert events == [*expected, "open"]


def test_encoded_color_only_skips_depth_codec_and_preserves_capture(monkeypatch):
    from types import SimpleNamespace
    from elesim_protocol import encoded_rgbd

    frames, encodings = [], []
    encode = encoded_rgbd.encode_image_payload

    def record(image, codec, **options):
        encodings.append(options["encoding"])
        return encode(image, codec, **options)

    def factory(topic, **kwargs):
        return SimpleNamespace(bound_endpoint=topic, publish=lambda f: frames.append(f) or True)

    monkeypatch.setattr(encoded_rgbd, "encode_image_payload", record)
    publisher = SimCameraPublisher(
        "/test", endpoint_id="sim", boot_id="boot", wire_format="encoded-rgbd-v1",
        color_codec="raw", depth_codec="png", send_depth=False, calibration_id="hand-eye",
        publisher_factory=factory)
    frame = SimCameraFrame(
        np.full((2, 3, 3), 5, np.uint8), np.broadcast_to(np.uint16(0), (2, 3)), .001,
        SimCameraIntrinsics(2., 2., 1., .5, 3, 2), seq=7, ts=1., arm_q=(0., .1, .2, .3))
    assert publisher.publish(frame)
    assert encodings == ["bgr8"]
    encoded, = frames
    assert not encoded.has_depth and encoded.depth_payload == b""
    assert encoded.depth_encoding == encoded.depth_codec == "" and encoded.depth_scale == 0.
    assert (encoded.seq, encoded.ts, encoded.source_id, encoded.source_boot_id) == (7, 1., "sim", "boot")
    assert encoded.metadata.arm_q == frame.arm_q and len(encoded.metadata.calibration_id) == 64
    assert encoded.color_payload == frame.color_bgr.tobytes()
    assert frame.depth_raw.strides == (0, 0)
