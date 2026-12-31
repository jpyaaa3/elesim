import sys
import re
from types import SimpleNamespace

import numpy as np
import pytest

from elesim_protocol import DdsRuntimeSettings
from elesim_robot.camera.worker import CameraPublisherThread
from elesim_robot.camera.zed import ZedMiniCamera


def sdk(monkeypatch, *, available=True):
    frames = []
    class Mat:
        def get_data(self):
            return self.data

    class Camera:
        closed = False
        @staticmethod
        def get_device_list():
            return [SimpleNamespace(camera_model="mini", camera_state="available" if available else "unavailable", serial_number=123 if available else 0)]

        def open(self, params):
            assert params.serial == 123
            return 0

        def get_camera_information(self, resolution):
            assert (resolution.width, resolution.height) == (4, 2)
            return SimpleNamespace(camera_configuration=SimpleNamespace(
                calibration_parameters=SimpleNamespace(
                    left_cam=SimpleNamespace(fx=100, fy=110, cx=1, cy=.5),
                    right_cam=SimpleNamespace(fx=101, fy=111, cx=2, cy=.6),
                ),
            ))

        def grab(self, _runtime):
            return 0

        def retrieve_image(self, mat, view, memory, resolution):
            assert view in {"left", "right"} and memory == "cpu"
            value = 10 if view == "left" else 40
            mat.data = np.full((2, 4, 4), [value, 20, 30, 255], dtype=np.uint8)
            frames.append(mat)
            return 0

        def retrieve_measure(self, mat, measure, memory, resolution):
            assert measure == "depth" and memory == "cpu"
            mat.data = np.array([[1000.2, np.nan, np.inf, -1], [1234.6, 65536, 0, 2000]], dtype=np.float32)
            return 0

        def close(self):
            self.closed = True

    class InitParameters:
        def set_from_serial_number(self, serial):
            self.serial = serial

    sl = SimpleNamespace(Camera=Camera, Mat=Mat, InitParameters=InitParameters,
        RuntimeParameters=lambda: object(), Resolution=lambda w,h: SimpleNamespace(width=w,height=h),
        MODEL=SimpleNamespace(ZED_M="mini"), CAMERA_STATE=SimpleNamespace(AVAILABLE="available"),
        RESOLUTION=SimpleNamespace(HD720=1), UNIT=SimpleNamespace(MILLIMETER=1),
        DEPTH_MODE=SimpleNamespace(QUALITY=1), ERROR_CODE=SimpleNamespace(SUCCESS=0),
        VIEW=SimpleNamespace(LEFT="left", RIGHT="right"),
        MEASURE=SimpleNamespace(DEPTH="depth"), MEM=SimpleNamespace(CPU="cpu"))
    monkeypatch.setitem(sys.modules, "pyzed", SimpleNamespace(sl=sl))
    monkeypatch.setitem(sys.modules, "pyzed.sl", sl)
    return sl, frames


def test_zed_stereo_rgbd_has_both_images_intrinsics_metric_depth_and_owned_color(monkeypatch):
    _sl, images = sdk(monkeypatch)
    camera = ZedMiniCamera(color_width=4, color_height=2)
    camera.start()
    frame = camera.capture()
    assert frame.color_bgr.shape == (2, 4, 3)
    assert list(frame.color_bgr[0, 0]) == [10, 20, 30]
    assert frame.right_color_bgr.shape == (2, 4, 3)
    assert list(frame.right_color_bgr[0, 0]) == [40, 20, 30]
    assert frame.color_bgr.flags.c_contiguous and frame.right_color_bgr.flags.c_contiguous
    for image in images:
        image.data[:] = 0
    assert frame.color_bgr[0, 0, 0] == 10
    assert frame.right_color_bgr[0, 0, 0] == 40
    np.testing.assert_array_equal(frame.depth_raw, [[1000, 0, 0, 0], [1235, 0, 0, 2000]])
    assert frame.depth_raw.dtype == np.uint16 and frame.depth_scale == .001
    assert not frame.image_timestamp
    assert camera.optical_calibration_id(rotate_180=False).startswith("zedm-v1:r0:b0:")
    assert (frame.intrinsics.fx, frame.intrinsics.fy, frame.intrinsics.width, frame.intrinsics.height) == (100, 110, 4, 2)
    assert (frame.right_intrinsics.fx, frame.right_intrinsics.fy) == (101, 111)
    device = camera._camera
    camera.stop()
    assert device.closed


def test_image_time_and_pair_identity_distinguish_sdk_from_host_fallback(monkeypatch):
    sl, _ = sdk(monkeypatch)
    monkeypatch.setattr("elesim_robot.camera.zed.time", SimpleNamespace(time=lambda: 1000.05))
    sl.TIME_REFERENCE = SimpleNamespace(IMAGE="image")
    camera = ZedMiniCamera(color_width=4, color_height=2)
    device = camera._sl.Camera
    info = device.get_camera_information

    def calibration(self, resolution):
        configured = info(self, resolution)
        configured.camera_configuration.calibration_parameters.get_camera_baseline = lambda: 63.225
        return configured

    monkeypatch.setattr(device, "get_camera_information", calibration)
    camera.start()
    camera._camera.get_timestamp = lambda _: SimpleNamespace(get_nanoseconds=lambda: 1000*10**9)
    observed = camera.capture()
    assert observed.image_timestamp and observed.ts == 1000.
    pair = camera.optical_calibration_id(rotate_180=True)
    assert re.fullmatch(r"zedm-v1:r180:b63225:[0-9a-f]{64}", pair)
    assert pair.split(":")[-1] != camera.optical_calibration_id(rotate_180=False).split(":")[-1]
    camera._camera.get_timestamp = lambda _: SimpleNamespace(get_nanoseconds=lambda: 0)
    fallback = camera.capture()
    assert not fallback.image_timestamp and fallback.ts == 1000.05
    assert pair == camera.optical_calibration_id(rotate_180=True)
    camera.stop()


def test_zed_hid_only_unavailable_device_does_not_attempt_open(monkeypatch):
    sl, _images = sdk(monkeypatch, available=False)
    monkeypatch.setattr(sl.Camera, "open", lambda *_args: pytest.fail("unavailable device must not be opened"))
    with pytest.raises(RuntimeError, match="No ZED Mini video device"):
        ZedMiniCamera().start()


@pytest.fixture
def imu_sdk(monkeypatch):
    sl, _ = sdk(monkeypatch)
    sl.TIME_REFERENCE = SimpleNamespace(IMAGE="image")
    sl.FLIP_MODE = SimpleNamespace(OFF="off")
    sl.COORDINATE_SYSTEM = SimpleNamespace(IMAGE="optical")
    sl.InitParameters.coordinate_system = "optical"
    sl.InitParameters.camera_image_flip = "off"
    state = SimpleNamespace(
        sl=sl, image_time=1000., offset=.001, delay=.03, sync=1, available=True, error=0,
        acceleration=(-9.80665, 0., 0.), rate=(0., 0., 0.), q=(.1, .2, .3, .4),
        transform=np.array([[0., -1., 0., 30.], [1., 0., 0., 1.],
                            [0., 0., 1., 2.], [0., 0., 0., 1.]]),
    )
    clock = SimpleNamespace(time=lambda: state.image_time + state.delay)
    monkeypatch.setattr("elesim_robot.camera.gravity.time", clock)
    monkeypatch.setattr("elesim_robot.camera.zed.time", clock)
    info = sl.Camera.get_camera_information

    def configured(self, resolution):
        result = info(self, resolution)
        result.sensors_configuration = SimpleNamespace(
            camera_imu_transform=SimpleNamespace(m=state.transform),
            gyroscope_parameters=SimpleNamespace(is_available=True),
            accelerometer_parameters=SimpleNamespace(is_available=True),
        )
        return result

    def timestamp(offset):
        return SimpleNamespace(get_nanoseconds=lambda: round((state.image_time + offset)*1e9))

    def read(self, sensors, reference):
        assert reference == "image"
        sensors.image_sync_trigger = state.sync
        sensors.get_imu_data = lambda: SimpleNamespace(
            is_available=state.available, timestamp=timestamp(state.offset),
            get_linear_acceleration=lambda: state.acceleration,
            get_angular_velocity=lambda: state.rate,
        )
        return state.error

    sl.Camera.get_camera_information = configured
    sl.Camera.get_timestamp = lambda self, reference: timestamp(0.)
    sl.Camera.get_sensors_data = read
    sl.SensorsData = SimpleNamespace
    return state


def observe(camera, state, count=1):
    for _ in range(count):
        state.image_time += .05
        frame = camera.capture()
        up = camera.static_up_optical(frame, state.q)
    return up


@pytest.mark.parametrize(("field", "unsafe"), [
    ("sync", 0), ("offset", .006), ("delay", .16), ("available", False), ("error", 1),
    ("rate", (0., 0., 2.)), ("rate", (np.nan, 0., 0.)), ("acceleration", (0., 0., 0.)),
    ("acceleration", (-9.80665, .25, 0.)), ("acceleration", (0., np.inf, 0.)),
    ("q", None), ("q", (.103, .2, .3, .4)), ("q", (.1, .22, .3, .4)),
])
def test_specific_force_needs_a_complete_stationary_window(imu_sdk, field, unsafe):
    camera = ZedMiniCamera(color_width=4, color_height=2)
    camera.start()
    assert observe(camera, imu_sdk, 7) is None
    assert observe(camera, imu_sdk, 3) == pytest.approx([0., -1., 0.])
    previous = getattr(imu_sdk, field)
    setattr(imu_sdk, field, unsafe)
    assert observe(camera, imu_sdk) is None
    setattr(imu_sdk, field, previous)
    assert observe(camera, imu_sdk, 4) is None
    assert observe(camera, imu_sdk, 10) == pytest.approx([0., -1., 0.])
    camera.stop()


def test_explicitly_disable_sdk_auto_flip_on_an_inverted_mount(imu_sdk):
    imu_sdk.sl.InitParameters.camera_image_flip = "auto"
    camera = ZedMiniCamera(color_width=4, color_height=2)
    camera.start()
    assert observe(camera, imu_sdk, 10) == pytest.approx([0., -1., 0.])
    camera.stop()


@pytest.mark.parametrize("invalid", ["missing", "mirror", "bad_axis", "auto_flip", "placeholder"])
def test_unverified_imu_calibration_disables_only_gravity(imu_sdk, invalid):
    if invalid == "missing":
        imu_sdk.transform = None
    elif invalid == "mirror":
        imu_sdk.transform[2, 2] = -1
    elif invalid == "bad_axis":
        imu_sdk.sl.InitParameters.coordinate_system = "world"
    elif invalid == "auto_flip":
        # A driver ignoring the requested setting cannot verify native axes.
        imu_sdk.sl.InitParameters.camera_image_flip = property(lambda self: "auto", lambda self, value: None)
    else:
        imu_sdk.transform = np.eye(4)
    camera = ZedMiniCamera(color_width=4, color_height=2)
    camera.start()
    assert observe(camera, imu_sdk, 15) is None
    assert camera.capture().depth_scale == .001
    camera.stop()


def test_imu_restarts_on_clock_step_fallback_or_vendor_exception(imu_sdk):
    camera = ZedMiniCamera(color_width=4, color_height=2)
    camera.start()
    assert observe(camera, imu_sdk, 10) is not None
    imu_sdk.image_time -= .05
    assert observe(camera, imu_sdk) is None
    assert observe(camera, imu_sdk, 10) is not None
    frame = camera.capture()
    frame.image_timestamp = False
    assert camera.static_up_optical(frame, imu_sdk.q) is None
    assert observe(camera, imu_sdk, 4) is None

    def offline(*_):
        raise RuntimeError("IMU offline")

    imu_sdk.sl.Camera.get_sensors_data = offline
    assert observe(camera, imu_sdk, 10) is None
    camera.stop()


def test_gravity_matches_published_frame_before_wire_rotation(imu_sdk):
    sent = []
    camera = ZedMiniCamera(color_width=4, color_height=2)
    capture = camera.capture
    reports = []

    def next_frame(**kwargs):
        if len(sent) >= 10:
            reports.append(worker.status()["slam_gravity"])
        if len(sent) == 11:
            raise RuntimeError("finished")
        imu_sdk.image_time += .05
        return capture(**kwargs)

    def publish(frame):
        sent.append(frame)
        return len(sent) != 11

    camera.capture = next_frame
    worker = CameraPublisherThread(
        "/left", endpoint_id="robot-a", boot_id="boot", dds_settings=DdsRuntimeSettings(),
        width=4, height=2, fps=20, wire_format="encoded-rgbd-v1", color_codec="raw",
        rotate_180=True, camera_factory=lambda **_: camera,
        publisher_factory=lambda *_a, **_kw: SimpleNamespace(publish=publish, close=lambda: None),
        arm_history=SimpleNamespace(at=lambda stamp: imu_sdk.q),
    )
    worker._run()
    assert worker.status()["error"] == repr(RuntimeError("finished"))
    assert reports == [dict(seq=10, stamp=sent[9].ts, up_optical=[0., -1., 0.],
                            calibration_id=sent[9].metadata.calibration_id), None]
    assert reports[0]["calibration_id"].startswith("zedm-v1:r180:")
