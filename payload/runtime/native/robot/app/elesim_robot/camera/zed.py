"""ZED Mini stereo color images and registered metric depth."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any

import numpy as np

from elesim_protocol.rgbd import RgbdIntrinsics

from .gravity import ZedStaticGravity


@dataclass
class ZedFrame:
    color_bgr: np.ndarray
    depth_raw: np.ndarray
    depth_scale: float
    intrinsics: RgbdIntrinsics
    right_color_bgr: np.ndarray | None = None
    right_intrinsics: RgbdIntrinsics | None = None
    ts: float = 0.0
    image_timestamp: bool = False


class ZedMiniCamera:
    def __init__(self, *, color_width=640, color_height=480, fps=30) -> None:
        try:
            import pyzed.sl as sl
        except ImportError as exc:
            raise RuntimeError("ZED SDK Python binding pyzed.sl is unavailable") from exc
        self._sl = sl
        self._width, self._height, self._fps = int(color_width), int(color_height), int(fps)
        self._camera: Any = None

    def start(self) -> None:
        if self._camera is not None:
            return
        sl = self._sl
        devices = [d for d in sl.Camera.get_device_list()
                   if d.camera_model == sl.MODEL.ZED_M
                   and d.camera_state == sl.CAMERA_STATE.AVAILABLE
                   and int(d.serial_number) > 0]
        if not devices:
            raise RuntimeError("No ZED Mini video device detected; check the USB 3 connection")
        params = sl.InitParameters()
        params.set_from_serial_number(devices[0].serial_number)
        params.camera_resolution = sl.RESOLUTION.HD720
        params.camera_fps = self._fps
        params.coordinate_units = sl.UNIT.MILLIMETER
        # Keep the physical left eye and native axes stable even when the
        # wrist starts upside down. Only the publisher rotates for display.
        if hasattr(sl, "FLIP_MODE"):
            params.camera_image_flip = sl.FLIP_MODE.OFF
        params.depth_mode = sl.DEPTH_MODE.QUALITY
        camera = sl.Camera()
        error = camera.open(params)
        if error != sl.ERROR_CODE.SUCCESS:
            camera.close()
            raise RuntimeError(f"ZED Mini open failed: {error}")
        self._camera = camera
        self._resolution = sl.Resolution(self._width, self._height)
        self._image, self._right_image, self._depth = sl.Mat(), sl.Mat(), sl.Mat()
        self._runtime = sl.RuntimeParameters()
        information = camera.get_camera_information(self._resolution)
        self._gravity = ZedStaticGravity(sl, params, information)
        calibration = information.camera_configuration.calibration_parameters
        self._intrinsics = self._intrinsics_from_calibration(calibration.left_cam)
        self._right_intrinsics = self._intrinsics_from_calibration(calibration.right_cam)
        self._serial = int(devices[0].serial_number)
        # SDK baseline uses the configured coordinate unit, here millimetres.
        # Missing calibration never implies the nominal CAD baseline.
        self._baseline_um = 0
        if hasattr(calibration, "get_camera_baseline"):
            baseline_mm = float(calibration.get_camera_baseline())
            if np.isfinite(baseline_mm) and 0 < baseline_mm < 1000:
                self._baseline_um = round(baseline_mm * 1000)

    def static_up_optical(self, frame: ZedFrame, arm_q) -> list[float] | None:
        """Read the IMU for the current IMAGE before the next grab."""
        return self._gravity.observe(self._camera, frame, arm_q)

    def optical_calibration_id(self, *, rotate_180: bool) -> str:
        """Identify the rectified pair and wire orientation, independent of arm mounting."""
        def eye(intr):
            return [intr.width, intr.height, intr.fx, intr.fy, intr.cx, intr.cy]

        pair = dict(serial=self._serial, left=eye(self._intrinsics),
                    right=eye(self._right_intrinsics), baseline_um=self._baseline_um,
                    rotate_180=rotate_180)
        fingerprint = hashlib.sha256(json.dumps(
            pair, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return f"zedm-v1:r{180 if rotate_180 else 0}:b{self._baseline_um}:{fingerprint}"

    def _intrinsics_from_calibration(self, calibration: Any) -> RgbdIntrinsics:
        return RgbdIntrinsics(
            float(calibration.fx),
            float(calibration.fy),
            float(calibration.cx),
            float(calibration.cy),
            self._width,
            self._height,
        )

    def capture(self, *, timeout_ms=1000) -> ZedFrame:
        if self._camera is None:
            raise RuntimeError("ZED Mini is not started")
        sl = self._sl
        error = self._camera.grab(self._runtime)
        if error != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED Mini grab failed: {error}")
        capture_time = time.time()
        image_timestamp = False
        if hasattr(self._camera, "get_timestamp") and hasattr(sl, "TIME_REFERENCE"):
            sensor_time = self._camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()/1e9
            if np.isfinite(sensor_time) and sensor_time > 0 and abs(sensor_time-capture_time) < 5:
                capture_time = float(sensor_time)
                image_timestamp = True
        for error in (
            self._camera.retrieve_image(self._image, sl.VIEW.LEFT, sl.MEM.CPU, self._resolution),
            self._camera.retrieve_image(self._right_image, sl.VIEW.RIGHT, sl.MEM.CPU, self._resolution),
            self._camera.retrieve_measure(self._depth, sl.MEASURE.DEPTH, sl.MEM.CPU, self._resolution),
        ):
            if error != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED Mini stereo RGB-D retrieval failed: {error}")
        color = self._image.get_data()[..., :3].copy(order="C")
        right_color = self._right_image.get_data()[..., :3].copy(order="C")
        millimeters = np.asarray(self._depth.get_data())
        valid = np.isfinite(millimeters) & (millimeters > 0) & (millimeters <= 65535)
        depth = np.where(valid, np.rint(millimeters), 0).astype(np.uint16)
        return ZedFrame(
            color,
            depth,
            0.001,
            self._intrinsics,
            right_color_bgr=right_color,
            right_intrinsics=self._right_intrinsics,
            ts=capture_time,
            image_timestamp=image_timestamp,
        )

    def stop(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None
