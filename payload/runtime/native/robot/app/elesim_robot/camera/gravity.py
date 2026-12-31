"""Estimate local up from a still ZED Mini, without SDK attitude fusion."""
from __future__ import annotations

from collections import deque
import time

import numpy as np


def _optical_rotation(sl, params, information):
    # The publisher's optional 180-degree turn is purely a wire convention.
    # Do not guess the physical axes if the SDK also performs an image flip.
    sensors = information.sensors_configuration
    if (params.coordinate_system != sl.COORDINATE_SYSTEM.IMAGE
            or params.camera_image_flip != sl.FLIP_MODE.OFF
            or not sensors.accelerometer_parameters.is_available
            or not sensors.gyroscope_parameters.is_available):
        return None
    transform = np.asarray(sensors.camera_imu_transform.m, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
            # The IMU and the optical centre are distinct. Reject default
            # identity and impossible offsets in the configured millimetres.
            or not 0 < np.linalg.norm(transform[:3, 3]) < 200):
        return None
    rotation = transform[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        return None
    # SDK camera_imu_transform maps IMU to left camera. Translation does
    # not act on a direction.
    return rotation.copy()


class ZedStaticGravity:
    """Require consecutive image-synchronous measurements and a quiet arm.

    Specific force points up at rest. These gates reject observable motion,
    but an accelerometer alone cannot rule out sustained linear acceleration.
    """

    def __init__(self, sl, params, information):
        self._sl = sl
        self._samples = deque(maxlen=64)
        try:
            self._rotation = _optical_rotation(sl, params, information)
        except Exception:
            # The optional sensor module may be absent on a working RGB-D SDK.
            self._rotation = None

    def observe(self, camera, frame, arm_q):
        if (self._rotation is None or not frame.image_timestamp or arm_q is None
                or not 0 <= time.time() - frame.ts <= .15):
            self._samples.clear()
            return None
        try:
            sample = self._read(camera, frame.ts, arm_q)
        except Exception:
            # A sensor read failure must not take down the RGB-D stream.
            sample = None
        if sample is None:
            self._samples.clear()
            return None
        if self._samples:
            last_image, last_imu = self._samples[-1][:2]
            if not (0 < frame.ts - last_image <= .15 and 0 < sample[1] - last_imu <= .15):
                self._samples.clear()
        self._samples.append(sample)
        while frame.ts - self._samples[0][0] > .6:
            self._samples.popleft()
        if len(self._samples) < 6 or frame.ts - self._samples[0][0] < .4:
            return None
        window = np.asarray(self._samples)
        if np.any(np.ptp(window[:, 2:6], axis=0) > [.002, .015, .015, .015]):
            return None
        force = window[:, 6:]
        mean = force.mean(axis=0)
        if np.max(np.linalg.norm(force - mean, axis=1)) > .12:
            return None
        up = self._rotation @ mean
        return (up / np.linalg.norm(up)).tolist()

    def _read(self, camera, stamp, arm_q):
        sl = self._sl
        sensors = sl.SensorsData()
        if (camera.get_sensors_data(sensors, sl.TIME_REFERENCE.IMAGE) != sl.ERROR_CODE.SUCCESS
                or sensors.image_sync_trigger != 1):
            return None
        imu = sensors.get_imu_data()
        imu_stamp = imu.timestamp.get_nanoseconds() / 1e9
        if not imu.is_available or not 0 < imu_stamp or not abs(imu_stamp - stamp) <= .005:
            return None
        force = np.asarray(imu.get_linear_acceleration(), dtype=float)
        gyro = np.asarray(imu.get_angular_velocity(), dtype=float)
        if (force.shape != (3,) or gyro.shape != (3,)
                or not abs(np.linalg.norm(force) - 9.80665) <= .2  # m/s²
                or not np.linalg.norm(gyro) <= 1.0  # degrees/s
                or len(arm_q) != 4 or not np.isfinite(arm_q).all()):
            return None
        return stamp, imu_stamp, *arm_q, *force
