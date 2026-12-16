from __future__ import annotations

import numpy as np
import pytest

from elesim_sim.vision.sim_camera.mount import (
    ObserverCamera, ObserverViewState, genesis_drag_zoom_delta, genesis_scroll_zoom_delta,
)
from elesim_sim.vision.sim_camera.types import SimCameraIntrinsics


class Camera:
    def __init__(self) -> None:
        self.poses: list[
            tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]
        ] = []

    def set_pose(self, *, pos, lookat, up) -> None:
        self.poses.append((tuple(pos), tuple(lookat), tuple(up)))

    def render(self, *, rgb, depth, force_render=False):
        self.force_render = bool(force_render)
        return (
            np.zeros((48, 64, 3), dtype=np.uint8) if rgb else None,
            np.zeros((48, 64), dtype=np.float32) if depth else None,
            None,
            None,
        )


def observer() -> ObserverCamera:
    return ObserverCamera(
        camera=Camera(),
        intrinsics=SimCameraIntrinsics(100.0, 100.0, 32.0, 24.0, 64, 48),
        pos=(0.0, -2.0, 1.0),
        lookat=(0.0, 0.0, 0.0),
    )


def test_primary_drag_pans_and_tilts_without_moving_or_rolling_the_camera() -> None:
    value = observer()
    original_eye = np.asarray(value.pos)
    original_target = np.asarray(value.lookat)
    original_radius = np.linalg.norm(np.asarray(value.pos) - original_target)

    value.apply_operator_command("orbit", {"dx": 0.2, "dy": -0.1})

    np.testing.assert_allclose(value.pos, original_eye)
    assert not np.allclose(value.lookat, original_target)
    assert value.lookat[0] > original_target[0]
    assert value.lookat[2] > original_target[2]
    assert np.linalg.norm(np.asarray(value.lookat) - original_eye) == pytest.approx(
        original_radius
    )
    np.testing.assert_allclose(value.camera.poses[-1][:2], [value.pos, value.lookat])
    assert value.camera.poses[-1][2] == (0.0, 0.0, 1.0)


def test_zoom_changes_only_the_camera_target_distance() -> None:
    value = observer()
    original_target = np.asarray(value.lookat)
    original_offset = np.asarray(value.pos) - original_target

    value.apply_operator_command("zoom", {"delta": -0.2})

    np.testing.assert_allclose(value.lookat, original_target)
    np.testing.assert_allclose(value.pos, original_target + original_offset * np.exp(-.3))


def test_pan_moves_eye_and_target_together_and_reset_restores_initial_pose() -> None:
    value = observer()
    initial_eye = np.asarray(value.pos)
    initial_target = np.asarray(value.lookat)
    initial_offset = initial_eye - initial_target

    value.apply_operator_command("pan", {"dx": 0.1, "dy": -0.2})

    assert not np.allclose(value.pos, initial_eye)
    np.testing.assert_allclose(np.asarray(value.pos) - np.asarray(value.lookat), initial_offset)

    value.apply_operator_command("reset_view", {})

    np.testing.assert_allclose(value.pos, initial_eye)
    np.testing.assert_allclose(value.lookat, initial_target)


def test_capture_forces_genesis_render_after_pose_update() -> None:
    value = observer()
    value.capture(force_render=True)
    assert value.camera.force_render is True


def test_observer_camera_uses_genesis_scroll_ratio() -> None:
    assert genesis_scroll_zoom_delta(1.0) < 0.0
    assert genesis_scroll_zoom_delta(-1.0) > 0.0
    assert genesis_drag_zoom_delta(0.0, height=540.0) == 0.0


def test_observer_camera_pole_clamp_and_cad_screen_pan() -> None:
    class _Camera:
        def set_pose(self, *, pos, lookat, up):
            self.pos = pos
            self.lookat = lookat
            self.up = up

    camera = _Camera()
    observer = ObserverCamera(
        camera=camera,
        intrinsics=SimCameraIntrinsics(
            fx=1.0, fy=1.0, cx=480.0, cy=270.0, width=960, height=540
        ),
        pos=(0.45, -1.8, 0.55),
        lookat=(0.45, 0.0, 0.25),
    )
    observer.apply_operator_command("orbit", {"dx": 0.0, "dy": 10.0})
    offset = np.asarray(observer.pos) - np.asarray(observer.lookat)
    elevation = np.arctan2(offset[2], np.linalg.norm(offset[:2]))
    assert abs(float(elevation)) <= np.radians(89.0) + 1e-6
    assert camera.up == (0.0, 0.0, 1.0)
    eye_before = np.asarray(observer.pos)
    target_before = np.asarray(observer.lookat)
    forward = target_before - eye_before
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    observer.apply_operator_command("pan", {"dx": 0.1, "dy": 0.1})

    eye_shift = np.asarray(observer.pos) - eye_before
    target_shift = np.asarray(observer.lookat) - target_before
    np.testing.assert_allclose(eye_shift, target_shift)
    assert float(np.dot(eye_shift, right)) > 0.0
    assert float(np.dot(eye_shift, up)) < 0.0


def test_observer_horizontal_drag_keeps_one_screen_direction_above_and_below() -> None:
    def horizontal_motion(look_z: float) -> float:
        observer = ObserverViewState.create(
            res=(960, 540),
            pos=(0.0, 0.0, 0.0),
            lookat=(1.0, 0.0, look_z),
        )
        before = np.asarray(observer.lookat) - np.asarray(observer.pos)
        before /= np.linalg.norm(before)
        right = np.cross(before, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)

        observer.apply_operator_command("orbit", {"dx": 0.05, "dy": 0.0})

        after = np.asarray(observer.lookat) - np.asarray(observer.pos)
        after /= np.linalg.norm(after)
        return float(np.dot(after - before, right))

    assert horizontal_motion(-0.7) > 0.0
    assert horizontal_motion(0.7) > 0.0
