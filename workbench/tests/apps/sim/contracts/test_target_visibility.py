"""Tests for sim eye-camera target projection."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from elesim_sim.vision.sim_camera.mount import Node9EyeInHandCamera, intrinsics_from_fov
from .sim_target_visibility import project_from_eye_camera, project_world_point


@pytest.mark.parametrize("point,visible", [
    pytest.param((0., 0., 2.), True, id="center"),
    pytest.param((0., 0., -1.), False, id="behind"),
    pytest.param((5., 0., 1.), False, id="outside-right"),
])
def test_target_visibility(point, visible):
    projection = project_world_point(
        object_world=point, camera_origin=(0., 0., 0.), camera_look=(0., 0., 1.),
        camera_right=(1., 0., 0.), width=640, height=480, fov_deg=60.,
    )
    assert projection.in_frame is visible
    assert projection.z_cam_m == point[2]
    if visible:
        assert (projection.u_norm, projection.v_norm) == pytest.approx((0., 0.), abs=.005)
    elif point[0]:
        assert projection.u_norm > 1.


def test_eye_camera_uses_vertical_fov_and_genesis_axes_for_off_center_target():
    transform = np.eye(4)
    transform[:3, 3] = [1., 2., 3.]
    eye = Node9EyeInHandCamera(
        camera=SimpleNamespace(get_transform=lambda: transform),
        intrinsics=intrinsics_from_fov(width=640, height=480, fov_deg=90.),
    )
    # Genesis looks down -Z. At 2 m depth, +1 m right and +0.5 m up
    # move the pixel by (+120, -60) from the raster centre.
    projection = project_from_eye_camera(eye, [2., 2.5, 1.])
    assert projection is not None and projection.in_frame
    assert (projection.u_px, projection.v_px) == pytest.approx((439.5, 179.5))
