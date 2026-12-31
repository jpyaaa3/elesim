"""Nominal Go2/ZED Mini shapes for rejecting observations of the robot.

All volumes are in Go2 body metres. Boxes are [minimum, maximum] and
capsules are [ax, ay, az, bx, by, bz, radius]. The approximations describe
sensor returns only. They cannot certify collision clearance.
"""
from __future__ import annotations

from itertools import product
import math

import numpy as np

from elesim_pilot.robot.arm.iklib.kinematics import _forward_link_tf


GEOMETRY_VERSION = "go2-zed-mini-v1"

# Body visual bounds and head collision shapes from robot.urdf. Without
# time-matched leg angles, cover the hip, knee and shank in ready/standing
# postures. Keep the nominal floor at -0.32 m clear, even under the feet.
# Below the shank boxes use only small ankle regions. A 213 mm thigh and
# calf at stand/ready angles put the front feet at X = .178 to .193 m and
# the rear feet at -.271 to -.193 m. Include the lower shank down to the
# standing front ankle, leaving 19 mm above the nominal floor. Foot bottoms,
# wide steps, crouches and strong base tilt are ambiguous without leg FK.
_BODY = np.array([
    [[-.204, -.100, -.110], [.340, .100, .090]],
    *[[[x0, y0, -.270], [x1, y1, .065]]
      for x0, x1 in ((-.415, -.135), (-.025, .265))
      for y0, y1 in ((-.216, -.044), (.044, .216))],
    *[[[x0, y0, -.301], [x1, y1, -.255]]
      for x0, x1 in ((-.340, -.160), (.108, .225))
      for y0, y1 in ((-.202, -.112), (.112, .202))],
])
# Plate and rear support from planning/zed-mini/metadata.json, and housing
# mesh bounds in its sliding frame. No model or mesh reads in the scan loop.
_PLATE = np.array([[[-.55, -.1, -.05], [0., .1, 0.]],
                   [[-.55, -.065, 0.], [-.4, .065, .105]]])
_HOUSING = np.array([[[-.201, -.060, -.0069], [0., .060, .163]]])

# Local mesh bounds from assemblies/zed-mini. Crosswise capsules keep the end
# of node9 behind the lens. Two per finger enclose 70 x 50 mm, including the
# full 20 mm stroke along each claw's local Z (the four-axis q omits it).
_CLAWS = (("gripper_claw_left", -.020, .013), ("gripper_claw_right", -.013, .020))
_DISTAL = (
    ("node9", (.025, -.044, 0.), (.025, .044, 0.), .044),
    ("gripper_base", (.00525, -.05, -.01675), (.00525, .05, -.01675), .035),
    *((name, (0., y, z0), (0., y, z1), radius)
      for name, z0, z1 in _CLAWS
      for y, radius in ((-.022, .0334), (-.057, .0282))),
    ("camera", (-.06485, .015125, 0.), (.06035, .015125, 0.), .021),
)
_CHAIN = ("wedge", *(f"node{i}" for i in range(10)))
_REQUIRED = {"housing", *_CHAIN, *(part[0] for part in _DISTAL)}
_BENDS = np.array([(min(i, 5), max(0, i-5)) for i in range(10)])
_LENGTH = np.array([.041] + [.050]*9)


def _boxes(pose, bounds):
    """Axis-aligned bounds after mounting a local cuboid in the body frame."""
    position, rotation = pose
    low, high = bounds[:, 0], bounds[:, 1]
    center = .5 * (low + high) @ rotation.T + position
    extent = .5 * (high - low) @ np.abs(rotation.T)
    return np.stack((center - extent, center + extent), axis=1)


def _unobserved(plate, lower, upper):
    # Bound an unmeasured arm independently of scene or previous samples.
    # After five equal bends its pivot in the bend plane is sum L exp(i*k*a).
    # A sphere around it covers the remaining 200 mm + 155 mm tool as well as
    # all upstream nodes. Sampling a>=0 suffices by symmetry. Inflate the
    # radius by half a sample times the derivative bound L*(1+2+3+4+5).
    angles, step = np.linspace(0., np.pi/5, 145, retstep=True)
    pivot = .05 * np.exp(1j * angles[:, None] * np.arange(1, 6)).sum(axis=1)
    reach = .355 + .75 * step / 2
    housing = _HOUSING.copy()
    housing[0, :, 0] += (lower, upper)
    # The first five links extend at most 250 mm and retract at most 50 mm.
    # Bound each X interval over the entire slide stroke, with two crossed
    # rectangles enclosing the circular section swept by all roll angles.
    cuts = [lower-.405, lower-.305, lower-.205, lower-.105,
            upper+.205, upper+.320, upper+.425, upper+.500, upper+.560, upper+.605]
    boxes = []
    for start, end in zip(cuts, cuts[1:]):
        dx = np.maximum(0., np.maximum(start - upper - pivot.real, lower + pivot.real - end))
        valid = dx <= reach
        radius = np.max(np.abs(pivot.imag[valid]) + np.sqrt(reach**2 - dx[valid]**2))
        half = radius / np.sqrt(2.)
        for y, z in ((radius, half), (half, radius)):
            boxes.append([[.041 + start, -y, .103 - z], [.041 + end, y, .103 + z]])
    swept = _boxes(plate, np.asarray(boxes))
    # This can reject nearby scenery. Deep downward bends are ambiguous
    # with the ground, so stop at the lower shank when no q was measured.
    swept[:, 0, 2] = np.maximum(swept[:, 0, 2], -.270)
    return np.concatenate((_boxes(plate, housing), swept[swept[:, 0, 2] < swept[:, 1, 2]]))


class RobotGeometry:
    """Hold one calibrated Wrist's fixed geometry and evaluate its measured FK."""

    def __init__(self, wrist):
        arm = wrist.arm
        context = arm.context
        if (context.get("fk_root_link") != "plate" or "base_world_T" not in context
                or arm.parent_frame != "node9" or arm._camera_fk is None
                or np.max(np.abs([arm.lower[2], arm.upper[2]])) > np.pi/5 + 1e-9):
            raise ValueError("unsupported arm geometry for Go2 self-filter")
        links = _forward_link_tf(context, np.zeros(4))
        if not _REQUIRED <= links.keys():
            raise ValueError("missing links for Go2 self-filter")
        plate = links["plate"]
        # ArmCameraModel already validated the repeated bend axes. Check the
        # lengths used by this geometry and compile the rigid tool in node9
        # coordinates once. One rolling scan can need many distinct FK poses.
        pivots = np.asarray([links[name][0] for name in _CHAIN])
        nominal = np.column_stack((np.r_[0., _LENGTH.cumsum()], np.zeros(11), np.full(11, .103)))
        if not np.allclose((pivots-plate[0]) @ plate[1], nominal, rtol=0., atol=1e-8):
            raise ValueError("unexpected link dimensions for Go2 self-filter")
        self._wedge = pivots[0]
        self._rotation = plate[1]
        self._nominal = np.concatenate((_BODY, _boxes(plate, _PLATE), _boxes(links["housing"], _HOUSING)))
        self._unknown = np.concatenate((self._nominal[:-1], _unobserved(plate, arm.lower[0], arm.upper[0])))
        self._lower, self._upper = arm.lower, arm.upper
        self.fixed_boxes = self._nominal[:-1]
        # Broad phase before rolling-scan FK. The housing and any tool
        # capsule lie within this distance of the sliding wedge pivot.
        travel = self._rotation[:, 0] * np.asarray([[arm.lower[0]], [arm.upper[0]]])
        radius = float(_LENGTH.sum()) + .16
        self.sweep_bounds = (self._wedge + travel.min(axis=0) - radius,
                             self._wedge + travel.max(axis=0) + radius)

        def in_tip(name, points):
            p, r = links[name]
            return (np.asarray(points) @ r.T + p - pivots[-1]) @ links["node9"][1]

        self._tool = np.asarray([in_tip(name, (a, b)) for name, a, b, _ in _DISTAL])
        self._fingers = np.asarray([
            in_tip(name, list(product((-.025, .025), (-.070, 0.), (z0, z1))))
            for name, z0, z1 in _CLAWS
        ])
        # Circumscribe 88 x 84 mm wedge and 88 x 70 mm bend segments.
        self._radii = np.array([.061] + [.057]*9 + [part[3] for part in _DISTAL])

    def volumes(self, q):
        """Include the camera housing. Use a swept approximation only when q is absent."""
        if q is None:
            return self._unknown.copy(), np.empty((0, 7))
        return self._measured(q, self._tool)[:2]

    def camera_volumes(self, q):
        """Exclude the housing containing both optical origins, keeping both claws."""
        return self._measured(q, self._tool[:-1])[:2]

    def camera_parts(self, q):
        """Separate the two swept claw cuboids (2 x 8 x 3) for close-up projection."""
        # Retain node9 and the stationary gripper base, excluding the four
        # coarse finger capsules and the housing around the optical origins.
        boxes, capsules, tip, origin = self._measured(q, self._tool[:2])
        return boxes, capsules, self._fingers @ tip.T + origin

    def within_limits(self, values):
        return (values.shape == (4,) and np.isfinite(values).all()
                and not np.any(values < self._lower - 1e-9)
                and not np.any(values > self._upper + 1e-9))

    def _measured(self, q, tool):
        values = np.asarray(q, dtype=float)
        if not self.within_limits(values):
            raise ValueError("invalid Go2 arm joints for self-filter")
        slide, roll, a, b = values
        translation = self._rotation[:, 0] * slide
        boxes = self._nominal.copy()
        boxes[-1] += translation
        # Translate along each parent X before applying its child's bend.
        theta = _BENDS @ values[2:]
        s, c = math.sin(roll), math.cos(roll)
        dx, dz = _LENGTH * np.cos(theta), -_LENGTH * np.sin(theta)
        links = np.column_stack((dx, -s*dz, c*dz)) @ self._rotation.T
        start = self._wedge + translation
        ends = start + links.cumsum(axis=0)
        u, v = math.cos(5*(a+b)), math.sin(5*(a+b))
        tip = self._rotation @ np.array([[u, 0., v], [s*v, c, -s*u], [-c*v, s, c*u]])
        capsules = np.empty((10 + len(tool), 7))
        capsules[0, :3], capsules[1:10, :3], capsules[:10, 3:6] = start, ends[:-1], ends
        capsules[10:, :6] = (tool @ tip.T + ends[-1]).reshape(-1, 6)
        capsules[:, 6] = self._radii[:len(capsules)]
        return boxes, capsules, tip, ends[-1]
