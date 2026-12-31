"""Straight, open inspection duct for the fixed-base Genesis step probe."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from elesim_sim.vision.sim_camera.async_worker import CameraRenderSpec, movable_urdf_joint_names
from workbench.tests.system.slam_step_room import _Mesh


OBSERVER = (.16, -.91, .85)
LOOK_AT = (.54, 0., .495)


def _ring(x, left, right, bottom, top):
    """A face ordered towards the robot (-X), in world metres."""
    return [(x, left, bottom), (x, left, top), (x, right, top), (x, right, bottom)]


def _duct(*, bottom=.29):
    mesh = _Mesh()
    front = _ring(.84, -1.4, 1.5, 0., 1.8)
    rear = _ring(.88, -1.4, 1.5, 0., 1.8)
    # Recess the flange into the slab. No bevel sticks out into the arm
    # preparation sweep or reduces the selected rectangular aperture.
    profile = [
        front,
        _ring(.84, -.28, .28, .18, .77),
        _ring(.857, -.255, .255, .205, .745),
        _ring(.857, -.235, .235, .225, .725),
        _ring(.84, -.21, .21, .25, .70),
        _ring(.84, -.17, .17, bottom, .66),
        _ring(2.14, -.17, .17, bottom, .66),
    ]
    for outer, inner in zip(profile, profile[1:]):
        mesh.strip(outer, inner)
    mesh.quad(*profile[-1])

    # Close the wall and the outside of the duct as one oriented solid.
    back = _ring(2.18, -.21, .21, .25, .70)
    base = _ring(.88, -.21, .21, .25, .70)
    mesh.quad(*reversed(back))
    mesh.strip(back, base)
    mesh.strip(base, rear)
    mesh.strip(rear, front)
    return mesh


def _room():
    # The Sim plane is the floor. Leave the entire +X face for the duct.
    mesh = _Mesh()
    rear = _ring(-1.7, -1.4, 1.5, 0., 1.8)
    front = _ring(.84, -1.4, 1.5, 0., 1.8)
    mesh.quad(*reversed(rear))
    for i in range(3):
        mesh.quad(rear[i], rear[i+1], front[i+1], front[i])
    return mesh


def vent_room(room: Path, data: Path) -> CameraRenderSpec:
    """Pin a run-local schema-1 revision for physics, LiDAR and both cameras."""
    directory = room/"vent-room"
    directory.mkdir(parents=True, exist_ok=False)
    objects = []
    for name, mesh in (("room", _room()), ("duct", _duct())):
        obj = mesh.obj()
        (directory/f"{name}.obj").write_bytes(obj)
        objects.append(dict(object_id=name, label=name, role="obstacle", mesh_file=f"{name}.obj",
                            sha256=hashlib.sha256(obj).hexdigest(),
                            observed_points=len(mesh.vertices), predicted_points=0))
    scene = dict(schema_version=1, scene_id="step_vent_room", frame_id="world", units="m",
                 provenance=dict(synthetic=True, fixture="straight_duct_v1"), objects=objects)
    manifest = directory/"scene.json"
    manifest.write_text(json.dumps(scene), encoding="utf-8")
    path = str(data/"models/assemblies/zed-mini/robot.physics.urdf")
    return CameraRenderSpec(
        path, (0., 0., .32), (0., 0., 0.), False, False, .01, (0., 0., -9.81), 4, True,
        observer_pos=OBSERVER, observer_lookat=LOOK_AT, robot_joint_names=movable_urdf_joint_names(path),
        mock_assets=(str(data/"models/objects/demo_box.obj"),),
        scene_manifest=str(manifest), scene_revision=hashlib.sha256(manifest.read_bytes()).hexdigest())
