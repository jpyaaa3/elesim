"""Optional synthetic relief scene for the Genesis SLAM step probe.

Schema 1 carries geometry only. Bevels, ribs and louvers acquire contrast
from the renderer's lighting and have matching depth in the LiDAR replica.
The port is a closed visual landmark, never an arm insertion target.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from elesim_sim.vision.sim_camera.async_worker import CameraRenderSpec, movable_urdf_joint_names


class _Mesh:
    """Join strips of quads into one static triangular OBJ in world metres."""

    def __init__(self):
        self.vertices = {}
        self.faces = []

    def quad(self, a, b, c, d):
        i, j, k, l = (self.vertices.setdefault(p, len(self.vertices)+1) for p in (a, b, c, d))
        self.faces.extend(((i, j, k), (i, k, l)))

    def strip(self, outer, inner):
        for i in range(len(outer)):
            self.quad(outer[i-1], outer[i], inner[i], inner[i-1])

    def obj(self):
        vertices = (f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in self.vertices)
        faces = (f"f {a} {b} {c}\n" for a, b, c in self.faces)
        return ("".join(vertices) + "".join(faces)).encode("ascii")


def _room():
    mesh = _Mesh()
    # Same inward-facing shell and separate z=0 Plane as the plain room.
    floor = [(-1.7, -1.4, 0.), (2., -1.4, 0.), (2., 1.5, 0.), (-1.7, 1.5, 0.)]
    ceiling = [(x, y, 1.8) for x, y, _ in floor]
    mesh.strip(ceiling, floor)
    mesh.quad(*reversed(ceiling))

    # In each wall's local chart u increases to the left when facing it.
    # Relief extends into the room, with an open back flush against the wall.
    def front(u, z, depth):
        return (2.-depth, u, z)

    def right(u, z, depth):
        return (u, -1.4+depth, z)

    def left(u, z, depth):
        return (-u, 1.5-depth, z)

    def panel(wall, u, z, width, height, depth, bevel):
        def corners(inset, lift):
            w, h = width/2-inset, height/2-inset
            return [wall(u+du, z+dz, lift) for du, dz in ((-w, -h), (-w, h), (w, h), (w, -h))]

        top = corners(bevel, depth)
        mesh.strip(corners(0., 0.), top)
        mesh.quad(*top)

    # The hand-eye optical axis sweeps near y=-.07, z=.76 in the standard
    # out-and-back arm trial. A deep octagonal flange frames four vent slats.
    def rim(radius, depth):
        r, s = radius, radius*.4142
        return [front(-.07+y, .76+z, depth) for y, z in
                ((-r, -s), (-r, s), (-s, r), (s, r), (r, s), (r, -s), (s, -r), (-s, -r))]

    profile = [rim(.52, 0.), rim(.445, .18), rim(.39, .18), rim(.335, 0.)]
    for outer, inner in zip(profile, profile[1:]):
        mesh.strip(outer, inner)
    for dz, width in ((-.21, .39), (-.07, .61), (.07, .61), (.21, .39)):
        panel(front, -.07, .76+dz, width, .106, .09, .047)

    # Continuous wall bands extend beyond the central field of view.
    panel(front, -.99, .76, .74, .14, .08, .055)
    panel(front, .97, .76, .98, .14, .08, .055)
    panel(front, -.98, .36, .66, .44, .16, .095)
    panel(front, -.98, 1.13, .65, .28, .065, .05)
    for u, height in ((.59, .49), (.81, .67), (1.03, .40)):
        panel(front, u, .93+height/2, .17, height, .11, .06)
    panel(front, .96, .43, .92, .18, .085, .06)

    # Asymmetric side returns for the body sensor. No relief in the travel
    # corridor x < 1.72, |y| < 1, and no extra floor or overhead surfaces.
    panel(right, 1.17, .70, .82, 1.30, .31, .12)
    panel(right, -.79, .44, .52, .72, .17, .075)
    panel(left, -.48, .53, 1.22, .92, .34, .18)
    return mesh


def inspection_room(root: Path, data: Path) -> CameraRenderSpec:
    """Build a run-owned fixture without modifying the plain room or its recipe."""
    directory = root/"inspection-room"
    directory.mkdir(parents=True, exist_ok=False)
    mesh = _room()
    obj = mesh.obj()
    (directory/"inspection.obj").write_bytes(obj)
    item = dict(object_id="inspection", label="Relief wall and closed vent", role="obstacle",
                mesh_file="inspection.obj", sha256=hashlib.sha256(obj).hexdigest(),
                observed_points=len(mesh.vertices), predicted_points=0)
    scene = dict(schema_version=1, scene_id="step_inspection_room", frame_id="world", units="m",
                 provenance=dict(synthetic=True, fixture="closed_vent_v1"), objects=[item])
    manifest = directory/"scene.json"
    manifest.write_text(json.dumps(scene), encoding="utf-8")
    path = str(data/"models/assemblies/zed-mini/robot.physics.urdf")
    return CameraRenderSpec(
        path, (0., 0., .32), (0., 0., 0.), False, False, .01, (0., 0., -9.81), 4, True,
        robot_joint_names=movable_urdf_joint_names(path),
        mock_assets=(str(data/"models/objects/demo_box.obj"),),
        scene_manifest=str(manifest), scene_revision=hashlib.sha256(manifest.read_bytes()).hexdigest())
