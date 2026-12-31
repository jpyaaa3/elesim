"""Opt-in textured Sim fixture. Geometry comes from the fixed-base vent trial."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from elesim_pilot.slam.export import export_environment
from elesim_sim.vision.sim_camera.async_worker import CameraRenderSpec, movable_urdf_joint_names
from workbench.tests.system.slam_step_vent import LOOK_AT, OBSERVER, _duct, _room


# BGR artwork. Each atlas slot includes an eight-pixel mip filter margin.
_INK, _WHITE = (48, 40, 32), (224, 230, 227)
_YELLOW, _TEAL, _RED = (34, 183, 244), (143, 132, 19), (40, 82, 217)
_BOTTOM = .36
_SLOTS = {
    "front": (0, 0, 1024, 640), "wall": (1024, 0, 1024, 640),
    "left": (0, 640, 1344, 352), "right": (0, 992, 1344, 352),
    "bottom": (0, 1344, 1344, 352), "top": (0, 1696, 1344, 352),
    "end": (1344, 640, 704, 704), "floor": (1344, 1344, 704, 704),
}


def _bolt(tile, x, y, r):
    cv2.circle(tile, (x, y), r, _INK, -1)
    cv2.circle(tile, (x-1, y-1), r-2, _WHITE, -1)
    cv2.line(tile, (x-r//2, y), (x+r//2, y), _INK, 1)


def _wall(tile, front):
    tile[:] = (188, 188, 177)
    tile[-54:] = _INK
    tile[-66:-60] = _TEAL
    for u in range(0, 1008, 144):
        for v in range(0, 624, 208):
            cv2.rectangle(tile, (u, v), (u+143, v+207), _INK, 1)
            cv2.rectangle(tile, (u+2, v+2), (u+141, v+205), _WHITE, 1)
            for x in (u+9, u+134):
                _bolt(tile, x, v+10, 3)
    if not front:
        return
    row, col = np.indices(tile.shape[:2])
    # All four wall sectors and the recessed ring use the same YZ chart.
    y = 1.5 - col*2.9/1007
    z = 1.8 - row*1.8/623
    edge = np.maximum(abs(y)-.17, np.maximum(z-.66, _BOTTOM-z))
    tile[edge < .12] = _INK
    tile[(edge > .043) & (edge < .106)] = (106, 100, 89)
    tile[(edge > .05) & (edge < .091) & ((col+row) % 20 < 10)] = _YELLOW
    tile[(edge > .009) & (edge < .036)] = (163, 157, 141)
    for x in (456, 586):
        for v in (389, 505):
            _bolt(tile, x, v, 4)
    cv2.rectangle(tile, (449, 302), (593, 344), _INK, -1)
    cv2.rectangle(tile, (454, 308), (516, 338), _YELLOW, -1)
    cv2.putText(tile, "VENT", (458, 330), cv2.FONT_HERSHEY_DUPLEX, .66, _INK, 1, cv2.LINE_AA)
    cv2.putText(tile, "V-07", (523, 331), cv2.FONT_HERSHEY_DUPLEX, .74, _WHITE, 2, cv2.LINE_AA)


def _pipe(tile, name):
    """Continuous station marks across all four walls, measured from x=.84."""
    tile[:] = (158, 152, 137)
    tile[:16] = tile[-16:] = _INK
    tile[16:19] = tile[-19:-16] = _WHITE
    color = dict(left=_TEAL, right=_RED, bottom=_YELLOW, top=_WHITE)[name]
    # The right wall is viewed from +Y. Reverse the X scale there to keep
    # the distance labels upright on both sides.
    side = name in ("left", "right")
    sign = -1 if name == "right" else 1
    width = tile.shape[1] - 1
    mid = 196 if side else 168
    tile[mid-35:mid+36] = _INK
    tile[mid-28:mid+29] = color
    for cm in range(0, 131, 5):
        x = round(width*cm/130)
        if sign < 0:
            x = width-x
        if cm % 20 or not cm:
            cv2.line(tile, (x, 27), (x, 52 if cm % 10 else 73), _INK, 5)
            if cm % 20 == 10:
                arrow = np.array([(x-sign*16, mid-20), (x+sign*6, mid), (x-sign*16, mid+20)])
                cv2.polylines(tile, [arrow.astype(np.int32)], False, _INK, 10)
            continue
        tile[:, x-4:x+5] = _INK
        tile[:, x+5:x+8] = _WHITE
        for dx in (-16, 16):
            for y in (40, 296):
                _bolt(tile, x+dx, y, 7)
        if side:
            label = str(cm)
            cv2.rectangle(tile, (x-50, 77), (x+50, 136), _INK, -1)
            cv2.putText(tile, label, (x-15*len(label), 122), cv2.FONT_HERSHEY_DUPLEX,
                        1.5, _WHITE, 3, cv2.LINE_AA)


def _atlas():
    atlas = np.empty((2048, 2048, 3), np.uint8)
    rng = np.random.default_rng(135)
    for name, (x, y, w, h) in _SLOTS.items():
        tile = np.empty((h-16, w-16, 3), np.uint8)
        if name in ("front", "wall"):
            _wall(tile, name == "front")
        elif name == "end":
            tile[:] = (126, 119, 105)
            cv2.rectangle(tile, (36, 36), (651, 651), _INK, 36)
            cv2.rectangle(tile, (64, 64), (623, 623), _YELLOW, 9)
            for u in (106, 582):
                for v in (106, 582):
                    _bolt(tile, u, v, 22)
            cv2.circle(tile, (344, 344), 211, _INK, -1)
            cv2.circle(tile, (344, 344), 192, _WHITE, 7)
            cv2.putText(tile, "V-07", (193, 353), cv2.FONT_HERSHEY_DUPLEX, 4., _YELLOW, 10, cv2.LINE_AA)
            cv2.putText(tile, "130 cm", (235, 435), cv2.FONT_HERSHEY_DUPLEX, 2., _WHITE, 5, cv2.LINE_AA)
        elif name == "floor":
            tile[:] = (112, 108, 101)
            tile[:, ::172] = tile[::172] = _INK
            cv2.rectangle(tile, (202, 37), (508, 507), _YELLOW, 8)
            for u in (224, 486):
                for v in range(80, 475, 62):
                    cv2.arrowedLine(tile, (u, v+23), (u, v), _YELLOW, 4, tipLength=.4)
        else:
            _pipe(tile, name)
        # Subtle mottling under the stencils. Use deterministic integer
        # interpolation so repeated runs share the same source pixels.
        noise = rng.integers(0, 24, (h//12, w//12), dtype=np.uint8)
        grain = cv2.resize(noise, (w-16, h-16), interpolation=cv2.INTER_LINEAR_EXACT)
        tile[:] = np.clip(tile.astype(np.int16) + grain[..., None] - 12, 0, 255)
        atlas[y:y+h, x:x+w] = cv2.copyMakeBorder(tile, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    return atlas


def _uv(triangle):
    x, y, z = triangle.T
    axis = np.argmax(abs(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])))
    if np.all(x == 2.14):
        name, u, v = "end", (.17-y)/.34, (.66-z)/(.66-_BOTTOM)
    elif axis == 0:
        name = "front" if .84 <= x.min() and x.max() <= .857 else "wall"
        u, v = (1.5-y)/2.9, (1.8-z)/1.8
    elif np.all(y == .17) or np.all(y == -.17):
        name = "left" if y[0] > 0 else "right"
        u = (x-.84)/1.30 if name == "left" else (2.14-x)/1.30
        v = (.66-z)/(.66-_BOTTOM)
    elif np.all(z == _BOTTOM) or np.all(z == .66):
        name = "bottom" if z[0] == _BOTTOM else "top"
        u, v = (x-.84)/1.30, (.17-y)/.34 if name == "bottom" else (.17+y)/.34
    elif axis == 1:
        name, u, v = "wall", (x+1.7)/3.88, (1.8-z)/1.8
    elif np.all(z == 0.) and x.max() <= .84:
        name, u, v = "floor", (1.5-y)/2.9, (.84-x)/2.54
    else:
        name, u, v = "wall", (1.5-y)/2.9, (2.18-x)/3.88
    ox, oy, width, height = _SLOTS[name]
    # OBJ uses lower-left coordinates. Anchor UVs at the outer texel centres.
    return np.column_stack(((ox+8.5+u*(width-17))/2048, 1.-(oy+8.5+v*(height-17))/2048))


def _geometry():
    room, duct = _room(), _duct(bottom=_BOTTOM)
    # Schema 2 replaces Sim's Plane. Positive winding keeps the collision
    # shell behind the walking surface, below world z=0.
    room.quad((-1.7, -1.4, 0.), (.84, -1.4, 0.), (.84, 1.5, 0.), (-1.7, 1.5, 0.))
    vertices = np.array([*room.vertices, *duct.vertices])
    faces = np.vstack((room.faces, np.asarray(duct.faces)+len(room.vertices))) - 1
    return vertices, faces, np.array([_uv(tri) for tri in vertices[faces]])


def painted_room(room: Path, data: Path) -> CameraRenderSpec:
    """Generate a run-owned synthetic environment with no measured coverage."""
    vertices, faces, uv = _geometry()
    body = np.eye(4)
    body[2, 3] = .32
    manifest = export_environment(
        room/"painted-room", vertices, faces, _atlas(), uv, np.zeros(len(faces), bool),
        world_from_map=np.eye(4), trajectory=body[None], scene_id="synthetic_painted_vent",
        sensor="lidar", alignment="synthetic-world-identity", calibration_id="synthetic-painted-vent-v1")
    path = str(data/"models/assemblies/zed-mini/robot.physics.urdf")
    return CameraRenderSpec(
        path, (0., 0., .32), (0., 0., 0.), False, False, .01, (0., 0., -9.81), 4, True,
        observer_pos=OBSERVER, observer_lookat=LOOK_AT, robot_joint_names=movable_urdf_joint_names(path),
        mock_assets=(str(data/"models/objects/demo_box.obj"),),
        scene_manifest=str(manifest), scene_revision=sha256(manifest.read_bytes()).hexdigest())
