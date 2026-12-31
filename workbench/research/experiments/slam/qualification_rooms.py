"""Disjoint analytical SLAM scenes and sampled poses for the sensor generator.

Use "practice" for development. Reserve both other layouts until the candidate,
metrics and gates are frozen. A seed selects texture only. All paths start with
T_WB = I, body z = 0 above a floor at -0.32 m. The generator applies T_WB @ PLATE
before wrist FK. The room and poses are evaluator data, never replay channels.

These 15 Hz kinematic paths do not model contacts, robot occlusion, vibration or
hardware commands. S10 uses box geometry compatible with the surface evaluator.
The existing perturb_rooms.Terrain ramp remains a separate development check.
"""
from __future__ import annotations

import numpy as np

from .perturb_rooms import PLATE
from .room import Room, pose


LAYOUTS = ("practice", "gallery", "alcove")
COUNTS = {f"S{i:02d}": 33 for i in range(1, 11)}
COUNTS.update(S07=49, S08=65, S09=41)


def _layout(layout):
    # Enclosure followed by five occluders. Keep a clear route along +X and
    # vary both the profile of the two sides and the depth of the back wall.
    if layout == "practice":
        return [
            [(-2.55, -2.35, -.32), (3.75, 2.15, 2.25)],
            [(2.48, -1.52, -.32), (3.02, -1.04, .57)],
            [(2.65, 1.16, -.32), (3.75, 1.64, 1.53)],
            [(-.56, 1.46, -.32), (.36, 2.15, .41)],
            [(-2.55, -.67, -.32), (-1.96, .23, .99)],
            [(-.28, -2.35, -.32), (1.24, -1.74, 1.16)],
        ]
    if layout == "gallery":
        # Two matching pillars and long side plinths around a deep open bay.
        return [
            [(-3.42, -2.04, -.32), (4.32, 2.48, 2.64)],
            [(2.36, -1.38, -.32), (2.69, -1.05, 2.64)],
            [(2.36, 1.05, -.32), (2.69, 1.38, 2.64)],
            [(-2.61, 1.51, -.32), (.56, 2.48, .44)],
            [(-2.78, -.92, -.32), (-2.44, -.18, 1.72)],
            [(-1.77, -2.04, -.32), (1.51, -1.45, .25)],
        ]
    if layout == "alcove":
        # An offset doorway, side partition and rear cabinet hide separate bays.
        return [
            [(-2.85, -2.76, -.32), (3.54, 3.07, 2.18)],
            [(2.04, -2.76, -.32), (2.23, -.97, 2.18)],
            [(2.91, 1.16, -.32), (3.11, 3.07, 2.18)],
            [(-.81, 1.42, -.32), (1.37, 1.60, 1.73)],
            [(-2.85, .57, -.32), (-2.06, 1.84, .75)],
            [(-1.27, -2.33, -.32), (-.81, -1.20, 1.21)],
        ]
    raise ValueError("unknown qualification layout")


def _scene(layout, case, seed):
    boxes = _layout(layout)
    room = Room(seed)
    if case == "S08":
        # Give the two forward occluders the same appearance, independently
        # of the surrounding geometry that can disambiguate the revisit.
        room.tiles[12:18] = room.tiles[6:12]
    if case == "S10":
        # Two successive treads on one side, a wall-mounted shelf on the other.
        wall = boxes[0][1][0]
        x = 1.95 + .25 * (wall - 3.5)
        boxes.extend([
            [(x, -.74, -.32), (x+.35, -.11, -.18)],
            [(x+.35, -.74, -.32), (x+.70, -.11, -.04)],
            [(wall-1.02, .19, .72), (wall, .93, .79)],
        ])
        room.tiles.extend(room.tiles[18:36])
        # Off-centre L on the +X wall. Room samples face UV at 160 texels/m.
        room.tiles[1][21:72, 3:14] = (28, 42, 247)
        room.tiles[1][21:32, 14:48] = (239, 184, 18)
    room.boxes = np.asarray(boxes, dtype=float)
    return room


def _sample(layout, case, i):
    # Forward travel, signed yaw excursion and starting slide differ even when
    # layouts receive the same texture seed. Bend angles are radians per node.
    travel, turn, slide = {
        "practice": (.54, .71, -.094),
        "gallery": (.68, -.92, -.108),
        "alcove": (.61, .84, -.101),
    }[layout]
    t = i / (COUNTS[case] - 1)
    phase = 2 * np.pi * t
    wave = np.sin(phase)
    pulse = .5 * (1 - np.cos(phase))
    q = np.array([slide, .05*turn, -.006, .004])
    x = y = roll = pitch = yaw = 0.
    if case == "S02":
        q[1] += .26 * turn * pulse
    elif case == "S03":
        q += pulse * np.array([.09*travel, .08*turn, -.029, .018])
    elif case == "S04":
        x = travel * (.5 - .5*np.cos(np.pi*t))
    elif case == "S05":
        yaw = turn * t
        roll, pitch = .13*turn*pulse, -.10*travel*pulse
    elif case in ("S06", "S07", "S09"):
        # S09 preserves motion through every tick. The caller applies outages.
        if case == "S07":
            x, y = travel*pulse, .23*turn*wave
        elif case == "S06":
            x, y = travel*t, .14*turn*wave
        else:
            x, y = travel*t, .10*turn*np.sin(np.pi*t)
        yaw = .22 * turn * wave
        roll, pitch = .014*np.sin(3*phase), .009*np.sin(4*phase)
        q += np.array([.03*travel*wave, .13*turn*wave, -.021*pulse, .012*wave])
    elif case == "S08":
        # Opposite headings at exactly the same positions for (i, 64-i),
        # i=0..10. The 44 intervening turn intervals share one pivot.
        u = min(i, 64-i, 10) / 10
        x = .5 * travel * np.sin(.5*np.pi*u)
        yaw = np.sign(turn) * np.pi * np.clip((i-10) / 44, 0., 1.)
    elif case == "S10":
        x, yaw = .67*travel*t, .15*turn*wave
        q[2:] += [.018*wave, -.008*wave]
    return pose((x, y, 0.), (roll, pitch, yaw)), q


def fixture(layout: str, case: str, seed: int) -> tuple[Room, list[tuple[np.ndarray, np.ndarray]]]:
    """Return the scene and every tick, including ticks subject to later faults."""
    if case not in COUNTS:
        raise ValueError("unknown qualification case")
    if type(seed) is not int or seed < 0:
        raise ValueError("expected a non-negative integer texture seed")
    scene = _scene(layout, case, seed)
    samples = [_sample(layout, case, i) for i in range(COUNTS[case])]
    # A conservative one-metre empty radius around the arm base covers the
    # slide, links and optics in plan view, including the S08 in-place turn.
    anchors = np.stack([(body @ PLATE)[:2, 3] for body, _ in samples])
    low, high = scene.boxes[:, 0, :2], scene.boxes[:, 1, :2]
    closest = np.clip(anchors[:, None, :], low[1:], high[1:])
    if (np.any(anchors < low[0]+1.) or np.any(anchors > high[0]-1.)
            or np.any(np.linalg.norm(closest - anchors[:, None, :], axis=2) < 1.)):
        raise ValueError("qualification arm workspace intersects room geometry")
    return scene, samples
