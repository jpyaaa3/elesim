"""Visual-only OBJ of the original analytical duct for Genesis comparisons.

This is privileged fixture geometry. Never feed it to mapping, motion or
reconstruction. Its only transform is the same +0.32 m lift as the map export.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
import math
from pathlib import Path

import cv2
import numpy as np

from elesim_pilot.slam.texture import write_textured_obj

from .pipe import _duct


_TEXELS_PER_M = 160
_TILE = 512
_PAD = 16
_WORLD_Z = .32


_AMBER = (44, 177, 237)
_STEEL = (66, 59, 48)


def _finish(image, rng, *, roughness):
    """Low-frequency staining plus fine pores, shared across colour channels."""
    grain = rng.normal(0., 1., (_TILE, _TILE))
    for size, weight in ((12, .92), (64, .65), (168, .42)):
        grain += weight*cv2.resize(rng.normal(size=(size, size)), (_TILE, _TILE),
                                   interpolation=cv2.INTER_CUBIC)
    return np.clip(image + roughness*grain[..., None], 0, 255).astype(np.uint8)


def _concrete(rng):
    # Paint at 160 px/m with the robot at the centre of the working bay.
    y, x = np.indices((_TILE, _TILE))
    joint = np.minimum(abs((x+64) % 128-64), abs((y+64) % 128-64))
    stain = 32*np.exp(-abs(x-(256+.82*_TEXELS_PER_M))/13.)
    shade = np.where(joint == 0, -38., np.where(joint == 1, 13., 0.)) - stain
    slab = np.array([127., 122., 114.]) + shade[..., None]
    for _ in range(100):
        centre = tuple(rng.integers(0, _TILE, 2))
        cv2.ellipse(slab, centre, (int(rng.integers(3, 25)), 2), rng.uniform(-20., 20.),
                    30., 145., (108., 103., 97.), 1)
    paint = np.zeros_like(joint, np.uint8)
    cv2.rectangle(paint, (109, 164), (344, 348), 255, 6)
    for row in (179, 333):
        for column in (126, 144, 162, 284, 302, 320):
            arrow = np.array([[column, row-5], [column+5, row], [column, row+5]], np.int32)
            cv2.polylines(paint, [arrow], False, 255, 3)
    # Let the concrete and dark joints break through the worn paint.
    mask = (paint > 0) & (rng.random(paint.shape) > .065)
    slab[mask] = .84*np.array(_AMBER) + .16*slab[mask]
    return np.roll(_finish(slab, rng, roughness=7.), (-256, -256), axis=(0, 1))


def _panels(rng, *, vent=False, cabinet=False):
    # Upright artwork faces the observer on the -X side. Texture coordinates
    # on the vent wall are (Y,Z), so both artwork axes reverse on export.
    y, x = np.indices((_TILE, _TILE))
    wall = np.empty((_TILE, _TILE, 3), np.uint8)
    wall[:] = (113, 103, 89) if cabinet else (190, 191, 184)
    for u in range(0, _TILE, 128):
        wall[:, u:u+2] = _STEEL
        wall[:, u+2] = (218, 220, 215)
        for v in range(56, _TILE, 128):
            wall[v:v+2] = _STEEL
            wall[v+2] = (212, 215, 209)
            for du, dv in product((-6, 7), repeat=2):
                cv2.circle(wall, (u+du, v+dv), 1, _STEEL, -1)
    wall[435:452] = _STEEL
    wall[428:432] = (121, 110, 67)
    if cabinet:
        wall[362:369] = _AMBER
        for v in range(335, 355, 4):
            wall[v:v+2, 14:108] = _STEEL
    if vent:
        # The outside of the metal inlet is 42 by 32 cm at body z=.20.
        # The four surrounding wall plates share one uninterrupted graphic.
        cv2.rectangle(wall, (204, 326), (308, 410), _STEEL, -1)
        cv2.rectangle(wall, (207, 329), (305, 407), (146, 138, 123), 1)
        cv2.rectangle(wall, (215, 337), (297, 399), (34, 32, 26), -1)
        border = np.maximum(abs(x-256)-34, abs(y-368)-26)
        tape = (border >= 8) & (border <= 14)
        wall[tape] = (39, 36, 30)
        wall[tape & ((x-y) % 16 < 8)] = _AMBER
        for u, v in product((210, 302), (332, 404)):
            cv2.circle(wall, (u, v), 2, _STEEL, -1)
            cv2.circle(wall, (u, v), 1, (200, 198, 190), -1)
        cv2.rectangle(wall, (212, 296), (300, 319), _STEEL, -1)
        cv2.rectangle(wall, (214, 298), (251, 317), _AMBER, -1)
        cv2.putText(wall, "VENT", (216, 312), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, _STEEL, 1, cv2.LINE_AA)
        cv2.putText(wall, "V-017", (254, 312), cv2.FONT_HERSHEY_SIMPLEX,
                    .44, (232, 238, 241), 1, cv2.LINE_AA)
    dirt = (34.*np.exp(-abs(y-435)/8.) + 12.*np.exp(-np.minimum(x % 128, 128-x % 128)/5.))
    tile = _finish(wall-dirt[..., None], rng, roughness=4.)
    return tile[np.ix_((400-np.arange(_TILE)) % _TILE, (256-np.arange(_TILE)) % _TILE)]


def _industrial(room, seed):
    """Dress the exterior only, retaining all UVs and the five original metal plates."""
    rng = np.random.default_rng([seed, 0x56454E54])
    floor = _concrete(rng)
    wall, cabinet, vent = _panels(rng), _panels(rng, cabinet=True), _panels(rng, vent=True)
    # Mutate each existing slot in this private fixture to preserve sharing,
    # ordering, and even the exported OBJ bytes across the two treatments.
    for i, tile in enumerate(room.tiles):
        box, face = divmod(i, 6)
        if box == 0:
            tile[:] = floor if face == 4 else wall
        elif box in (1, 2, 3, 4, 5, 11):
            tile[:] = cabinet
        elif box >= 12:
            tile[:] = vent


def _spans(low, high):
    """Split a face at every periodic seam, including zero for negative XYZ."""
    period = _TILE / _TEXELS_PER_M
    start = math.floor(low/period)
    for i in range(start, math.ceil(high/period)):
        yield max(low, i*period), min(high, (i+1)*period)


class _Atlas:
    def __init__(self, tiles):
        # _duct shares the same ndarray across all six faces of each plate.
        slots = dict.fromkeys(map(id, tiles))
        columns = math.ceil(math.sqrt(len(slots)))
        pitch = _TILE + 2*_PAD
        self.origins = {key: np.array([i % columns, i // columns])*pitch + _PAD
                        for i, key in enumerate(slots)}
        self.image = np.zeros((math.ceil(len(slots)/columns)*pitch, columns*pitch, 3), np.uint8)

    def project(self, tile, xy):
        """Map unshifted face coordinates to one wrapped, padded atlas slot."""
        pixels = xy*_TEXELS_PER_M
        pixels -= np.floor(pixels.mean(axis=0)/_TILE)*_TILE
        ox, oy = self.origins[id(tile)]
        # Leave unused parts of large tiles blank. Wrap the bilinear and mip
        # filter margins from this tile, even where the face ends at a seam.
        x0, y0 = np.floor(pixels.min(axis=0)).astype(int) - _PAD
        x1, y1 = np.ceil(pixels.max(axis=0)).astype(int) + _PAD
        cols, rows = np.arange(x0, x1) % _TILE, np.arange(y0, y1) % _TILE
        self.image[oy+y0:oy+y1, ox+x0:ox+x1] = tile[np.ix_(rows, cols)]
        # OpenCV pixel centres are integers. OBJ UVs use the lower-left edge.
        uv = (pixels + [ox, oy] + .5) / self.image.shape[1::-1]
        uv[:, 1] = 1. - uv[:, 1]
        return uv


def _geometry(room):
    atlas = _Atlas(room.tiles)
    vertices, faces, uv = [], [], []
    for i, box in enumerate(room.boxes):
        for axis, side in product(range(3), range(2)):
            # Shell normals point inward. Furniture and duct normals point
            # outward. Room.rays indexes tiles by the *incoming ray* sign.
            sign = (2*side-1) * (-1 if i == 0 else 1)
            tile = room.tiles[6*i + 2*axis + (sign < 0)]
            u, v = np.delete(box, axis, axis=1).T
            for (a, b), (c, d) in product(_spans(*u), _spans(*v)):
                xy = np.array([[a, c], [b, c], [b, d], [a, d]])
                # Dropping Y reverses handedness in the XZ chart.
                if sign != (-1)**axis:
                    xy = xy[::-1]
                corners = np.insert(xy, axis, box[side, axis], axis=1)
                texture = atlas.project(tile, xy)
                for triangle in ([0, 1, 2], [0, 2, 3]):
                    faces.append([len(vertices)+j for j in triangle])
                    uv.append(texture[triangle])
                vertices.extend(corners)
    return np.asarray(vertices) + [0., 0., _WORLD_Z], np.asarray(faces), atlas.image, np.asarray(uv)


def build_reference(fixture: Path, output: Path, *, industrial: bool = False) -> Path:
    """Write a separate Genesis visual from a pipe fixture, returning its OBJ."""
    evaluation = fixture/"evaluation"
    parameters = json.loads((evaluation/"parameters.json").read_text())
    if parameters.get("case") != "pipe" or type(parameters.get("seed")) is not int:
        raise ValueError("expected a seeded pipe fixture")
    room = _duct(parameters["seed"])
    with np.load(evaluation/"truth.npz", allow_pickle=False) as truth:
        if not np.array_equal(truth["boxes"], room.boxes):
            raise ValueError("fixture geometry differs from the analytical pipe")
    if output.resolve().is_relative_to(fixture.resolve()):
        raise ValueError("keep visual output separate from the source fixture")
    if industrial:
        _industrial(room, parameters["seed"])
    return write_textured_obj(output, *_geometry(room)).resolve()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--industrial", action="store_true", help="dress the exterior of the duct")
    print(build_reference(**vars(parser.parse_args())))
