"""Target-first solver for a two-arc pocket with a terminal stick.

The target is a fixed-size uniform simple polygon.  A solution chooses the
common physical arc length and rigid pose; it never resizes the target.
Candidate grasps are constructed from target contact pairs instead of sampling
complete gripper poses.
"""

# ============================================================================
# REFERENCE / DESIGN SOURCE LINKS (hug; forked from grasp004)
# ----------------------------------------------------------------------------
# Local project lineage:
#   - newarc.py
#   - grasp001.py / ADD001.md
#   - grasp002.py / ADD002.md
#   - AGENTS.md
#   - Aug071413.md
#   - PLANS.md (PLANS(1).md in the source bundle)
#
# Continuum / contact-aware motion-planning references retained from the
# previous prototypes:
#   https://github.com/ContinuumRoboticsLab/OpenTDCRContactModel
#   https://arxiv.org/abs/2402.14175
#   https://arxiv.org/abs/1812.03615
#   https://pmc.ncbi.nlm.nih.gov/articles/PMC9752401/
#   https://github.com/ompl/ompl
#
# hug delta:
#   - inherits grasp003's fixed-heading rail planner and rectangular body
#   - uses canonical target pose (0,0,0) in the normal GUI/CLI path
#   - GUI saves only the visible preview canvas framebuffer as GIF/video
#   - headless CLI saves playback through the Matplotlib writer
#   - explicit static-solution selection before path generation and playback
#   - q=(rail slide, turn1, turn2), with fixed robot heading per plan
#   - user-configured initial turn1/turn2 good-start search
#   - rectangular robot body attached behind the arc base and collision-checked
# ============================================================================

from __future__ import annotations

import argparse
import bisect
import heapq
import itertools
from dataclasses import dataclass
from enum import Enum
from math import acos, atan2, cos, pi, sin, sqrt
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable, Iterable

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import brentq, minimize_scalar
from shapely import contains_xy
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiLineString,
    MultiPoint,
    Point,
    Polygon,
)
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, polygonize, substring, triangulate, unary_union
from shapely.validation import explain_validity

Array = np.ndarray
Progress = Callable[[dict], None]

ARC1_COLOR = (1.0, 0.50, 0.05)
ARC2_COLOR = (0.17, 0.63, 0.17)
STICK_COLOR = (0.66, 0.88, 0.60)
TARGET_COLOR = (0.58, 0.40, 0.74)
TEMPLATES = ("custom", "circle", "triangle", "square", "pentagon", "hexagon")
TEMPLATE_LABELS = ("Custom", "Circle", "Triangle", "Square", "Pentagon", "Hexagon")
DEFAULT_MOTION_MAX_TURN_RATE_DEG = 30.0
DEFAULT_MOTION_MAX_SLIDE_SPEED = 0.40


class DesignError(ValueError):
    pass


@dataclass(frozen=True)
class DistanceField:
    values: Array
    low: Array
    step: float

    def query(self, points: Array) -> Array:
        """Bilinearly interpolate signed distance; negative means inside."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        uv = (points - self.low) / self.step
        x, y = uv[:, 0], uv[:, 1]
        height, width = self.values.shape
        outside = (x < 0.0) | (x > width - 1) | (y < 0.0) | (y > height - 1)
        x = np.clip(x, 0.0, width - 1.000001)
        y = np.clip(y, 0.0, height - 1.000001)
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
        fx, fy = x - x0, y - y0
        values = (
            (1.0 - fx) * (1.0 - fy) * self.values[y0, x0]
            + fx * (1.0 - fy) * self.values[y0, x1]
            + (1.0 - fx) * fy * self.values[y1, x0]
            + fx * fy * self.values[y1, x1]
        )
        if np.any(outside):
            values[outside] = np.maximum(values[outside], self.step)
        return values


@dataclass(frozen=True)
class Target:
    vertices: Array
    polygon: Polygon
    centroid: Array
    area: float
    perimeter: float
    major_axis: float
    distance_field: DistanceField
    triangles: tuple[Array, ...]


@dataclass(frozen=True)
class ContactFeature:
    point: Array
    tangent: float
    normal: Array
    u: float
    vertex: bool


@dataclass(frozen=True)
class Gripper:
    turn1: float
    turn2: float
    n: float
    length: float
    arc1: Array
    arc2: Array
    stick: Array
    side2: Array
    e1: Array
    q: Array
    e2: Array
    tip: Array
    region: Polygon | None


@dataclass(frozen=True)
class Candidate:
    mode: str
    turn1: float
    turn2: float
    a: float
    second: float
    length: float
    rotation: float
    translation: Array
    local_p1: Array
    local_p2: Array
    tangent1: float
    tangent2: float
    u1: float
    u2: float
    winding: int
    coarse_penetration: float = 0.0
    coarse_capture_gap: float = 0.0


@dataclass(frozen=True)
class Solution:
    gripper: Gripper
    target: Polygon
    mode: str
    length: float
    rotation: float
    translation: Array
    p1: Array
    p2: Array
    a: float
    second: float
    u1: float
    u2: float
    capture: Polygon
    depth_score: float
    p1_score: float
    score: float
    feasible: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class Settings:
    n: float = 0.155
    solution_count: int = 5
    time_limit: float = 10.0
    wait_for_first: bool = False
    boundary_levels: tuple[int, ...] = (32, 64, 128)
    sdf_resolution: int = 256
    contact_guard: float = 0.03
    contact_separation: float = 0.02
    pair_limits: tuple[int, ...] = (128, 512, 2048)
    contact_grid: int = 5
    turn_samples: int = 33
    refinement_levels: int = 3
    exact_tolerance: float = 1.0e-5
    min_contact_separation_relative: float = 1.0e-4
    min_capture_area_relative: float = 1.0e-6
    centroid_margin_relative: float = 1.0e-4

    def checked(self) -> "Settings":
        if not 0.0 <= self.n <= 1.0:
            raise DesignError("gripper ratio must be between 0 and 1")
        if self.solution_count < 1:
            raise DesignError("solution count must be at least 1")
        if self.time_limit <= 0.0:
            raise DesignError("time limit must be positive")
        if self.sdf_resolution < 32:
            raise DesignError("SDF resolution must be at least 32")
        if self.contact_grid < 3 or self.turn_samples < 9:
            raise DesignError("search grids are too small")
        if self.exact_tolerance <= 0.0:
            raise DesignError("exact tolerance must be positive")
        for name in (
            "min_contact_separation_relative",
            "min_capture_area_relative",
            "centroid_margin_relative",
        ):
            if getattr(self, name) < 0.0:
                raise DesignError(f"{name} must be non-negative")
        return self


def rot90(v: Array) -> Array:
    return np.array([-v[1], v[0]], dtype=float)


def rotate(v: Array, angle: float) -> Array:
    values = np.asarray(v, dtype=float)
    c, s = cos(angle), sin(angle)
    matrix = np.array([[c, -s], [s, c]])
    return values @ matrix.T


def cross2(a: Array, b: Array) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def wrap_pi(angle: float) -> float:
    return float((angle + pi) % (2.0 * pi) - pi)


def wrap_line(angle: float) -> float:
    """Wrap an unoriented line angle to [-pi/2, pi/2)."""
    return float((angle + pi / 2.0) % pi - pi / 2.0)


def arc_point(start: Array, tangent: Array, curvature: float, s) -> Array:
    values = np.atleast_1d(np.asarray(s, dtype=float))
    if abs(curvature) < 1.0e-12:
        points = start + values[:, None] * tangent
    else:
        z = curvature * values
        points = start + (
            np.sin(z)[:, None] * tangent
            + (1.0 - np.cos(z))[:, None] * rot90(tangent)
        ) / curvature
    return points[0] if np.asarray(s).ndim == 0 else points


def _clean_vertices(vertices: Iterable[Iterable[float]]) -> Array:
    points = np.asarray(tuple(vertices), dtype=float)
    if points.ndim != 2 or points.shape[1:] != (2,):
        raise DesignError("vertices must be an N by 2 coordinate array")
    if len(points) > 1 and np.linalg.norm(points[0] - points[-1]) <= 1.0e-12:
        points = points[:-1]
    if len(points) < 3 or not np.isfinite(points).all():
        raise DesignError("a finite polygon needs at least three vertices")

    span = max(float(np.ptp(points[:, 0])), float(np.ptp(points[:, 1])), 1.0)
    tolerance = 1.0e-9 * span
    kept = [points[0]]
    for point in points[1:]:
        if np.linalg.norm(point - kept[-1]) > tolerance:
            kept.append(point)
    points = np.asarray(kept)
    if len(points) > 2 and np.linalg.norm(points[0] - points[-1]) <= tolerance:
        points = points[:-1]

    changed = True
    while changed and len(points) > 3:
        changed = False
        keep = np.ones(len(points), dtype=bool)
        for i in range(len(points)):
            before, here, after = points[i - 1], points[i], points[(i + 1) % len(points)]
            left, right = here - before, after - here
            scale = max(np.linalg.norm(left) * np.linalg.norm(right), tolerance)
            if abs(cross2(left, right)) <= tolerance * scale and float(left @ right) >= 0.0:
                keep[i] = False
                changed = True
        if int(np.sum(keep)) < 3:
            break
        points = points[keep]
    if len(points) < 3:
        raise DesignError("the polygon collapses after duplicate points are removed")
    return points


def major_axis_length(vertices: Iterable[Iterable[float]]) -> float:
    """Return the longest vertex-to-vertex distance of a polygon."""
    points = _clean_vertices(vertices)
    differences = points[:, None, :] - points[None, :, :]
    return float(np.sqrt(np.max(np.sum(differences * differences, axis=2))))


def resize_major_axis(vertices: Iterable[Iterable[float]], length: float) -> Array:
    """Center a polygon at its uniform centroid and set its longest diagonal."""
    if not np.isfinite(length) or length <= 0.0:
        raise DesignError("major axis must be positive")
    points = _clean_vertices(vertices)
    polygon = Polygon(points)
    if not polygon.is_valid or polygon.area <= 1.0e-12:
        reason = explain_validity(polygon) if not polygon.is_valid else "zero area"
        raise DesignError(f"invalid polygon: {reason}")
    center = np.asarray(polygon.centroid.coords[0], dtype=float)
    diameter = major_axis_length(points)
    if diameter <= 1.0e-12:
        raise DesignError("major axis must be positive")
    return (points - center) * (float(length) / diameter)


def template_vertices(kind: str, size: float, *, circle_vertices: int = 64) -> Array:
    """Create a centered circle or regular polygon with the requested size.

    ``size`` is the radius for a circle and the side length for regular
    polygons.
    """
    name = str(kind).strip().lower()
    if name not in TEMPLATES[1:]:
        raise DesignError(f"unknown target template: {kind}")
    if not np.isfinite(size) or size <= 0.0:
        raise DesignError("template size must be positive")
    if name == "circle":
        sides = max(int(circle_vertices), 16)
        radius = float(size)
    else:
        sides = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[name]
        radius = float(size) / (2.0 * sin(pi / sides))
    phase = pi / 2.0 if sides % 2 else pi / 2.0 - pi / sides
    angles = phase + np.arange(sides) * 2.0 * pi / sides
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def _distance_field(poly: Polygon, resolution: int) -> DistanceField:
    min_x, min_y, max_x, max_y = poly.bounds
    width, height = max_x - min_x, max_y - min_y
    side = max(width, height, 1.0e-9)
    center = np.array([(min_x + max_x) / 2.0, (min_y + max_y) / 2.0])
    half = 0.75 * side
    low = center - half
    high = center + half
    coordinates = np.linspace(low[0], high[0], resolution)
    vertical = np.linspace(low[1], high[1], resolution)
    x, y = np.meshgrid(coordinates, vertical)
    inside = np.asarray(contains_xy(poly, x, y), dtype=bool)
    step = float((high[0] - low[0]) / (resolution - 1))
    inside_distance = distance_transform_edt(inside) * step
    outside_distance = distance_transform_edt(~inside) * step
    signed = np.where(inside, -inside_distance, outside_distance)
    return DistanceField(signed, low, step)


def _mesh(poly: Polygon) -> tuple[Array, ...]:
    result = []
    for triangle in triangulate(poly):
        if poly.buffer(1.0e-12).covers(triangle):
            result.append(np.asarray(triangle.exterior.coords[:3], dtype=float))
    return tuple(result)


def make_target(vertices: Iterable[Iterable[float]], *, sdf_resolution: int = 256) -> Target:
    """Validate and center a fixed-size uniform simple polygon."""
    points = _clean_vertices(vertices)
    raw = Polygon(points)
    if not raw.is_valid:
        raise DesignError(f"invalid polygon: {explain_validity(raw)}")
    if raw.area <= 1.0e-12:
        raise DesignError("the polygon area must be positive")
    raw = orient(raw, 1.0)
    center = np.asarray(raw.centroid.coords[0], dtype=float)
    centered = np.asarray(raw.exterior.coords[:-1]) - center
    poly = orient(Polygon(centered), 1.0)
    centered = np.asarray(poly.exterior.coords[:-1], dtype=float)
    major_axis = major_axis_length(centered)
    return Target(
        centered,
        poly,
        np.asarray(poly.centroid.coords[0], dtype=float),
        float(poly.area),
        float(poly.length),
        major_axis,
        _distance_field(poly, sdf_resolution),
        _mesh(poly),
    )


def make_custom_target(
    vertices: Iterable[Iterable[float]], major_axis: float, *, sdf_resolution: int = 256
) -> Target:
    return make_target(
        resize_major_axis(vertices, major_axis), sdf_resolution=sdf_resolution
    )


def make_template_target(
    kind: str, size: float, *, sdf_resolution: int = 256, circle_vertices: int = 64
) -> Target:
    return make_target(
        template_vertices(kind, size, circle_vertices=circle_vertices),
        sdf_resolution=sdf_resolution,
    )


def boundary_features(target: Target, count: int, *, cone_step=5.0) -> tuple[ContactFeature, ...]:
    """Sample edges and polygon vertex tangent cones in normalized arclength."""
    vertices = target.vertices
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    perimeter = float(cumulative[-1])
    result: list[ContactFeature] = []

    def add(point, angle, u, vertex):
        tangent = np.array([cos(angle), sin(angle)])
        normal = np.array([tangent[1], -tangent[0]])
        probe_size = max(1.0e-10, 1.0e-5 * target.major_axis)
        probe = np.asarray(point, dtype=float) + probe_size * normal
        if target.polygon.covers(Point(*probe)):
            angle += pi
            tangent = -tangent
            normal = -normal
        result.append(
            ContactFeature(np.asarray(point, dtype=float), float(angle), normal, float(u % 1.0), vertex)
        )

    for distance in np.linspace(0.0, perimeter, count, endpoint=False):
        index = min(int(np.searchsorted(cumulative, distance, side="right") - 1), len(edges) - 1)
        fraction = (distance - cumulative[index]) / lengths[index]
        point = vertices[index] + fraction * edges[index]
        add(point, atan2(edges[index, 1], edges[index, 0]), distance / perimeter, False)

    max_step = np.radians(max(float(cone_step), 0.5))
    for i, point in enumerate(vertices):
        before = edges[i - 1]
        after = edges[i]
        first = atan2(before[1], before[0])
        second = atan2(after[1], after[0])
        # For a CCW polygon, the directed incoming-to-outgoing turn traces the
        # outward normal cone.  Using the shorter unoriented line interval
        # would choose the wrong side at convex corners such as a triangle.
        delta = wrap_pi(second - first)
        steps = max(1, int(np.ceil(abs(delta) / max_step)))
        angles = [first + delta * j / steps for j in range(steps + 1)]
        angles.append(first + delta / 2.0)
        u = cumulative[i] / perimeter
        for angle in angles:
            add(point, angle, u, True)

    unique: dict[tuple[float, float, float], ContactFeature] = {}
    for item in result:
        key = (round(item.point[0], 8), round(item.point[1], 8), round(wrap_pi(item.tangent), 6))
        unique[key] = item
    return tuple(unique.values())


def _finite_region(chain: Array) -> Polygon | None:
    if len(chain) < 3:
        return None
    direct = Polygon(chain)
    boundary = LineString(np.vstack([chain, chain[0]]))
    if boundary.is_simple and direct.is_valid and direct.area > 1.0e-9:
        return orient(direct, 1.0)
    regions = [item for item in polygonize(unary_union(boundary)) if item.area > 1.0e-9]
    return orient(max(regions, key=lambda item: item.area), 1.0) if regions else None


def _adaptive_samples(turn: float, tolerance: float, length: float = 1.0) -> int:
    if abs(turn) <= 1.0e-12:
        return 2
    radius = length / abs(turn)
    ratio = min(max(tolerance / radius, 1.0e-12), 1.999999)
    step = 2.0 * acos(1.0 - ratio)
    return max(9, min(721, int(np.ceil(abs(turn) / step)) + 1))


def build_gripper(
    turn1: float,
    turn2: float,
    n: float = 0.155,
    *,
    length: float = 1.0,
    samples: int | tuple[int, int] = 81,
    with_region: bool = True,
    extra1: Iterable[float] = (),
    extra2: Iterable[float] = (),
    extra_stick: Iterable[float] = (),
) -> Gripper:
    if not np.isfinite([turn1, turn2, n, length]).all():
        raise DesignError("gripper parameters must be finite")
    if abs(turn1) > pi + 1.0e-10 or abs(turn2) > pi + 1.0e-10:
        raise DesignError("arc turns must be between -180 and 180 degrees")
    if not 0.0 <= n <= 1.0:
        raise DesignError("gripper ratio must be between 0 and 1")
    if length <= 0.0:
        raise DesignError("arc length must be positive")
    sample1, sample2 = (samples, samples) if isinstance(samples, int) else samples
    values1 = np.unique(np.clip(np.r_[np.linspace(0.0, 1.0, sample1), tuple(extra1)], 0.0, 1.0))
    values2 = np.unique(np.clip(np.r_[np.linspace(0.0, 1.0, sample2), tuple(extra2)], 0.0, 1.0))
    e1 = np.zeros(2)
    tangent = np.array([0.0, 1.0])
    arc1 = arc_point(e1, tangent, turn1, values1)
    q = arc_point(e1, tangent, turn1, 1.0)
    tangent2 = rotate(tangent, turn1)
    arc2 = arc_point(q, tangent2, turn2, values2)
    e2 = arc_point(q, tangent2, turn2, 1.0)
    terminal = rotate(tangent, turn1 + turn2)
    tip = e2 + n * terminal
    if n > 1.0e-12:
        stick_count = max(2, int(np.ceil(max(sample1, sample2) * n)) + 1)
        stick_values = np.unique(np.clip(np.r_[np.linspace(0.0, n, stick_count), tuple(extra_stick)], 0.0, n))
        stick = e2 + stick_values[:, None] * terminal
    else:
        stick = e2[None, :]
    arc1[0], arc1[-1], arc2[0], arc2[-1] = e1, q, q, e2
    if len(stick):
        stick[0], stick[-1] = e2, tip
    side2 = np.vstack([arc2, stick[1:]])
    chain = np.vstack([arc1, side2[1:]])
    length = float(length)
    arc1 *= length
    arc2 *= length
    stick *= length
    side2 *= length
    e1 *= length
    q *= length
    e2 *= length
    tip *= length
    chain *= length
    return Gripper(
        float(turn1),
        float(turn2),
        float(n),
        length,
        arc1,
        arc2,
        stick,
        side2,
        e1,
        q,
        e2,
        tip,
        _finite_region(chain) if with_region else None,
    )


@dataclass(frozen=True)
class _Pair:
    first: ContactFeature
    second: ContactFeature
    priority: float


def _point_segment_distance(point: Array, start: Array, end: Array) -> float:
    edge = end - start
    squared = float(edge @ edge)
    if squared <= 1.0e-20:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip((point - start) @ edge / squared, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * edge)))


def _cyclic_distance(left: float, right: float) -> float:
    difference = abs(left - right) % 1.0
    return min(difference, 1.0 - difference)


def _contact_pairs(
    features: tuple[ContactFeature, ...],
    settings: Settings,
    target: Target,
    should_stop: Callable[[], bool] | None = None,
) -> list[_Pair]:
    """Build ordered contact pairs without an O(N²) Python loop.

    The old implementation evaluated every pair through Python helpers.  For
    the default circle that meant 35,136 Python iterations before the first
    candidate could even be tested, which made a one-second solver budget
    expire during preprocessing.  All pair scores are independent, so do the
    numerical part in NumPy and only materialize the retained pairs.

    The row-major mask order and stable sort intentionally match the old
    nested-loop order for equal priorities.
    """
    if should_stop is not None and should_stop():
        return []
    if not features:
        return []
    points = np.asarray([item.point for item in features], dtype=float)
    normals = np.asarray([item.normal for item in features], dtype=float)
    positions = np.asarray([item.u for item in features], dtype=float)
    size = max(target.major_axis, 1.0e-12)
    start = points[:, None, :]
    chord = points[None, :, :] - start
    length_sq = np.einsum("ijk,ijk->ij", chord, chord)
    length = np.sqrt(length_sq)

    separation = np.abs(positions[:, None] - positions[None, :])
    separation = np.minimum(separation, 1.0 - separation)
    valid = (separation >= settings.contact_separation) & (length >= 1.0e-3 * size)

    safe_length_sq = np.maximum(length_sq, 1.0e-20)
    fraction = -np.einsum("ijk,ijk->ij", start, chord) / safe_length_sq
    fraction = np.clip(fraction, 0.0, 1.0)
    closest = start + fraction[..., None] * chord
    depth = np.linalg.norm(closest, axis=2)

    normal_dot = normals @ normals.T
    opposition = np.clip((1.0 - normal_dot) / 2.0, 0.0, 1.0)
    priority = (
        0.20 * depth / (depth + size)
        + 0.65 * opposition
        + 0.15 * np.minimum(length / size, 1.0)
    )

    first_indices, second_indices = np.nonzero(valid)
    if should_stop is not None and should_stop():
        return []
    if len(first_indices) == 0:
        return []
    priorities = priority[first_indices, second_indices]
    order = np.argsort(-priorities, kind="stable")
    return [
        _Pair(
            features[int(first_indices[index])],
            features[int(second_indices[index])],
            float(priorities[index]),
        )
        for index in order
    ]


def _select_pairs(
    pairs: list[_Pair],
    limit: int,
    bins=16,
    should_stop: Callable[[], bool] | None = None,
) -> list[_Pair]:
    """Keep high-priority pairs without starving any boundary-to-boundary region."""
    if should_stop is not None and should_stop():
        return []
    if len(pairs) <= limit:
        return pairs
    selected: list[_Pair] = []
    used: set[int] = set()

    # Preserve tangent-cone variants together.  Keeping only the best tangent
    # for each spatial pair can discard the one line that avoids penetration.
    spatial: dict[tuple[float, float], list[_Pair]] = {}
    for pair in pairs:
        spatial.setdefault((round(pair.first.u, 6), round(pair.second.u, 6)), []).append(pair)
    groups = sorted(
        spatial.values(),
        key=lambda group: (
            min(float(item.first.normal @ item.second.normal) for item in group),
            -float(np.linalg.norm(group[0].second.point - group[0].first.point)),
            abs(_cyclic_distance(group[0].first.u, group[0].second.u) - 0.5),
            -max(item.priority for item in group),
        ),
    )
    reserve = max(1, limit // 2)
    for group in groups:
        if should_stop is not None and should_stop():
            return []
        variants = sorted(
            group,
            key=lambda item: (float(item.first.normal @ item.second.normal), -item.priority),
        )
        for pair in variants[:12]:
            if len(selected) >= reserve:
                break
            selected.append(pair)
            used.add(id(pair))
        if len(selected) >= reserve:
            break

    buckets: dict[tuple[int, int], _Pair] = {}
    for pair in pairs:
        key = (
            min(int(pair.first.u * bins), bins - 1),
            min(int(pair.second.u * bins), bins - 1),
        )
        buckets.setdefault(key, pair)
    diverse = sorted(buckets.values(), key=lambda item: item.priority, reverse=True)
    room = max(0, 3 * limit // 4 - len(selected))
    if len(diverse) > room and room:
        stride = len(diverse) / room
        diverse = [diverse[min(int(index * stride), len(diverse) - 1)] for index in range(room)]
    for pair in diverse:
        if should_stop is not None and should_stop():
            return []
        if len(selected) >= 3 * limit // 4:
            break
        if id(pair) not in used:
            selected.append(pair)
            used.add(id(pair))
    for pair in pairs:
        if should_stop is not None and should_stop():
            return []
        if len(selected) >= limit:
            break
        if id(pair) not in used:
            selected.append(pair)
            used.add(id(pair))
    return selected


def _contact_geometry(
    turn1: float,
    turn2: float,
    a: float,
    second: float,
    mode: str,
    length: float = 1.0,
) -> tuple[Array, Array, float, float]:
    tangent0 = np.array([0.0, 1.0])
    e1 = np.zeros(2)
    p1 = arc_point(e1, tangent0, turn1, a)
    tangent1 = pi / 2.0 + a * turn1
    q = arc_point(e1, tangent0, turn1, 1.0)
    tangent_q = rotate(tangent0, turn1)
    if mode == "arc2":
        p2 = arc_point(q, tangent_q, turn2, second)
        tangent2 = pi / 2.0 + turn1 + second * turn2
    elif mode == "stick":
        e2 = arc_point(q, tangent_q, turn2, 1.0)
        terminal = rotate(tangent0, turn1 + turn2)
        p2 = e2 + second * terminal
        tangent2 = pi / 2.0 + turn1 + turn2
    else:
        raise DesignError(f"unknown contact mode: {mode}")
    return length * p1, length * p2, tangent1, tangent2


def _canonical_arc_xy(turn: float, distance: float) -> tuple[float, float]:
    """Arc displacement for a +y initial tangent without allocating arrays."""
    if abs(turn) < 1.0e-12:
        return 0.0, float(distance)
    angle = turn * distance
    return -(1.0 - cos(angle)) / turn, sin(angle) / turn


def _contact_geometry_xy(
    turn1: float, turn2: float, a: float, second: float, mode: str
) -> tuple[float, float, float, float, float]:
    p1x, p1y = _canonical_arc_xy(turn1, a)
    qx, qy = _canonical_arc_xy(turn1, 1.0)
    local_x, local_y = _canonical_arc_xy(turn2, second if mode == "arc2" else 1.0)
    c1, s1 = cos(turn1), sin(turn1)
    p2x = qx + c1 * local_x - s1 * local_y
    p2y = qy + s1 * local_x + c1 * local_y
    if mode == "stick":
        p2x -= second * sin(turn1 + turn2)
        p2y += second * cos(turn1 + turn2)
    return p1x, p1y, p2x, p2y, pi / 2.0 + a * turn1


def _turn2(
    delta: float, winding: int, turn1: float, a: float, second: float, mode: str
) -> float | None:
    target = delta + winding * pi
    if mode == "arc2":
        if second <= 1.0e-12:
            return None
        value = (target - (1.0 - a) * turn1) / second
    else:
        value = target - (1.0 - a) * turn1
    return float(value) if abs(value) <= pi + 1.0e-10 else None


def _construct_candidate(
    pair: _Pair,
    mode: str,
    a: float,
    second: float,
    turn1: float,
    winding: int,
) -> Candidate | None:
    delta = wrap_line(pair.second.tangent - pair.first.tangent)
    turn2 = _turn2(delta, winding, turn1, a, second, mode)
    if turn2 is None:
        return None
    g1, g2, tangent1, tangent2 = _contact_geometry(turn1, turn2, a, second, mode)
    local_chord = pair.second.point - pair.first.point
    rotation = tangent1 - pair.first.tangent
    transformed_chord = rotate(local_chord, rotation)
    denominator = float(transformed_chord @ transformed_chord)
    gripper_chord = g2 - g1
    if denominator <= 1.0e-14 or np.linalg.norm(gripper_chord) <= 1.0e-9:
        return None
    inverse_length = float(gripper_chord @ transformed_chord / denominator)
    if inverse_length < 0.0:
        rotation += pi
        transformed_chord = -transformed_chord
        inverse_length = -inverse_length
    if not np.isfinite(inverse_length) or inverse_length <= 1.0e-12:
        return None
    residual = abs(cross2(gripper_chord, transformed_chord))
    residual /= max(np.linalg.norm(gripper_chord) * np.linalg.norm(transformed_chord), 1.0e-14)
    if residual > 2.0e-6:
        return None
    length = 1.0 / inverse_length
    if not np.isfinite(length) or length <= 1.0e-12:
        return None
    translation = length * g1 - rotate(pair.first.point, rotation)
    return Candidate(
        mode,
        float(turn1),
        float(turn2),
        float(a),
        float(second),
        length,
        float(wrap_pi(rotation)),
        translation,
        pair.first.point,
        pair.second.point,
        pair.first.tangent,
        pair.second.tangent,
        pair.first.u,
        pair.second.u,
        winding,
    )


def _root_candidates(
    pair: _Pair,
    mode: str,
    a: float,
    second: float,
    settings: Settings,
    *,
    winding_values=range(-2, 3),
    turn_range=(-pi, pi),
) -> tuple[Candidate, ...]:
    delta = wrap_line(pair.second.tangent - pair.first.tangent)
    local_chord = pair.second.point - pair.first.point
    local_angle = atan2(local_chord[1], local_chord[0])

    def residual(turn1: float, winding: int) -> float:
        turn2 = _turn2(delta, winding, turn1, a, second, mode)
        if turn2 is None:
            return np.nan
        x1, y1, x2, y2, tangent1 = _contact_geometry_xy(
            turn1, turn2, a, second, mode
        )
        dx, dy = x2 - x1, y2 - y1
        length = sqrt(dx * dx + dy * dy)
        if length <= 1.0e-12:
            return np.nan
        chord_angle = local_angle + tangent1 - pair.first.tangent
        return (dx * sin(chord_angle) - dy * cos(chord_angle)) / length

    roots: list[tuple[float, int]] = []
    low, high = turn_range
    scan = np.linspace(max(-pi, low), min(pi, high), settings.turn_samples)
    for winding in winding_values:
        values = np.asarray([residual(float(value), winding) for value in scan])
        for i, value in enumerate(values):
            if np.isfinite(value) and abs(value) <= 1.0e-7:
                roots.append((float(scan[i]), int(winding)))
            if i == 0 or not np.isfinite(values[i - 1]) or not np.isfinite(value):
                continue
            if values[i - 1] * value < 0.0:
                try:
                    root = brentq(
                        lambda angle: residual(float(angle), winding),
                        float(scan[i - 1]),
                        float(scan[i]),
                        xtol=1.0e-10,
                        rtol=1.0e-10,
                    )
                    roots.append((float(root), int(winding)))
                except (ValueError, RuntimeError):
                    pass
        for i in range(1, len(scan) - 1):
            if not np.isfinite(values[i - 1 : i + 2]).all():
                continue
            if abs(values[i]) > 1.0e-3 or abs(values[i]) > min(abs(values[i - 1]), abs(values[i + 1])):
                continue
            solved = minimize_scalar(
                lambda angle: abs(residual(float(angle), winding)),
                bounds=(float(scan[i - 1]), float(scan[i + 1])),
                method="bounded",
                options={"xatol": 1.0e-9},
            )
            if solved.success and solved.fun <= 2.0e-6:
                roots.append((float(solved.x), int(winding)))

    candidates = []
    seen = set()
    for root, winding in roots:
        key = (round(root, 7), winding)
        if key in seen:
            continue
        seen.add(key)
        candidate = _construct_candidate(pair, mode, a, second, root, winding)
        if candidate is not None:
            candidates.append(candidate)
    return tuple(candidates)


def _transform(points: Array, candidate: Candidate) -> Array:
    return candidate.translation + rotate(points, candidate.rotation)


def _inverse_transform(points: Array, candidate: Candidate) -> Array:
    return rotate(np.asarray(points) - candidate.translation, -candidate.rotation)


def _capture_for_candidate(candidate: Candidate, samples=41) -> Polygon | None:
    tangent = np.array([0.0, 1.0])
    first_values = np.linspace(candidate.a, 1.0, samples)
    first = arc_point(np.zeros(2), tangent, candidate.turn1, first_values)
    q = first[-1]
    tangent2 = rotate(tangent, candidate.turn1)
    if candidate.mode == "arc2":
        count = max(3, int(np.ceil(samples * candidate.second)))
        second_values = np.linspace(0.0, candidate.second, count)
        second = arc_point(q, tangent2, candidate.turn2, second_values)
        points = np.vstack([first, second[1:]])
    else:
        arc2 = arc_point(q, tangent2, candidate.turn2, np.linspace(0.0, 1.0, samples))
        e2 = arc2[-1]
        terminal = rotate(tangent, candidate.turn1 + candidate.turn2)
        stick = np.linspace(e2, e2 + candidate.second * terminal, max(2, int(samples / 4)))
        points = np.vstack([first, arc2[1:], stick[1:]])
    if len(points) < 3:
        return None
    result = Polygon(candidate.length * points)
    return result if result.is_valid and result.area > 1.0e-9 else None


def _coarse_check(target: Target, candidate: Candidate, settings: Settings):
    extra1 = (candidate.a,)
    extra2 = (candidate.second,) if candidate.mode == "arc2" else ()
    extra_stick = (candidate.second,) if candidate.mode == "stick" else ()
    gripper = build_gripper(
        candidate.turn1,
        candidate.turn2,
        settings.n,
        length=candidate.length,
        samples=41,
        with_region=False,
        extra1=extra1,
        extra2=extra2,
        extra_stick=extra_stick,
    )
    samples = np.vstack([gripper.arc1, gripper.side2])
    local = _inverse_transform(samples, candidate)
    distances = target.distance_field.query(local)
    allowance = max(2.5 * target.distance_field.step, 2.0e-3 * target.major_axis)
    penetration = max(0.0, -float(np.min(distances)) - allowance)

    p1, p2, tangent1, _ = _contact_geometry(
        candidate.turn1,
        candidate.turn2,
        candidate.a,
        candidate.second,
        candidate.mode,
        candidate.length,
    )
    forward = float((p2 - p1) @ np.array([cos(tangent1), sin(tangent1)]))
    capture = _capture_for_candidate(candidate)
    center = Point(*candidate.translation)
    if capture is None:
        capture_gap = 1.0
    elif capture.covers(center):
        capture_gap = 0.0
    else:
        capture_gap = float(capture.distance(center))
    penalty = penetration + capture_gap + max(0.0, -forward)
    passed = penetration <= 0.0 and capture_gap <= 1.0e-9 and forward >= -1.0e-8
    return passed, penalty


def _geometry_coordinates(geometry) -> list[Array]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, Point):
        return [np.asarray(geometry.coords[0], dtype=float)]
    if isinstance(geometry, (LineString,)):
        coordinates = np.asarray(geometry.coords, dtype=float)
        return [coordinates[0], coordinates[-1]]
    if isinstance(geometry, (MultiPoint, MultiLineString, GeometryCollection)):
        return [point for item in geometry.geoms for point in _geometry_coordinates(item)]
    return []


def _contact_position(
    line: LineString,
    boundary,
    *,
    farthest: str,
    low: float,
    high: float,
    tolerance: float,
) -> tuple[float, Array] | None:
    tube = boundary.buffer(tolerance, cap_style=2, join_style=2)
    coordinates = _geometry_coordinates(line.intersection(tube))
    positions = []
    for coordinate in coordinates:
        position = float(line.project(Point(*coordinate)))
        if low - tolerance <= position <= high + tolerance:
            positions.append(float(np.clip(position, low, high)))
    if not positions:
        return None
    position = min(positions) if farthest == "left" else max(positions)
    point = np.asarray(line.interpolate(position).coords[0], dtype=float)
    return position, point


def _target_polygon(target: Target, candidate: Candidate) -> Polygon:
    return orient(Polygon(_transform(target.vertices, candidate)), 1.0)


def evaluate_exact(target: Target, candidate: Candidate, settings: Settings) -> Solution:
    """Apply exact contact, non-penetration, finite-pocket and capture checks."""
    characteristic = max(target.major_axis, 1.0e-9)
    tolerance = settings.exact_tolerance * characteristic
    min_contact_separation = settings.min_contact_separation_relative * characteristic
    min_capture_area = settings.min_capture_area_relative * characteristic**2
    min_centroid_margin = settings.centroid_margin_relative * characteristic
    sample1 = _adaptive_samples(candidate.turn1, tolerance, candidate.length)
    sample2 = _adaptive_samples(candidate.turn2, tolerance, candidate.length)
    gripper = build_gripper(
        candidate.turn1,
        candidate.turn2,
        settings.n,
        length=candidate.length,
        samples=(sample1, sample2),
        with_region=True,
        extra1=(candidate.a,),
        extra2=(candidate.second,) if candidate.mode == "arc2" else (),
        extra_stick=(candidate.second,) if candidate.mode == "stick" else (),
    )
    transformed = _target_polygon(target, candidate)
    violations = []
    if gripper.region is None:
        violations.append("no finite pocket")

    line1, line2 = LineString(gripper.arc1), LineString(gripper.side2)
    inner = transformed.buffer(-tolerance)
    if line1.crosses(transformed) or line2.crosses(transformed):
        violations.append("finger crosses target")
    elif not inner.is_empty and (line1.intersects(inner) or line2.intersects(inner)):
        violations.append("finger enters target interior")

    guard1 = settings.contact_guard * line1.length
    guard2 = settings.contact_guard * LineString(gripper.arc2).length
    first = _contact_position(
        line1,
        transformed.boundary,
        farthest="left",
        low=0.0,
        high=max(0.0, line1.length - guard1),
        tolerance=2.0 * tolerance,
    )
    second = _contact_position(
        line2,
        transformed.boundary,
        farthest="right",
        low=min(line2.length, guard2),
        high=line2.length,
        tolerance=2.0 * tolerance,
    )
    if first is None:
        violations.append("missing P1 contact")
    if second is None:
        violations.append("missing P2 contact")

    p1 = np.full(2, np.nan)
    p2 = np.full(2, np.nan)
    capture = Polygon()
    a_actual = candidate.a
    actual_mode = candidate.mode
    u1, u2 = candidate.u1, candidate.u2
    if first is not None and second is not None:
        distance1, p1 = first
        distance2, p2 = second
        a_actual = float(np.clip(distance1 / line1.length, 0.0, 1.0))
        arc2_length = LineString(gripper.arc2).length
        actual_mode = "arc2" if distance2 <= arc2_length + 2.0 * tolerance else "stick"
        part1 = substring(line1, distance1, line1.length)
        part2 = substring(line2, 0.0, distance2)
        points1 = np.asarray(part1.coords, dtype=float)
        points2 = np.asarray(part2.coords, dtype=float)
        points = np.vstack([points1, points2[1:]])
        capture = Polygon(points)
        if np.linalg.norm(p2 - p1) < min_contact_separation:
            violations.append("contact points too close")
        if not capture.is_valid or capture.area <= min_capture_area:
            violations.append("invalid capture region")
        else:
            centroid = transformed.centroid
            if not capture.contains(centroid):
                violations.append("centroid is outside capture region")
            elif capture.boundary.distance(centroid) < min_centroid_margin:
                violations.append("centroid margin too small")

        tangent_angle = pi / 2.0 + a_actual * candidate.turn1
        tangent = np.array([cos(tangent_angle), sin(tangent_angle)])
        if float((p2 - p1) @ tangent) < -tolerance:
            violations.append("P2 is behind P1")

        target_boundary = transformed.boundary
        u1 = float(target_boundary.project(Point(*p1)) / target_boundary.length)
        u2 = float(target_boundary.project(Point(*p2)) / target_boundary.length)

    feasible = not violations
    if feasible:
        center = np.asarray(transformed.centroid.coords[0], dtype=float)
        # Rank valid grasps by the actual centroid margin of the finite
        # capture region, rather than by a user-tunable proxy cost.
        depth = float(capture.boundary.distance(Point(*center)))
        depth_score = depth / (depth + characteristic)
        p1_score = a_actual
        score = depth_score
    else:
        depth_score = p1_score = score = 0.0
    return Solution(
        gripper,
        transformed,
        actual_mode,
        candidate.length,
        candidate.rotation,
        candidate.translation,
        p1,
        p2,
        a_actual,
        candidate.second,
        u1,
        u2,
        capture,
        float(depth_score),
        float(p1_score),
        float(score),
        feasible,
        tuple(violations),
    )


def _same_solution(left: Solution, right: Solution) -> bool:
    same_turns = (
        left.mode == right.mode
        and abs(left.gripper.turn1 - right.gripper.turn1) < np.radians(2.0)
        and abs(left.gripper.turn2 - right.gripper.turn2) < np.radians(2.0)
    )
    same_contacts = (
        _cyclic_distance(left.u1, right.u1) < 0.01
        and _cyclic_distance(left.u2, right.u2) < 0.01
    )
    same_picture = left.target.hausdorff_distance(right.target) < 1.0e-4
    return same_turns and (same_contacts or same_picture)


def rank_solutions(solutions: Iterable[Solution], count=5) -> tuple[Solution, ...]:
    values = [item for item in solutions if item.feasible]
    if not values:
        return ()
    values.sort(key=lambda item: (item.depth_score, item.p1_score), reverse=True)
    unique = []
    for item in values:
        if any(_same_solution(item, previous) for previous in unique):
            continue
        unique.append(item)
        if len(unique) >= count:
            break
    return tuple(unique)


def _cancelled(cancel) -> bool:
    if cancel is None:
        return False
    if callable(cancel):
        return bool(cancel())
    return bool(cancel.is_set())


def _deadline_decision(
    now: float,
    deadline: float,
    wait_for_first: bool,
    solution_count: int,
    overtime: bool,
) -> tuple[bool, bool]:
    """Return (stop, overtime) for the normal-search/fallback policy."""
    if overtime:
        return solution_count > 0, True
    if now < deadline:
        return False, False
    if wait_for_first and solution_count == 0:
        return False, True
    return True, False


def _candidate_key(candidate: Candidate) -> tuple:
    return (
        candidate.mode,
        round(candidate.turn1, 6),
        round(candidate.turn2, 6),
        round(candidate.a, 5),
        round(candidate.second, 5),
        round(candidate.u1, 5),
        round(candidate.u2, 5),
    )


def solve_target(
    target: Target,
    settings: Settings = Settings(),
    progress: Progress | None = None,
    cancel=None,
) -> tuple[Solution, ...]:
    """Fit a fixed-size target by choosing arc length and rigid pose."""
    settings = settings.checked()
    started = time.perf_counter()
    deadline = started + settings.time_limit
    all_solutions: list[Solution] = []
    promising: list[tuple[float, Candidate, _Pair]] = []
    tested: set[tuple] = set()
    failure_counts: dict[str, int] = {}
    pairs_done = exact_checks = roots_found = 0
    feature_samples = 0
    levels_processed = 0
    overtime = False

    def notify(stage: str, **extra):
        if progress:
            progress(
                {
                    "stage": stage,
                    "elapsed": time.perf_counter() - started,
                    "pairs": pairs_done,
                    "roots": roots_found,
                    "exact": exact_checks,
                    "solutions": len(all_solutions),
                    "feature_samples": feature_samples,
                    "levels": levels_processed,
                    "overtime": overtime,
                    **extra,
                }
            )

    def stop_requested() -> bool:
        nonlocal overtime
        if _cancelled(cancel):
            return True
        stop, next_overtime = _deadline_decision(
            time.perf_counter(),
            deadline,
            settings.wait_for_first,
            len(all_solutions),
            overtime,
        )
        if next_overtime and not overtime:
            overtime = next_overtime
            notify("time limit exceeded; waiting for first solution")
        return stop

    def inspect(candidate: Candidate, pair: _Pair):
        nonlocal exact_checks, roots_found
        if stop_requested():
            return
        key = _candidate_key(candidate)
        if key in tested:
            return
        tested.add(key)
        roots_found += 1
        passed, penalty = _coarse_check(target, candidate, settings)
        promising.append((penalty, candidate, pair))
        if not passed:
            return
        exact_checks += 1
        solution = evaluate_exact(target, candidate, settings)
        if solution.feasible:
            all_solutions.append(solution)
        else:
            for reason in solution.violations:
                failure_counts[reason] = failure_counts.get(reason, 0) + 1

    for stage, level in enumerate(settings.boundary_levels):
        if stop_requested():
            break
        cone_step = (45.0, 15.0, 5.0)[min(stage, 2)]
        features = boundary_features(target, level, cone_step=cone_step)
        feature_samples += len(features)
        levels_processed += 1
        if stop_requested():
            break
        pairs = _contact_pairs(features, settings, target, should_stop=stop_requested)
        if stop_requested():
            break
        limit = settings.pair_limits[min(stage, len(settings.pair_limits) - 1)]
        pairs = _select_pairs(
            pairs,
            min(limit, len(pairs)),
            should_stop=stop_requested,
        )
        if stop_requested():
            break
        notify(
            "contact pairs",
            level=level,
            pair_total=len(pairs),
            feature_samples=feature_samples,
            levels=levels_processed,
        )

        a_values = np.linspace(0.0, 1.0 - settings.contact_guard, settings.contact_grid)
        arc_values = np.linspace(settings.contact_guard, 1.0, settings.contact_grid)
        stick_values = np.linspace(0.0, settings.n, settings.contact_grid) if settings.n > 0 else ()
        for pair in pairs:
            if stop_requested():
                break
            pairs_done += 1
            for mode, second_values in (("arc2", arc_values), ("stick", stick_values)):
                for a in a_values:
                    for second in second_values:
                        if stop_requested():
                            break
                        for candidate in _root_candidates(
                            pair, mode, float(a), float(second), settings
                        ):
                            inspect(candidate, pair)
                    if stop_requested():
                        break
            if pairs_done % 10 == 0:
                notify("constructing contacts", level=level, pair_total=len(pairs))

        if stop_requested():
            break

        promising.sort(key=lambda item: item[0])
        seeds = promising[:64]
        base_a = (1.0 - settings.contact_guard) / (settings.contact_grid - 1)
        base_second = 1.0 / (settings.contact_grid - 1)
        for refinement in range(settings.refinement_levels):
            if stop_requested():
                break
            notify("refining", level=level, refinement=refinement + 1)
            da = base_a / (2.0 ** (refinement + 1))
            for _, seed, pair in seeds:
                second_span = settings.n if seed.mode == "stick" else 1.0 - settings.contact_guard
                ds = base_second * second_span / (2.0 ** (refinement + 1))
                a_options = np.clip([seed.a - da, seed.a, seed.a + da], 0.0, 1.0 - settings.contact_guard)
                if seed.mode == "arc2":
                    second_options = np.clip(
                        [seed.second - ds, seed.second, seed.second + ds],
                        settings.contact_guard,
                        1.0,
                    )
                else:
                    second_options = np.clip(
                        [seed.second - ds, seed.second, seed.second + ds], 0.0, settings.n
                    )
                half_width = 2.0 * pi / max(settings.turn_samples - 1, 1)
                turn_range = (seed.turn1 - half_width, seed.turn1 + half_width)
                for a in np.unique(a_options):
                    for second in np.unique(second_options):
                        for candidate in _root_candidates(
                            pair,
                            seed.mode,
                            float(a),
                            float(second),
                            settings,
                            winding_values=(seed.winding,),
                            turn_range=turn_range,
                        ):
                            inspect(candidate, pair)
                        if stop_requested():
                            break
                    if stop_requested():
                        break
                if stop_requested():
                    break
            promising.sort(key=lambda item: item[0])
            seeds = promising[:64]

        rank_count = 1 if overtime else settings.solution_count
        ranked = rank_solutions(all_solutions, rank_count)
        if len(ranked) >= rank_count:
            recent = time.perf_counter() - started
            if recent >= min(settings.time_limit, 1.5 + 0.55 * settings.time_limit):
                break

    rank_count = 1 if overtime else settings.solution_count
    ranked = rank_solutions(all_solutions, rank_count)
    if _cancelled(cancel):
        notify("cancelled", result_count=len(ranked))
        return ranked
    if not ranked:
        details = ", ".join(
            f"{name}: {value}" for name, value in sorted(failure_counts.items(), key=lambda x: -x[1])[:3]
        )
        suffix = f" ({details})" if details else ""
        notify("no solution", result_count=0)
        scope = "after the complete overtime search" if overtime else f"within {settings.time_limit:.1f}s"
        hint = "" if overtime else "; increase --time-limit or use --wait-first"
        raise DesignError(f"no exact forward solution found {scope}{suffix}{hint}")
    notify(
        "finished",
        result_count=len(ranked),
        min_length=min(item.length for item in ranked),
        max_length=max(item.length for item in ranked),
        feature_samples=feature_samples,
        levels=levels_processed,
        failure_counts=dict(failure_counts),
    )
    return ranked


def _finish_axis(axis, points: Array, zoom=1.0) -> None:
    zoom = max(float(zoom), 0.1)
    points = np.asarray(points, dtype=float)
    x = max(float(np.max(np.abs(points[:, 0]))) / 0.88, 1.0e-6) / zoom
    down = max(0.0, -float(np.min(points[:, 1])))
    up = max(0.0, float(np.max(points[:, 1])))
    vertical = max(down / 0.26, up / 0.68, 1.0e-6) / zoom
    low, high = 0.28 * vertical, 0.72 * vertical
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(-x, x)
    axis.set_ylim(-low, high)
    axis.set_autoscale_on(False)
    axis.set_axisbelow(True)
    axis.grid(True, alpha=0.45)
    axis.axhline(0.0, color="#7f8c8d", linewidth=1.1, alpha=0.65)
    axis.axvline(0.0, color="#7f8c8d", linewidth=1.1, alpha=0.65)
    axis.tick_params(axis="both", which="both", length=0, labelbottom=False, labelleft=False)
    for spine in axis.spines.values():
        spine.set_visible(False)


def draw_solution(axis, solution: Solution, *, zoom=1.0) -> None:
    gripper = solution.gripper
    axis.plot(*gripper.arc1.T, color=ARC1_COLOR, linewidth=3.0)
    axis.plot(*gripper.arc2.T, color=ARC2_COLOR, linewidth=3.0)
    if len(gripper.stick) > 1:
        axis.plot(*gripper.stick.T, color=STICK_COLOR, linewidth=3.0)
    outline = np.asarray(solution.target.exterior.coords)
    axis.fill(*outline.T, color=TARGET_COLOR, alpha=0.28, zorder=4)
    axis.plot(*outline.T, color=TARGET_COLOR, linewidth=2.4, zorder=5)
    center = np.asarray(solution.target.centroid.coords[0])
    axis.scatter(*center, marker="x", s=85, linewidths=2.1, color=TARGET_COLOR, zorder=6)
    axis.scatter(
        [solution.p1[0], solution.p2[0]],
        [solution.p1[1], solution.p2[1]],
        s=18,
        color="#202427",
        zorder=7,
    )
    points = np.vstack([gripper.arc1, gripper.arc2, gripper.stick, outline])
    _finish_axis(axis, points, zoom)


def preview(solution: Solution, *, width=760, height=560, zoom=1.0) -> Array:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width / 100.0, height / 100.0), dpi=100.0)
    canvas = FigureCanvasAgg(figure)
    draw_solution(figure.subplots(), solution, zoom=zoom)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.98)
    canvas.draw()
    pixels = np.asarray(canvas.buffer_rgba(), dtype=np.uint8).copy()
    figure.clear()
    return pixels


def save_solution(solution: Solution, path: Path, *, announce=True) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(8.5, 8.5))
    FigureCanvasAgg(figure)
    draw_solution(figure.subplots(), solution)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.98)
    figure.savefig(path, dpi=220)
    figure.clear()
    if announce:
        print(f"Saved plot: {path}")


def parse_vertices(text: str) -> Array:
    try:
        values = [
            (float(pair.split(",")[0].strip()), float(pair.split(",")[1].strip()))
            for pair in text.split(";")
            if pair.strip()
        ]
    except (ValueError, IndexError) as exc:
        raise DesignError("vertices must look like: x1,y1;x2,y2;x3,y3") from exc
    return _clean_vertices(values)



# ============================================================================
# GRASP004 DELTA
# ----------------------------------------------------------------------------
# Version 004 inherits 003's replacement of grasp002's independent X/Y base translations and lock
# checkboxes with a physically narrower model:
#
#   * Pick one static solver solution explicitly ("Plan and execute").
#   * Choose a robot heading once; it stays fixed for the whole motion.
#   * The base may move only along that heading, as if driven by a linear motor.
#   * Motion state is q=(slide, turn1, turn2); slide=0 is the selected final grasp.
#   * The initial continuum is S-shaped: (+180,-180) or (-180,+180).
#   * A rectangular robot body is attached behind the arc base; the base point
#     is the midpoint of the body's front edge.  The body participates in target
#     collision checks (not just drawing).
#   * A good starting point is searched automatically along the allowed line.
#
# The static NEWARC solver above remains unchanged.  Planning, execution and
# viewing are still deliberately separated so they can later be cut into files.
# ============================================================================

# ============================================================================
# MOTION PLANNING MODULE -- BEGIN
# ============================================================================


class ContactMode(Enum):
    FREE = "free"
    P1 = "p1"
    CAPTURE = "capture"


class _PlanningPhase(Enum):
    RELEASE_P2 = "release_p2"
    RELEASE_P1 = "release_p1"
    FREE = "free"


@dataclass(frozen=True)
class TargetPose:
    """Canonical target pose; world placement is not a planning input in 004."""

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0

    @property
    def center(self) -> Array:
        return np.array([self.x, self.y], dtype=float)


@dataclass(frozen=True)
class RobotBody:
    """Simple rectangular mobile base/housing attached behind the continuum base.

    Dimensions are stored in world length units.  The continuum base point is
    the midpoint of the rectangle's FRONT edge.  The rectangle extends in the
    negative robot-heading direction.
    """

    length: float
    width: float

    def checked(self) -> "RobotBody":
        if self.length <= 0.0 or self.width <= 0.0:
            raise DesignError("robot body length/width must be positive")
        return self


@dataclass(frozen=True)
class GraspGoal:
    turn1: float
    turn2: float
    length: float
    n: float
    target: Polygon
    target_pose: TargetPose
    base_yaw: float
    final_base: Array
    p1: Array
    p2: Array
    u1: float
    u2: float
    second_contact_mode: str
    characteristic_size: float
    body: RobotBody

    @property
    def heading(self) -> Array:
        # Canonical build_gripper() starts along +Y.  Rotating that +Y tangent
        # by base_yaw gives the fixed rail / robot-facing direction in world.
        return rotate(np.array([0.0, 1.0]), self.base_yaw)

    @property
    def lateral(self) -> Array:
        h = self.heading
        return np.array([-h[1], h[0]], dtype=float)

    def base_at(self, slide: float) -> Array:
        return self.final_base + float(slide) * self.heading


@dataclass(frozen=True)
class MotionState:
    slide: float = 0.0
    turn1: float = 0.0
    turn2: float = 0.0
    mode: ContactMode = ContactMode.FREE

    @property
    def q(self) -> Array:
        return np.array([self.slide, self.turn1, self.turn2], dtype=float)


@dataclass(frozen=True)
class MotionMetrics:
    arc1_clearance: float
    side2_distal_clearance: float
    side2_clearance: float
    body_clearance: float
    arc1_penetrates: bool
    side2_penetrates: bool
    body_penetrates: bool
    contact_u1: float | None = None
    contact_u2: float | None = None

    @property
    def minimum_clearance(self) -> float:
        return min(self.arc1_clearance, self.side2_clearance, self.body_clearance)


@dataclass(frozen=True)
class PlanningStageReport:
    name: str
    success: bool
    reason: str
    expanded_nodes: int
    edge_checks: int
    cost: float


@dataclass(frozen=True)
class MotionPlan:
    states: tuple[MotionState, ...]
    success: bool
    reason: str
    expanded_nodes: int
    edge_checks: int
    cost: float
    stage_reports: tuple[PlanningStageReport, ...] = ()
    start_chirality: int = 0


@dataclass(frozen=True)
class StartCandidate:
    state: MotionState
    chirality: int
    score: float
    clearance: float


@dataclass(frozen=True)
class PlanningSettings:
    """Finite 3-DOF grid planner settings for q=(slide, turn1, turn2).

    Distance values with ``_relative`` suffix are scaled by target
    characteristic size.  Angle values are radians.  The grid is anchored at
    the exact selected static grasp, so q=(0,0,0) in INDEX coordinates is
    exactly (slide=0, goal.turn1, goal.turn2).
    """

    angle_grid_step: float = np.radians(4.0)
    slide_step_relative: float = 0.08
    edge_angle_step: float = np.radians(0.75)
    edge_slide_step_relative: float = 0.02
    contact_tolerance: float = 0.02
    penetration_tolerance: float = 1.0e-4
    release_clearance: float = 0.04
    pregrasp_clearance: float = 0.06
    second_contact_guard_fraction: float = 0.20
    slide_search_span_relative: float = 3.0
    start_search_step_relative: float = 0.12
    start_min_clearance_relative: float = 0.08
    start_candidate_limit: int = 12
    body_length_relative_arc: float = 0.35
    body_width_relative_arc: float = 0.28
    geometry_samples: int = 61
    edge_geometry_samples: int = 41
    start_connection_radius: int = 1
    max_expansions: int = 50000
    progress_stride: int = 250

    def checked(self) -> "PlanningSettings":
        if not 0.0 < self.angle_grid_step <= pi:
            raise DesignError("angle_grid_step must be in (0, pi]")
        if self.slide_step_relative <= 0.0:
            raise DesignError("slide_step_relative must be positive")
        if not 0.0 < self.edge_angle_step <= self.angle_grid_step:
            raise DesignError("edge_angle_step must be positive and <= angle_grid_step")
        if not 0.0 < self.edge_slide_step_relative <= self.slide_step_relative:
            raise DesignError("edge_slide_step_relative must be positive and <= slide_step_relative")
        for name in (
            "contact_tolerance",
            "penetration_tolerance",
            "release_clearance",
            "pregrasp_clearance",
            "slide_search_span_relative",
            "start_search_step_relative",
            "start_min_clearance_relative",
            "body_length_relative_arc",
            "body_width_relative_arc",
        ):
            if getattr(self, name) < 0.0:
                raise DesignError(f"{name} must be non-negative")
        if self.start_search_step_relative <= 0.0:
            raise DesignError("start_search_step_relative must be positive")
        if self.slide_search_span_relative <= 0.0:
            raise DesignError("slide_search_span_relative must be positive")
        if not 0.0 <= self.second_contact_guard_fraction < 0.95:
            raise DesignError("second_contact_guard_fraction must be in [0, 0.95)")
        if self.geometry_samples < 9 or self.edge_geometry_samples < 9:
            raise DesignError("motion geometry sampling is too small")
        if self.start_connection_radius < 0:
            raise DesignError("start_connection_radius must be non-negative")
        if self.max_expansions < 1:
            raise DesignError("max_expansions must be positive")
        if self.start_candidate_limit < 1:
            raise DesignError("start_candidate_limit must be positive")
        return self


@dataclass(frozen=True)
class _MotionTolerances:
    contact: float
    penetration: float
    release: float
    pregrasp: float
    slide_step: float
    edge_slide_step: float
    start_min_clearance: float
    slide_span: float
    start_step: float


def _transform_gripper(gripper: Gripper, angle: float, translation: Array) -> Gripper:
    translation = np.asarray(translation, dtype=float)

    def transform_points(points: Array) -> Array:
        return translation + rotate(points, angle)

    region = None
    if gripper.region is not None:
        coords = np.asarray(gripper.region.exterior.coords[:-1], dtype=float)
        region = orient(Polygon(transform_points(coords)), 1.0)
    return Gripper(
        gripper.turn1,
        gripper.turn2,
        gripper.n,
        gripper.length,
        transform_points(gripper.arc1),
        transform_points(gripper.arc2),
        transform_points(gripper.stick),
        transform_points(gripper.side2),
        transform_points(gripper.e1[None, :])[0],
        transform_points(gripper.q[None, :])[0],
        transform_points(gripper.e2[None, :])[0],
        transform_points(gripper.tip[None, :])[0],
        region,
    )


def grasp_goal_from_solution(
    solution: Solution,
    target_pose: TargetPose = TargetPose(),
    settings: PlanningSettings = PlanningSettings(),
) -> GraspGoal:
    """Place one selected static solution at the requested target world pose.

    Static NEWARC solved relative geometry in its canonical frame.  If

        x_static = translation + R(solution.rotation) x_target_local,

    while the user asks for

        x_world = target_center + R(target_pose.angle) x_target_local,

    then the entire static scene is rotated by

        delta = target_pose.angle - solution.rotation.

    This determines the final robot heading.  In hug that heading is NOT a
    planning DOF: the base may only slide parallel to it.
    """
    settings = settings.checked()
    center = target_pose.center
    delta = wrap_pi(target_pose.angle - solution.rotation)
    final_base = center - rotate(solution.translation, delta)
    static_outline = np.asarray(solution.target.exterior.coords[:-1], dtype=float)
    world_outline = center + rotate(static_outline - solution.translation, delta)
    target = orient(Polygon(world_outline), 1.0)
    p1 = center + rotate(solution.p1 - solution.translation, delta)
    p2 = center + rotate(solution.p2 - solution.translation, delta)
    bounds = target.bounds
    characteristic = max(bounds[2] - bounds[0], bounds[3] - bounds[1], 1.0e-9)
    body = RobotBody(
        max(settings.body_length_relative_arc * float(solution.length), 1.0e-6),
        max(settings.body_width_relative_arc * float(solution.length), 1.0e-6),
    ).checked()
    return GraspGoal(
        float(solution.gripper.turn1),
        float(solution.gripper.turn2),
        float(solution.length),
        float(solution.gripper.n),
        target,
        target_pose,
        float(delta),
        np.asarray(final_base, dtype=float),
        np.asarray(p1, dtype=float),
        np.asarray(p2, dtype=float),
        float(solution.u1),
        float(solution.u2),
        str(solution.mode),
        float(characteristic),
        body,
    )


def robot_body_polygon(goal: GraspGoal, slide: float) -> Polygon:
    base = goal.base_at(slide)
    h = goal.heading
    l = goal.lateral
    half = 0.5 * goal.body.width
    back = base - goal.body.length * h
    corners = np.array(
        [
            base - half * l,
            base + half * l,
            back + half * l,
            back - half * l,
        ],
        dtype=float,
    )
    return orient(Polygon(corners), 1.0)


def gripper_at_state(
    goal: GraspGoal,
    state: MotionState | Array | tuple[float, float, float],
    *,
    samples: int = 61,
) -> Gripper:
    values = state.q if isinstance(state, MotionState) else np.asarray(state, dtype=float)
    if values.shape != (3,):
        raise DesignError("motion q must be [slide, turn1, turn2]")
    local = build_gripper(
        float(values[1]),
        float(values[2]),
        goal.n,
        length=goal.length,
        samples=samples,
        with_region=False,
    )
    return _transform_gripper(local, goal.base_yaw, goal.base_at(float(values[0])))


def _motion_tolerances(goal: GraspGoal, settings: PlanningSettings) -> _MotionTolerances:
    size = max(goal.characteristic_size, 1.0e-9)
    return _MotionTolerances(
        settings.contact_tolerance * size,
        settings.penetration_tolerance * size,
        settings.release_clearance * size,
        settings.pregrasp_clearance * size,
        settings.slide_step_relative * size,
        settings.edge_slide_step_relative * size,
        settings.start_min_clearance_relative * size,
        settings.slide_search_span_relative * size,
        settings.start_search_step_relative * size,
    )


def _distal_subline(points: Array, guard_fraction: float) -> LineString:
    line = LineString(points)
    if line.length <= 1.0e-12 or guard_fraction <= 0.0:
        return line
    start = min(max(float(guard_fraction), 0.0), 0.95) * line.length
    piece = substring(line, start, line.length)
    return piece if isinstance(piece, LineString) else line


def _contact_u(line: LineString, boundary, tolerance: float) -> float | None:
    if line.distance(boundary) > tolerance:
        return None
    try:
        _, on_boundary = nearest_points(line, boundary)
        length = float(boundary.length)
        if length <= 1.0e-12:
            return None
        return float(boundary.project(on_boundary) / length) % 1.0
    except Exception:
        return None


def motion_metrics(
    goal: GraspGoal,
    state: MotionState | Array | tuple[float, float, float],
    settings: PlanningSettings = PlanningSettings(),
    *,
    samples: int | None = None,
) -> MotionMetrics:
    settings = settings.checked()
    tol = _motion_tolerances(goal, settings)
    values = state.q if isinstance(state, MotionState) else np.asarray(state, dtype=float)
    count = int(samples or settings.geometry_samples)
    gripper = gripper_at_state(goal, values, samples=count)
    line1 = LineString(gripper.arc1)
    line2 = LineString(gripper.side2)
    distal = _distal_subline(gripper.side2, settings.second_contact_guard_fraction)
    body = robot_body_polygon(goal, float(values[0]))
    boundary = goal.target.boundary
    inner = goal.target.buffer(-tol.penetration)
    p1_pen = bool(not inner.is_empty and line1.intersects(inner))
    p2_pen = bool(not inner.is_empty and line2.intersects(inner))
    body_pen = bool(not inner.is_empty and body.intersects(inner))
    c1 = float(line1.distance(boundary))
    c2 = float(line2.distance(boundary))
    c2d = float(distal.distance(boundary))
    cb = float(body.distance(boundary))
    return MotionMetrics(
        c1,
        c2d,
        c2,
        cb,
        p1_pen,
        p2_pen,
        body_pen,
        _contact_u(line1, boundary, tol.contact),
        _contact_u(distal, boundary, tol.contact),
    )


def _phase_state_valid(metrics: MotionMetrics, phase: _PlanningPhase, tol: _MotionTolerances) -> bool:
    if metrics.arc1_penetrates or metrics.side2_penetrates or metrics.body_penetrates:
        return False
    if phase is _PlanningPhase.RELEASE_P2:
        # P1 contact stays while distal side2 may detach.
        return metrics.arc1_clearance <= tol.contact
    if phase is _PlanningPhase.RELEASE_P1:
        # P2 must not be re-acquired while P1 is released.
        return metrics.side2_distal_clearance > tol.contact
    if phase is _PlanningPhase.FREE:
        return (
            metrics.arc1_clearance > tol.contact
            and metrics.side2_clearance > tol.contact
            and metrics.body_clearance > tol.contact
        )
    raise AssertionError(f"unhandled planning phase {phase}")


def _phase_goal_reached(metrics: MotionMetrics, phase: _PlanningPhase, tol: _MotionTolerances) -> bool:
    if phase is _PlanningPhase.RELEASE_P2:
        return (
            metrics.arc1_clearance <= tol.contact
            and metrics.side2_distal_clearance >= tol.release
        )
    if phase is _PlanningPhase.RELEASE_P1:
        return (
            metrics.arc1_clearance >= tol.pregrasp
            and metrics.side2_clearance >= tol.pregrasp
            and metrics.body_clearance >= tol.pregrasp
        )
    return False


def _q_to_state(q: Array, mode: ContactMode) -> MotionState:
    return MotionState(float(q[0]), float(q[1]), float(q[2]), mode)


def _edge_cost(a: Array, b: Array, tol: _MotionTolerances) -> float:
    delta = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    translational = abs(float(delta[0])) / max(tol.slide_step, 1.0e-12)
    angular = float(np.linalg.norm(delta[1:])) / max(np.radians(1.0), 1.0e-12)
    return float(np.hypot(translational, angular))


def _q_edge_valid(
    goal: GraspGoal,
    qa: Array,
    qb: Array,
    phase: _PlanningPhase,
    settings: PlanningSettings,
    tol: _MotionTolerances,
) -> bool:
    delta = np.asarray(qb, dtype=float) - np.asarray(qa, dtype=float)
    slide_count = abs(float(delta[0])) / max(tol.edge_slide_step, 1.0e-12)
    angle_count = max(abs(float(delta[1])), abs(float(delta[2]))) / max(
        settings.edge_angle_step, 1.0e-12
    )
    count = max(1, int(np.ceil(max(slide_count, angle_count))))
    for index in range(1, count + 1):
        alpha = index / count
        q = qa + alpha * delta
        metrics = motion_metrics(goal, q, settings, samples=settings.edge_geometry_samples)
        if not _phase_state_valid(metrics, phase, tol):
            return False
    return True


class _GoalAnchoredGrid:
    """Lazy finite grid over slide + both arc turns.

    Index (0,0,0) is exactly the selected static grasp.  This keeps the final
    solution unsnapped while allowing the base to move only on its fixed rail.
    """

    _NEIGHBORS = tuple(
        item
        for item in itertools.product((-1, 0, 1), repeat=3)
        if item != (0, 0, 0)
    )

    def __init__(
        self,
        goal: GraspGoal,
        settings: PlanningSettings,
        progress: Progress | None = None,
        cancel=None,
    ) -> None:
        self.goal = goal
        self.settings = settings.checked()
        self.progress = progress
        self.cancel = cancel
        self.tolerances = _motion_tolerances(goal, self.settings)
        self.anchor = np.array([0.0, goal.turn1, goal.turn2], dtype=float)
        self.slide_low = -self.tolerances.slide_span
        self.slide_high = self.tolerances.slide_span
        self._metrics_cache: dict[tuple[int, int, int], MotionMetrics] = {}
        self.edge_checks = 0

    def q(self, index: tuple[int, int, int]) -> Array:
        return np.array(
            [
                self.anchor[0] + index[0] * self.tolerances.slide_step,
                self.anchor[1] + index[1] * self.settings.angle_grid_step,
                self.anchor[2] + index[2] * self.settings.angle_grid_step,
            ],
            dtype=float,
        )

    def index_in_bounds(self, index: tuple[int, int, int]) -> bool:
        q = self.q(index)
        return bool(
            self.slide_low - 1.0e-10 <= q[0] <= self.slide_high + 1.0e-10
            and -pi - 1.0e-10 <= q[1] <= pi + 1.0e-10
            and -pi - 1.0e-10 <= q[2] <= pi + 1.0e-10
        )

    def metrics(self, index: tuple[int, int, int]) -> MotionMetrics:
        if index not in self._metrics_cache:
            self._metrics_cache[index] = motion_metrics(self.goal, self.q(index), self.settings)
        return self._metrics_cache[index]

    def valid(self, index: tuple[int, int, int], phase: _PlanningPhase) -> bool:
        return self.index_in_bounds(index) and _phase_state_valid(
            self.metrics(index), phase, self.tolerances
        )

    def edge_valid(
        self,
        left: tuple[int, int, int],
        right: tuple[int, int, int],
        phase: _PlanningPhase,
    ) -> bool:
        self.edge_checks += 1
        return _q_edge_valid(
            self.goal,
            self.q(left),
            self.q(right),
            phase,
            self.settings,
            self.tolerances,
        )

    def edge_q_valid(self, left: Array, right: Array, phase: _PlanningPhase) -> bool:
        self.edge_checks += 1
        return _q_edge_valid(
            self.goal,
            np.asarray(left, dtype=float),
            np.asarray(right, dtype=float),
            phase,
            self.settings,
            self.tolerances,
        )

    def cancelled(self) -> bool:
        return _cancelled(self.cancel)

    def notify(self, stage: str, expanded: int, open_size: int) -> None:
        if self.progress:
            self.progress(
                {
                    "stage": stage,
                    "expanded": int(expanded),
                    "open": int(open_size),
                    "edge_checks": int(self.edge_checks),
                }
            )

    def search(
        self,
        start: tuple[int, int, int],
        phase: _PlanningPhase,
        goal_predicate: Callable[[tuple[int, int, int], MotionMetrics], bool],
        *,
        explicit_goals: tuple[tuple[int, int, int], ...] = (),
        stage_name: str,
    ) -> tuple[list[Array] | None, PlanningStageReport]:
        if not self.valid(start, phase):
            return None, PlanningStageReport(stage_name, False, "stage start is invalid", 0, 0, 0.0)

        explicit_goals = tuple(explicit_goals)

        def heuristic(index: tuple[int, int, int]) -> float:
            if not explicit_goals:
                return 0.0
            q = self.q(index)
            return min(_edge_cost(q, self.q(goal_idx), self.tolerances) for goal_idx in explicit_goals)

        queue_heap: list[tuple[float, float, int, tuple[int, int, int]]] = []
        sequence = 0
        heapq.heappush(queue_heap, (heuristic(start), 0.0, sequence, start))
        costs = {start: 0.0}
        parents: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        expanded = 0
        edge_checks_at_start = self.edge_checks

        while queue_heap and expanded < self.settings.max_expansions:
            if self.cancelled():
                return None, PlanningStageReport(
                    stage_name,
                    False,
                    "cancelled",
                    expanded,
                    self.edge_checks - edge_checks_at_start,
                    0.0,
                )
            _, cost, _, current = heapq.heappop(queue_heap)
            if abs(cost - costs.get(current, float("inf"))) > 1.0e-12:
                continue
            expanded += 1
            metrics = self.metrics(current)
            if goal_predicate(current, metrics):
                indices = [current]
                while indices[-1] in parents:
                    indices.append(parents[indices[-1]])
                indices.reverse()
                path = [self.q(item) for item in indices]
                return path, PlanningStageReport(
                    stage_name,
                    True,
                    "ok",
                    expanded,
                    self.edge_checks - edge_checks_at_start,
                    float(cost),
                )

            if expanded % self.settings.progress_stride == 0:
                self.notify(stage_name, expanded, len(queue_heap))

            neighbor_deltas = (
                ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
                if phase is _PlanningPhase.FREE
                else self._NEIGHBORS
            )
            for delta in neighbor_deltas:
                neighbor = tuple(current[i] + delta[i] for i in range(3))
                if not self.valid(neighbor, phase):
                    continue
                if not self.edge_valid(current, neighbor, phase):
                    continue
                next_cost = cost + _edge_cost(self.q(current), self.q(neighbor), self.tolerances)
                if next_cost + 1.0e-14 >= costs.get(neighbor, float("inf")):
                    continue
                costs[neighbor] = next_cost
                parents[neighbor] = current
                sequence += 1
                heapq.heappush(
                    queue_heap,
                    (next_cost + heuristic(neighbor), next_cost, sequence, neighbor),
                )

        reason = "search budget exceeded" if expanded >= self.settings.max_expansions else "open set exhausted"
        return None, PlanningStageReport(
            stage_name,
            False,
            reason,
            expanded,
            self.edge_checks - edge_checks_at_start,
            0.0,
        )


def _deduplicate_q(values: list[Array], tolerance: float = 1.0e-12) -> list[Array]:
    result: list[Array] = []
    for value in values:
        q = np.asarray(value, dtype=float)
        if result and float(np.linalg.norm(q - result[-1])) <= tolerance:
            continue
        result.append(q)
    return result


def _annotate_forward_states(
    goal: GraspGoal,
    q_path: list[Array],
    settings: PlanningSettings,
) -> tuple[MotionState, ...]:
    tol = _motion_tolerances(goal, settings)
    result: list[MotionState] = []
    for index, q in enumerate(q_path):
        if index == len(q_path) - 1:
            mode = ContactMode.CAPTURE
        else:
            metrics = motion_metrics(goal, q, settings)
            mode = ContactMode.P1 if metrics.arc1_clearance <= tol.contact else ContactMode.FREE
        result.append(_q_to_state(q, mode))
    return tuple(result)


def _nearby_grid_indices(
    grid: _GoalAnchoredGrid,
    q: Array,
) -> tuple[tuple[int, int, int], ...]:
    q = np.asarray(q, dtype=float)
    raw = np.array(
        [
            q[0] / grid.tolerances.slide_step,
            (q[1] - grid.anchor[1]) / grid.settings.angle_grid_step,
            (q[2] - grid.anchor[2]) / grid.settings.angle_grid_step,
        ],
        dtype=float,
    )
    center = np.rint(raw).astype(int)
    radius = grid.settings.start_connection_radius
    values = [
        tuple(int(v) for v in item)
        for item in itertools.product(
            *(range(int(center[d] - radius), int(center[d] + radius + 1)) for d in range(3))
        )
    ]
    values = [item for item in values if grid.index_in_bounds(item)]
    values.sort(key=lambda item: float(np.linalg.norm(grid.q(item) - q)))
    return tuple(values)


def find_good_start_candidates(
    goal: GraspGoal,
    settings: PlanningSettings = PlanningSettings(),
    *,
    start_turns: tuple[float, float] | None = None,
) -> tuple[StartCandidate, ...]:
    """Generate collision-free S-shaped starts along the fixed rail.

    We inspect both exact S chiralities (+pi,-pi) and (-pi,+pi), and both rail
    directions.  Ranking prefers usable clearance but mildly penalizes needless
    distance from the selected final base.  Full reachability is checked later;
    `pick_and_go_plan()` tries candidates in this order until one plans.
    """
    settings = settings.checked()
    if start_turns is None:
        turn_candidates = ((1, (pi, -pi)), (-1, (-pi, pi)))
    else:
        values = np.asarray(start_turns, dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise DesignError("start_turns must be two finite angles")
        if np.any(np.abs(values) > pi + 1.0e-10):
            raise DesignError("start_turns must be between -180 and 180 degrees")
        turn_candidates = ((0, (float(values[0]), float(values[1]))),)
    tol = _motion_tolerances(goal, settings)
    count = max(1, int(np.ceil(tol.slide_span / tol.start_step)))
    offsets = np.linspace(-tol.slide_span, tol.slide_span, 2 * count + 1)
    candidates: list[StartCandidate] = []
    for chirality, turns in turn_candidates:
        for slide in offsets:
            state = MotionState(float(slide), float(turns[0]), float(turns[1]), ContactMode.FREE)
            metrics = motion_metrics(goal, state, settings)
            if not _phase_state_valid(metrics, _PlanningPhase.FREE, tol):
                continue
            clearance = metrics.minimum_clearance
            if clearance < tol.start_min_clearance:
                continue
            # A "good" start is safely clear but not pointlessly far away.
            # Saturating the clearance reward prevents the search from always
            # choosing the extreme end of the rail-search interval.
            size = max(goal.characteristic_size, 1.0e-9)
            clearance_reward = min(clearance / size, 0.60)
            distance_penalty = 0.15 * abs(float(slide)) / size
            score = clearance_reward - distance_penalty
            candidates.append(StartCandidate(state, chirality, float(score), float(clearance)))
    candidates.sort(key=lambda item: (item.score, item.clearance), reverse=True)
    # Keep distinct slide/chirality candidates only.
    unique: list[StartCandidate] = []
    for item in candidates:
        if any(
            prev.chirality == item.chirality
            and abs(prev.state.slide - item.state.slide) <= 0.25 * tol.start_step
            for prev in unique
        ):
            continue
        unique.append(item)
        if len(unique) >= settings.start_candidate_limit:
            break
    return tuple(unique)


def _plan_from_start(
    goal: GraspGoal,
    start: MotionState,
    settings: PlanningSettings,
    progress: Progress | None = None,
    cancel=None,
    *,
    chirality: int = 0,
) -> MotionPlan:
    settings = settings.checked()
    grid = _GoalAnchoredGrid(goal, settings, progress, cancel)
    reports: list[PlanningStageReport] = []
    capture = (0, 0, 0)

    r1, report = grid.search(
        capture,
        _PlanningPhase.RELEASE_P2,
        lambda _idx, metrics: _phase_goal_reached(metrics, _PlanningPhase.RELEASE_P2, grid.tolerances),
        stage_name="release_p2",
    )
    reports.append(report)
    if r1 is None:
        return MotionPlan(
            (), False, "P2_RELEASE_UNREACHABLE: " + report.reason,
            sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
            0.0, tuple(reports), chirality,
        )

    r1_end_q = r1[-1]
    near = _nearby_grid_indices(grid, r1_end_q)
    if not near:
        return MotionPlan((), False, "P1_RELEASE_START_OUT_OF_GRID", 0, 0, 0.0, tuple(reports), chirality)
    r1_end = min(near, key=lambda idx: float(np.linalg.norm(grid.q(idx) - r1_end_q)))
    r2, report = grid.search(
        r1_end,
        _PlanningPhase.RELEASE_P1,
        lambda _idx, metrics: _phase_goal_reached(metrics, _PlanningPhase.RELEASE_P1, grid.tolerances),
        stage_name="release_p1",
    )
    reports.append(report)
    if r2 is None:
        return MotionPlan(
            (), False, "P1_RELEASE_UNREACHABLE: " + report.reason,
            sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
            0.0, tuple(reports), chirality,
        )

    reverse_release = _deduplicate_q(r1 + r2[1:])
    pregrasp = reverse_release[-1]
    start_q = start.q
    start_metrics = motion_metrics(goal, start_q, settings)
    if not _phase_state_valid(start_metrics, _PlanningPhase.FREE, grid.tolerances):
        return MotionPlan(
            (), False, "START_INVALID: S-shaped initial configuration is not FREE",
            sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
            0.0, tuple(reports), chirality,
        )

    # Cheap exact connectors first.  Because the S start is deliberately
    # placed in free space, a two-segment primitive (reshape while far away,
    # then slide) often succeeds and avoids an expensive 3-D free-space grid.
    free_candidates = [
        [start_q, pregrasp],
        [start_q, np.array([start_q[0], pregrasp[1], pregrasp[2]]), pregrasp],
        [start_q, np.array([pregrasp[0], start_q[1], start_q[2]]), pregrasp],
        [
            start_q,
            np.array([start_q[0], 0.0, 0.0]),
            np.array([pregrasp[0], 0.0, 0.0]),
            pregrasp,
        ],
    ]
    forward_free = None
    primitive_edge_checks = 0
    for candidate_path in free_candidates:
        candidate_path = _deduplicate_q(candidate_path)
        ok = True
        for qa, qb in zip(candidate_path, candidate_path[1:]):
            primitive_edge_checks += 1
            if not grid.edge_q_valid(qa, qb, _PlanningPhase.FREE):
                ok = False
                break
        if ok:
            forward_free = candidate_path
            reports.append(
                PlanningStageReport(
                    "free_connect", True, "primitive connector", 0, primitive_edge_checks,
                    sum(_edge_cost(a, b, grid.tolerances) for a, b in zip(candidate_path, candidate_path[1:])),
                )
            )
            break

    if forward_free is None:
        connectors = _nearby_grid_indices(grid, start_q)
        connectors = tuple(idx for idx in connectors if grid.valid(idx, _PlanningPhase.FREE))
        connector_set = set(connectors)
        if not connectors:
            return MotionPlan(
                (), False, "START_CONNECTOR_UNAVAILABLE",
                sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
                0.0, tuple(reports), chirality,
            )
        pre_indices = _nearby_grid_indices(grid, pregrasp)
        if not pre_indices:
            return MotionPlan((), False, "PREGRASP_OUT_OF_GRID", 0, 0, 0.0, tuple(reports), chirality)
        pre_idx = min(pre_indices, key=lambda idx: float(np.linalg.norm(grid.q(idx) - pregrasp)))
        reverse_free, report = grid.search(
            pre_idx,
            _PlanningPhase.FREE,
            lambda idx, _metrics: idx in connector_set,
            explicit_goals=connectors,
            stage_name="free_connect",
        )
        reports.append(report)
        if reverse_free is None:
            return MotionPlan(
                (), False, "GOOD_START_UNREACHABLE: " + report.reason,
                sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
                0.0, tuple(reports), chirality,
            )
        forward_free = [start_q]
        connector_q = reverse_free[-1]
        if not grid.edge_q_valid(start_q, connector_q, _PlanningPhase.FREE):
            return MotionPlan(
                (), False, "START_CONNECTOR_EDGE_INVALID",
                sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
                0.0, tuple(reports), chirality,
            )
        forward_free.extend(reversed(reverse_free))
        if float(np.linalg.norm(forward_free[-1] - pregrasp)) > 1.0e-10:
            if not grid.edge_q_valid(forward_free[-1], pregrasp, _PlanningPhase.FREE):
                return MotionPlan(
                    (), False, "PREGRASP_CONNECTOR_INVALID",
                    sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
                    0.0, tuple(reports), chirality,
                )
            forward_free.append(pregrasp)

    forward_wrap = list(reversed(reverse_release))
    q_path = _deduplicate_q(forward_free + forward_wrap[1:])
    final_q = np.array([0.0, goal.turn1, goal.turn2], dtype=float)
    if float(np.linalg.norm(q_path[-1] - final_q)) > 1.0e-8:
        return MotionPlan(
            (), False, "FINAL_GOAL_MISMATCH",
            sum(x.expanded_nodes for x in reports), sum(x.edge_checks for x in reports),
            0.0, tuple(reports), chirality,
        )
    states = _annotate_forward_states(goal, q_path, settings)
    cost = sum(_edge_cost(a, b, grid.tolerances) for a, b in zip(q_path, q_path[1:]))
    return MotionPlan(
        states,
        True,
        "ok",
        sum(x.expanded_nodes for x in reports),
        sum(x.edge_checks for x in reports),
        float(cost),
        tuple(reports),
        chirality,
    )


def pick_and_go_plan(
    goal: GraspGoal,
    settings: PlanningSettings = PlanningSettings(),
    progress: Progress | None = None,
    cancel=None,
    *,
    start_turns: tuple[float, float] | None = None,
) -> tuple[StartCandidate | None, MotionPlan]:
    """Choose a configured start shape and plan to the explicitly picked grasp.

    Candidate ranking is geometry-only; reachability is then tested in ranking
    order.  The first reachable candidate is the selected good starting point.
    """
    candidates = find_good_start_candidates(goal, settings, start_turns=start_turns)
    if not candidates:
        return None, MotionPlan((), False, "NO_FREE_S_START_FOUND", 0, 0, 0.0, ())
    failures: list[str] = []
    for index, candidate in enumerate(candidates, 1):
        if _cancelled(cancel):
            return candidate, MotionPlan((), False, "cancelled", 0, 0, 0.0, (), candidate.chirality)
        if progress:
            progress(
                {
                    "stage": "good_start",
                    "candidate": index,
                    "candidate_total": len(candidates),
                    "slide": candidate.state.slide,
                    "chirality": candidate.chirality,
                    "turn1": candidate.state.turn1,
                    "turn2": candidate.state.turn2,
                }
            )
        plan = _plan_from_start(
            goal,
            candidate.state,
            settings,
            progress,
            cancel,
            chirality=candidate.chirality,
        )
        if plan.success:
            return candidate, plan
        failures.append(plan.reason)
    reason = "NO_REACHABLE_S_START: " + (failures[0] if failures else "all candidates failed")
    return candidates[0], MotionPlan((), False, reason, 0, 0, 0.0, (), candidates[0].chirality)


def motion_plan_report(
    plan: MotionPlan,
    start: StartCandidate | None = None,
    trajectory: TimedTrajectory | None = None,
) -> str:
    lines = [
        "=== PATH PLANNER SUMMARY ===",
        f"result = {'SUCCESS' if plan.success else 'FAILED'}",
        f"reason = {plan.reason}",
        f"grid states = {len(plan.states)}",
        f"grid nodes expanded = {plan.expanded_nodes}",
        f"collision edge checks = {plan.edge_checks}",
        f"path cost = {plan.cost:.6f}",
    ]
    if trajectory is not None:
        lines.extend(
            [
                f"trajectory samples = {len(trajectory.states)}",
                f"trajectory duration = {trajectory.duration:.3f} s",
            ]
        )
    if start is not None:
        if start.chirality > 0:
            label = "+180,-180"
            label_name = "initial S"
        elif start.chirality < 0:
            label = "-180,+180"
            label_name = "initial S"
        else:
            label = (
                f"{np.degrees(start.state.turn1):+.1f},"
                f"{np.degrees(start.state.turn2):+.1f} deg"
            )
            label_name = "initial turns"
        lines.extend(
            [
                f"good start slide = {start.state.slide:+.6f}",
                f"{label_name} = {label}",
                f"start clearance = {start.clearance:.6f}",
                f"start score = {start.score:.6f}",
            ]
        )
    lines.append("")
    lines.append("Planner stages")
    for stage in plan.stage_reports:
        lines.append(
            f"  {stage.name}: {'ok' if stage.success else 'failed'}; "
            f"expanded={stage.expanded_nodes}, edges={stage.edge_checks}, "
            f"cost={stage.cost:.4f}, {stage.reason}"
        )
    return "\n".join(lines)


# ============================================================================
# MOTION PLANNING MODULE -- END
# ============================================================================

# ============================================================================
# MOTION EXECUTION MODULE -- BEGIN
# ============================================================================


@dataclass(frozen=True)
class TimedState:
    time: float
    slide: float
    turn1: float
    turn2: float
    mode: ContactMode


@dataclass(frozen=True)
class TimedTrajectory:
    states: tuple[TimedState, ...]
    duration: float


def time_parameterize(
    plan: MotionPlan,
    *,
    max_turn_rate: float = np.radians(30.0),
    max_slide_speed: float = 0.40,
    sample_period: float = 0.05,
) -> TimedTrajectory:
    if not plan.success or not plan.states:
        raise DesignError("cannot time-parameterize an unsuccessful/empty motion plan")
    if max_turn_rate <= 0.0 or max_slide_speed <= 0.0 or sample_period <= 0.0:
        raise DesignError("trajectory rates and sample_period must be positive")
    first = plan.states[0]
    timed = [TimedState(0.0, first.slide, first.turn1, first.turn2, first.mode)]
    current_time = 0.0
    for left, right in zip(plan.states, plan.states[1:]):
        dslide = abs(right.slide - left.slide)
        dturn = max(abs(right.turn1 - left.turn1), abs(right.turn2 - left.turn2))
        duration = max(dslide / max_slide_speed, dturn / max_turn_rate)
        if duration <= 1.0e-12:
            continue
        count = max(1, int(np.ceil(duration / sample_period)))
        for sample in range(1, count + 1):
            alpha = sample / count
            timestamp = current_time + alpha * duration
            mode = right.mode if sample == count else left.mode
            timed.append(
                TimedState(
                    float(timestamp),
                    float(left.slide + alpha * (right.slide - left.slide)),
                    float(left.turn1 + alpha * (right.turn1 - left.turn1)),
                    float(left.turn2 + alpha * (right.turn2 - left.turn2)),
                    mode,
                )
            )
        current_time += duration
    if timed:
        last = timed[-1]
        timed[-1] = TimedState(float(current_time), last.slide, last.turn1, last.turn2, last.mode)
    return TimedTrajectory(tuple(timed), float(current_time))


def trajectory_state_at(trajectory: TimedTrajectory, timestamp: float) -> TimedState:
    if not trajectory.states:
        raise DesignError("trajectory contains no states")
    t = float(np.clip(timestamp, 0.0, trajectory.duration))
    times = [item.time for item in trajectory.states]
    index = bisect.bisect_right(times, t)
    if index <= 0:
        return trajectory.states[0]
    if index >= len(trajectory.states):
        return trajectory.states[-1]
    left, right = trajectory.states[index - 1], trajectory.states[index]
    span = right.time - left.time
    if span <= 1.0e-12:
        return right
    alpha = (t - left.time) / span
    return TimedState(
        t,
        float(left.slide + alpha * (right.slide - left.slide)),
        float(left.turn1 + alpha * (right.turn1 - left.turn1)),
        float(left.turn2 + alpha * (right.turn2 - left.turn2)),
        right.mode if alpha >= 1.0 - 1.0e-12 else left.mode,
    )


def execute_trajectory(
    trajectory: TimedTrajectory,
    send_command: Callable[[TimedState], None],
    *,
    realtime: bool = True,
) -> None:
    started = time.perf_counter()
    for state in trajectory.states:
        if realtime:
            remaining = state.time - (time.perf_counter() - started)
            if remaining > 0.0:
                time.sleep(remaining)
        send_command(state)


# ============================================================================
# MOTION EXECUTION MODULE -- END
# ============================================================================

# ============================================================================
# MOTION VIEWER MODULE -- BEGIN
# ============================================================================


def _motion_world_cloud(goal: GraspGoal, trajectory: TimedTrajectory) -> Array:
    parts = [np.asarray(goal.target.exterior.coords, dtype=float)]
    count = min(15, max(2, len(trajectory.states)))
    for timestamp in np.linspace(0.0, trajectory.duration, count):
        item = trajectory_state_at(trajectory, float(timestamp))
        q = np.array([item.slide, item.turn1, item.turn2], dtype=float)
        g = gripper_at_state(goal, q, samples=41)
        parts.extend([g.arc1, g.arc2, g.stick])
        parts.append(np.asarray(robot_body_polygon(goal, item.slide).exterior.coords, dtype=float))
    return np.vstack(parts)


def _find_ffmpeg_executable() -> str | None:
    """Return a usable system or bundled ffmpeg executable path."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        bundled = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None
    return str(bundled) if bundled.is_file() else None


def _configure_ffmpeg_writer(matplotlib, writers) -> bool:
    """Prefer system ffmpeg, then imageio-ffmpeg's bundled binary."""
    executable = _find_ffmpeg_executable()
    if executable is None:
        return False
    matplotlib.rcParams["animation.ffmpeg_path"] = executable
    return writers.is_available("ffmpeg")


class WindowVideoRecorder:
    """Encode the visible GLFW framebuffer without constructing a Matplotlib figure."""

    VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".gif"}

    @classmethod
    def normalized_path(cls, path: Path) -> Path:
        result = Path(path)
        if result.suffix == "":
            result = result.with_suffix(".mp4")
        if result.suffix.lower() not in cls.VIDEO_SUFFIXES:
            supported = ", ".join(sorted(cls.VIDEO_SUFFIXES))
            raise DesignError(f"window recording needs one of: {supported}")
        return result

    def __init__(self, path: Path, width: int, height: int, fps: int = 30):
        self.path = self.normalized_path(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        if self.width < 1 or self.height < 1 or self.fps < 1:
            raise DesignError("window recording dimensions and fps must be positive")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        executable = _find_ffmpeg_executable()
        if executable is None:
            raise DesignError(
                "window recording needs ffmpeg. Run `./venv.sh` or install "
                "ffmpeg, then try again"
            )

        suffix = self.path.suffix.lower()
        video_filter = (
            "vflip"
            if suffix == ".gif"
            else "vflip,scale=trunc(iw/2)*2:trunc(ih/2)*2"
        )
        command = [
            executable,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-vf",
            video_filter,
        ]
        if suffix == ".gif":
            command.extend(["-f", "gif"])
        elif suffix == ".webm":
            command.extend(["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p"])
        else:
            command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
            if suffix in {".mp4", ".m4v", ".mov"}:
                command.extend(["-movflags", "+faststart"])
        command.append(str(self.path))

        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._closed = False

    def write(self, frame: bytes) -> None:
        if self._closed or self._process.stdin is None:
            raise DesignError("window recorder is already closed")
        expected = self.width * self.height * 4
        if len(frame) != expected:
            raise DesignError(
                f"unexpected framebuffer size: got {len(frame)} bytes, expected {expected}"
            )
        try:
            self._process.stdin.write(frame)
        except (BrokenPipeError, OSError) as exc:
            detail = self._process.stderr.read().decode(errors="replace").strip()
            suffix = f": {detail}" if detail else ""
            raise DesignError(f"ffmpeg stopped while recording{suffix}") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        try:
            returncode = self._process.wait(timeout=60.0)
        except subprocess.TimeoutExpired as exc:
            self._process.kill()
            self._process.wait()
            raise DesignError("ffmpeg did not finish window recording within 60 seconds") from exc
        detail = ""
        if self._process.stderr is not None:
            detail = self._process.stderr.read().decode(errors="replace").strip()
        if returncode != 0:
            suffix = f": {detail}" if detail else ""
            raise DesignError(f"ffmpeg failed to write {self.path}{suffix}")

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        if self._process.poll() is None:
            self._process.terminate()
        try:
            self._process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()


def _framebuffer_crop_rect(
    screen_rect: tuple[float, float, float, float] | None,
    framebuffer_width: int,
    framebuffer_height: int,
) -> tuple[int, int, int, int]:
    """Convert an ImGui top-left rect to an OpenGL bottom-left crop rect."""
    if framebuffer_width < 1 or framebuffer_height < 1:
        raise DesignError("framebuffer dimensions must be positive")
    if screen_rect is None:
        return 0, 0, int(framebuffer_width), int(framebuffer_height)
    left, top, width, height = (float(value) for value in screen_rect)
    x = int(round(left))
    top_pixel = int(round(top))
    crop_width = int(round(width))
    crop_height = int(round(height))
    x = max(0, min(x, framebuffer_width - 1))
    top_pixel = max(0, min(top_pixel, framebuffer_height - 1))
    crop_width = min(crop_width, framebuffer_width - x)
    crop_height = min(crop_height, framebuffer_height - top_pixel)
    if crop_width < 1 or crop_height < 1:
        raise DesignError("preview canvas is outside the framebuffer")
    y = framebuffer_height - top_pixel - crop_height
    return x, y, crop_width, crop_height


def animate_trajectory(
    goal: GraspGoal,
    trajectory: TimedTrajectory,
    *,
    show: bool = True,
    save_path: Path | None = None,
    playback_speed: float = 1.0,
) -> None:
    import matplotlib
    if not show:
        # Video/GIF export is a non-interactive operation and must not depend
        # on the GUI backend selected by the host desktop.
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter, writers
    from matplotlib.patches import Polygon as MplPolygon

    if playback_speed <= 0.0:
        raise DesignError("playback_speed must be positive")

    save_path = Path(save_path) if save_path is not None else None
    writer = None
    fps = max(1, int(round(1.0 / 0.04)))
    if save_path is not None:
        if save_path.suffix == "":
            save_path = save_path.with_suffix(".mp4")
        suffix = save_path.suffix.lower()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if suffix == ".gif":
            if not writers.is_available("pillow"):
                raise DesignError("GIF 저장에는 Pillow writer가 필요합니다")
            writer = PillowWriter(fps=fps)
        elif suffix in {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}:
            if not _configure_ffmpeg_writer(matplotlib, writers):
                raise DesignError(
                    "영상 저장에는 ffmpeg가 필요합니다. `sudo apt install ffmpeg`를 "
                    "실행하거나 requirements.txt를 다시 설치하세요. "
                    ".gif 확장자는 ffmpeg 없이 사용할 수 있습니다"
                )
            writer = FFMpegWriter(
                fps=fps,
                metadata={"title": "hug Pick-and-go motion playback"},
                bitrate=1800,
            )
        else:
            raise DesignError(
                "지원하지 않는 animation 확장자입니다. .gif, .mp4, .m4v, .mov, "
                ".avi, .mkv, .webm 중 하나를 사용하세요"
            )

    figure, axis = plt.subplots(figsize=(8.5, 7.0))
    outline = np.asarray(goal.target.exterior.coords)
    axis.fill(*outline.T, color=TARGET_COLOR, alpha=0.28)
    axis.plot(*outline.T, color=TARGET_COLOR, linewidth=2.4)
    arc1_line, = axis.plot([], [], color=ARC1_COLOR, linewidth=3.0, label="arc1")
    arc2_line, = axis.plot([], [], color=ARC2_COLOR, linewidth=3.0, label="arc2")
    stick_line, = axis.plot([], [], color=STICK_COLOR, linewidth=3.0, label="stick")
    body_patch = MplPolygon(np.zeros((4, 2)), closed=True, alpha=0.35)
    axis.add_patch(body_patch)
    base_dot = axis.scatter([], [], s=38, marker="s", zorder=8)
    status = axis.text(0.02, 0.98, "", transform=axis.transAxes, va="top")
    cloud = _motion_world_cloud(goal, trajectory)
    min_x, min_y = np.min(cloud, axis=0)
    max_x, max_y = np.max(cloud, axis=0)
    span = max(max_x - min_x, max_y - min_y, 1.0e-6)
    pad = 0.12 * span
    axis.set_xlim(min_x - pad, max_x + pad)
    axis.set_ylim(min_y - pad, max_y + pad)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.35)
    axis.legend(loc="lower right")
    axis.set_title("hug Pick-and-go motion playback")

    frame_period = 0.04
    count = max(2, int(np.ceil(trajectory.duration / (frame_period * playback_speed))) + 1)
    times = np.linspace(0.0, trajectory.duration, count)

    def update(frame_index: int):
        item = trajectory_state_at(trajectory, float(times[frame_index]))
        q = np.array([item.slide, item.turn1, item.turn2], dtype=float)
        g = gripper_at_state(goal, q, samples=81)
        arc1_line.set_data(g.arc1[:, 0], g.arc1[:, 1])
        arc2_line.set_data(g.arc2[:, 0], g.arc2[:, 1])
        stick_line.set_data(g.stick[:, 0], g.stick[:, 1])
        body_coords = np.asarray(robot_body_polygon(goal, item.slide).exterior.coords[:-1])
        body_patch.set_xy(body_coords)
        base = goal.base_at(item.slide)
        base_dot.set_offsets(np.array([base]))
        status.set_text(
            f"t={item.time:.2f}/{trajectory.duration:.2f}s  mode={item.mode.value}\n"
            f"slide={item.slide:+.3f}  base=({base[0]:+.3f},{base[1]:+.3f})  "
            f"turn=({np.degrees(item.turn1):+.1f}°, {np.degrees(item.turn2):+.1f}°)"
        )
        return arc1_line, arc2_line, stick_line, body_patch, base_dot, status

    # A headless caller may use this function as a renderer smoke test without
    # asking for a window or an output file.  Rendering one deterministic frame
    # avoids constructing an unconsumed FuncAnimation (and its noisy warning).
    if not show and save_path is None:
        update(0)
        figure.canvas.draw()
        plt.close(figure)
        return

    animation = FuncAnimation(
        figure, update, frames=len(times), interval=1000.0 * frame_period, blit=False
    )
    if save_path is not None:
        animation.save(save_path, writer=writer, dpi=120)
        print(f"Saved animation: {save_path}")
    if show:
        plt.show()
    else:
        plt.close(figure)


# ============================================================================
# MOTION VIEWER MODULE -- END
# ============================================================================

# ============================================================================
# APP / GUI / CLI INTEGRATION
# ============================================================================


def _placed_target_polygon(target: Target, pose: TargetPose) -> Polygon:
    points = pose.center + rotate(target.vertices, pose.angle)
    return orient(Polygon(points), 1.0)



def _numbered_path(path: Path, index: int) -> Path:
    return path.with_name(f"{path.stem}_{index:02d}{path.suffix or '.png'}")


def solution_report(
    solutions: tuple[Solution, ...],
    elapsed: float,
    search_stats: dict | None = None,
    settings: Settings | None = None,
) -> str:
    stats = search_stats or {}
    lines = [
        "=== STATIC SOLVER SUMMARY ===",
        "result = SUCCESS",
        f"solutions returned = {len(solutions)}",
        f"elapsed = {elapsed:.3f} s",
        "",
        "Search work",
        "  method = target-first analytic construction + root refinement",
        "  IK calls = 0 (this solver does not use an iterative IK loop)",
        f"  boundary feature samples = {stats.get('feature_samples', 'n/a')}",
        f"  contact pairs checked = {stats.get('pairs', 'n/a')}",
        f"  root/candidate solves = {stats.get('roots', 'n/a')}",
        f"  exact geometry checks = {stats.get('exact', 'n/a')}",
    ]
    if settings is not None:
        lines.extend(
            [
                f"  requested solutions / time limit = "
                f"{settings.solution_count} / {settings.time_limit:.3f} s",
                f"  fixed gripper ratio = {settings.n:.3f}",
            ]
        )
    failure_counts = stats.get("failure_counts")
    if failure_counts:
        rejected = ", ".join(
            f"{name}={count}"
            for name, count in sorted(
                failure_counts.items(), key=lambda item: (-item[1], item[0])
            )[:5]
        )
        lines.append(f"  rejected exact candidates = {rejected}")
    lines.append("")
    lines.append("Solutions (ranked by centroid margin, descending)")
    for index, item in enumerate(solutions, 1):
        lines.extend(
            [
                f"\nSolution {index}",
                f"  turns       = ({np.degrees(item.gripper.turn1):+.3f}, "
                f"{np.degrees(item.gripper.turn2):+.3f}) deg",
                f"  n / mode    = {item.gripper.n:.3f} / {item.mode}",
                f"  arc length  = {item.length:.9f}",
                f"  P1 / P2     = {item.p1} / {item.p2}",
                f"  centroid margin score = {item.depth_score:.6f}",
                f"  P1 progress score     = {item.p1_score:.6f}",
            ]
        )
    return "\n".join(lines)


def solve_vertices(
    vertices: Iterable[Iterable[float]],
    settings: Settings,
    *,
    progress: Progress | None = None,
    cancel=None,
) -> tuple[tuple[Solution, ...], float]:
    target = make_target(vertices, sdf_resolution=settings.sdf_resolution)
    started = time.perf_counter()
    solutions = solve_target(target, settings, progress, cancel)
    return solutions, time.perf_counter() - started


def solve_template(
    kind: str,
    size: float,
    settings: Settings,
    *,
    progress: Progress | None = None,
    cancel=None,
) -> tuple[tuple[Solution, ...], float]:
    target = make_template_target(kind, size, sdf_resolution=settings.sdf_resolution)
    started = time.perf_counter()
    solutions = solve_target(target, settings, progress, cancel)
    return solutions, time.perf_counter() - started


def _solution_mesh(target: Target, solution: Solution | None) -> tuple[Array, ...]:
    if solution is None:
        return target.triangles
    return tuple(
        solution.translation + rotate(triangle, solution.rotation)
        for triangle in target.triangles
    )


def parser() -> argparse.ArgumentParser:
    """GUI-first normal operation; CLI exists mainly for regression/testing."""
    result = argparse.ArgumentParser(
        description="hug static grasp + Plan-and-execute rail-constrained motion planner"
    )
    result.add_argument("--gui", action="store_true", help="open the normal human-facing GUI")
    result.add_argument("--cli", action="store_true", help="run headless/test CLI mode")
    result.add_argument("--template", choices=TEMPLATES, default="circle")
    result.add_argument("--size", type=float, default=1.0)
    result.add_argument("--major-axis", type=float, default=1.0)
    result.add_argument("--vertices", help='custom polygon: "x1,y1;x2,y2;x3,y3"')
    result.add_argument("--n", type=float, default=0.155)
    result.add_argument("--solutions", type=int, default=5)
    result.add_argument("--time-limit", type=float, default=3.0)
    result.add_argument("--wait-first", action="store_true")
    result.add_argument("--output", type=Path, default=Path("hug.png"))

    # Motion testing controls.  Human-facing tuning is in GUI.
    result.add_argument(
        "--pick-and-go",
        action="store_true",
        help="legacy CLI name for plan-and-execute",
    )
    result.add_argument(
        "--plan-and-execute",
        action="store_true",
        help="plan a safe motion from the selected grasp to the configured start",
    )
    result.add_argument("--plan-motion", action="store_true", help="alias for --plan-and-execute")
    result.add_argument("--motion-solution", type=int, default=1)
    result.add_argument("--start-turn1-deg", type=float, default=180.0)
    result.add_argument("--start-turn2-deg", type=float, default=-180.0)
    result.add_argument("--angle-grid-step-deg", type=float, default=4.0)
    result.add_argument("--slide-step-relative", type=float, default=0.08)
    result.add_argument("--edge-angle-step-deg", type=float, default=0.75)
    result.add_argument("--edge-slide-step-relative", type=float, default=0.02)
    result.add_argument("--slide-search-span-relative", type=float, default=3.0)
    result.add_argument("--start-search-step-relative", type=float, default=0.12)
    result.add_argument("--start-min-clearance-relative", type=float, default=0.08)
    result.add_argument("--start-candidate-limit", type=int, default=12)
    result.add_argument("--body-length-relative-arc", type=float, default=0.35)
    result.add_argument("--body-width-relative-arc", type=float, default=0.28)
    result.add_argument("--max-expansions", type=int, default=50000)
    result.add_argument("--max-turn-rate-deg", type=float, default=30.0)
    result.add_argument("--max-slide-speed", type=float, default=0.40)
    result.add_argument("--playback-speed", type=float, default=1.0)
    result.add_argument("--animate", action="store_true")
    result.add_argument(
        "--save-animation",
        type=Path,
        help="save playback as .gif or a video (.mp4/.mov/.mkv; video needs ffmpeg)",
    )
    return result


def _set_hug_style_color(style, name: str, rgba: tuple[float, float, float, float]) -> None:
    import imgui

    color_id = getattr(imgui, name, None)
    if color_id is None:
        return
    try:
        style.colors[color_id] = rgba
    except Exception:
        pass


def _install_elesim_inspired_fonts() -> None:
    """Use Elesim's local font choices when present, without importing Elesim."""
    import imgui

    io = imgui.get_io()
    fonts = getattr(io, "fonts", None)
    if fonts is None or not hasattr(fonts, "add_font_from_file_ttf"):
        return
    candidates = (
        Path("/home/user/ws/elesim/ui/src/elesim_ui/fonts/NotoSansCJK/NotoSansCJKkr-Regular.otf"),
        Path("/home/user/ws/elesim/ui/src/elesim_ui/fonts/inter/Inter-Regular.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    font_path = next((path for path in candidates if path.is_file()), None)
    if font_path is None:
        return
    try:
        glyph_ranges = None
        get_korean_ranges = getattr(fonts, "get_glyph_ranges_korean", None)
        if callable(get_korean_ranges):
            try:
                glyph_ranges = get_korean_ranges()
            except Exception:
                glyph_ranges = None
        if glyph_ranges is not None:
            try:
                font = fonts.add_font_from_file_ttf(
                    str(font_path),
                    18.0,
                    glyph_ranges=glyph_ranges,
                )
            except TypeError:
                font = fonts.add_font_from_file_ttf(str(font_path), 18.0, None, glyph_ranges)
        else:
            font = fonts.add_font_from_file_ttf(str(font_path), 18.0)
        if font is not None and hasattr(io, "font_default"):
            io.font_default = font
    except Exception:
        # The visual theme remains useful when a font backend rejects a file.
        pass


def _install_hug_dark_style() -> None:
    """Apply the rounded Elesim-inspired control-panel structure in dark mode."""
    import imgui

    style = imgui.get_style()
    for attr, value in (
        ("window_rounding", 6.0),
        ("child_rounding", 5.0),
        ("frame_rounding", 4.0),
        ("grab_rounding", 4.0),
        ("popup_rounding", 5.0),
        ("scrollbar_rounding", 6.0),
        ("tab_rounding", 5.0),
        ("window_border_size", 1.0),
        ("child_border_size", 1.0),
        ("frame_border_size", 1.0),
    ):
        if hasattr(style, attr):
            try:
                setattr(style, attr, value)
            except Exception:
                pass
    for attr, value in (
        ("item_spacing", (8.0, 10.5)),
        ("frame_padding", (8.0, 6.0)),
        ("window_padding", (11.0, 13.5)),
        ("cell_padding", (7.0, 6.0)),
    ):
        if hasattr(style, attr):
            try:
                current = getattr(style, attr)
                current.x = float(value[0])
                current.y = float(value[1])
            except Exception:
                pass

    colors = {
        "COLOR_TEXT": (0.91, 0.94, 0.98, 1.00),
        "COLOR_TEXT_DISABLED": (0.50, 0.55, 0.64, 1.00),
        "COLOR_WINDOW_BACKGROUND": (0.055, 0.065, 0.085, 1.00),
        "COLOR_CHILD_BACKGROUND": (0.075, 0.090, 0.115, 1.00),
        "COLOR_POPUP_BACKGROUND": (0.080, 0.095, 0.125, 0.99),
        "COLOR_BORDER": (0.19, 0.24, 0.31, 1.00),
        "COLOR_BORDER_SHADOW": (0.00, 0.00, 0.00, 0.00),
        "COLOR_FRAME_BACKGROUND": (0.105, 0.125, 0.165, 1.00),
        "COLOR_FRAME_BACKGROUND_HOVERED": (0.15, 0.22, 0.32, 1.00),
        "COLOR_FRAME_BACKGROUND_ACTIVE": (0.10, 0.31, 0.49, 1.00),
        "COLOR_TITLE_BACKGROUND": (0.065, 0.080, 0.105, 1.00),
        "COLOR_TITLE_BACKGROUND_ACTIVE": (0.10, 0.16, 0.24, 1.00),
        "COLOR_TITLE_BACKGROUND_COLLAPSED": (0.055, 0.070, 0.095, 1.00),
        "COLOR_MENU_BAR_BACKGROUND": (0.070, 0.085, 0.110, 1.00),
        "COLOR_SCROLLBAR_BACKGROUND": (0.035, 0.045, 0.060, 1.00),
        "COLOR_SCROLLBAR_GRAB": (0.26, 0.32, 0.41, 1.00),
        "COLOR_SCROLLBAR_GRAB_HOVERED": (0.35, 0.44, 0.56, 1.00),
        "COLOR_SCROLLBAR_GRAB_ACTIVE": (0.44, 0.56, 0.70, 1.00),
        "COLOR_CHECK_MARK": (0.25, 0.67, 1.00, 1.00),
        "COLOR_SLIDER_GRAB": (0.20, 0.58, 1.00, 1.00),
        "COLOR_SLIDER_GRAB_ACTIVE": (0.32, 0.73, 1.00, 1.00),
        "COLOR_BUTTON": (0.12, 0.16, 0.21, 1.00),
        "COLOR_BUTTON_HOVERED": (0.17, 0.27, 0.40, 1.00),
        "COLOR_BUTTON_ACTIVE": (0.12, 0.36, 0.58, 1.00),
        "COLOR_HEADER": (0.12, 0.17, 0.23, 1.00),
        "COLOR_HEADER_HOVERED": (0.18, 0.30, 0.45, 1.00),
        "COLOR_HEADER_ACTIVE": (0.12, 0.42, 0.67, 1.00),
        "COLOR_SEPARATOR": (0.20, 0.25, 0.32, 1.00),
        "COLOR_SEPARATOR_HOVERED": (0.30, 0.52, 0.75, 1.00),
        "COLOR_SEPARATOR_ACTIVE": (0.22, 0.52, 0.82, 1.00),
        "COLOR_TAB": (0.10, 0.14, 0.19, 1.00),
        "COLOR_TAB_HOVERED": (0.16, 0.26, 0.40, 1.00),
        "COLOR_TAB_ACTIVE": (0.13, 0.24, 0.36, 1.00),
        "COLOR_TAB_UNFOCUSED": (0.075, 0.095, 0.125, 1.00),
        "COLOR_TAB_UNFOCUSED_ACTIVE": (0.10, 0.16, 0.24, 1.00),
        "COLOR_NAV_HIGHLIGHT": (0.25, 0.67, 1.00, 0.80),
    }
    for name, rgba in colors.items():
        _set_hug_style_color(style, name, rgba)


def _hug_section_title(label: str) -> None:
    import imgui

    try:
        imgui.text_colored(str(label).upper(), 0.40, 0.70, 1.00, 1.0)
    except Exception:
        imgui.text(str(label))


def launch_gui() -> None:
    os.environ.setdefault("PYOPENGL_PLATFORM", "glx")
    os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
    try:
        import glfw
        import imgui
        from imgui.integrations.glfw import GlfwRenderer
        from OpenGL.GL import (
            GL_COLOR_BUFFER_BIT,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            glClear,
            glClearColor,
            glReadPixels,
        )
    except ImportError as exc:
        raise RuntimeError(
            "install GUI dependencies with: python3 -m pip install -r requirements.txt"
        ) from exc

    if not glfw.init():
        raise RuntimeError(
            "GUI needs an X11/OpenGL display; this environment has no usable display. "
            "Use the headless CLI, for example: "
            "python hug.py --cli --template circle --solutions 1 "
            "--time-limit 1 --wait-first --pick-and-go"
        )
    glfw.window_hint(glfw.RESIZABLE, glfw.FALSE)
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    win_w, win_h = 1440, 900
    monitor = glfw.get_primary_monitor()
    if monitor is not None:
        mode = glfw.get_video_mode(monitor)
        if mode is not None:
            monitor_w = int(getattr(mode.size, "width", 0) or 0)
            monitor_h = int(getattr(mode.size, "height", 0) or 0)
            if monitor_w > 0 and monitor_h > 0:
                max_w = int(monitor_w * 0.90)
                max_h = int(monitor_h * 0.90)
                win_w = min(1440, max_w, int(max_h * 16.0 / 10.0))
                win_h = int(win_w * 10.0 / 16.0)
    window = glfw.create_window(win_w, win_h, "hug - Generate path + Play", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("failed to create the GLFW window")
    glfw.set_window_pos(window, 70, 55)
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    imgui.create_context()
    _install_elesim_inspired_fonts()
    _install_hug_dark_style()
    renderer = GlfwRenderer(window)

    state = {
        "vertices": [],
        "target": None,
        "template_index": 1,  # circle
        "template_size": 1.0,
        "major_axis": 1.0,
        "solutions": (),
        "index": 0,
        "picked_index": None,
        "solve_stats": {},
        "solve_settings": None,
        "solution_count": 5,
        "time_limit": 3.0,
        "start_turn1_deg": 180.0,
        "start_turn2_deg": -180.0,
        "playback_speed": 1.0,
        "animation_output": "hug.mp4",
        "running": False,
        "running_kind": None,
        "overtime": False,
        "motion_goal": None,
        "good_start": None,
        "motion_plan": None,
        "trajectory": None,
        "playing": False,
        "play_offset": 0.0,
        "play_started_wall": None,
        "recording_request": None,
        "window_recorder": None,
        "preview_rect": None,
        "recording_rect": None,
        "recording_next_frame": None,
        "recording_frames": 0,
        "recording_fps": 30,
        "status": "Circle default ready. Press Spawn.",
        "report": "hug: solve multiple grasps, select one, then generate a path and play it.",
        "zoom": 1.0,
        "pan": np.zeros(2, dtype=float),
    }

    messages: queue.Queue[tuple[str, object]] = queue.Queue()
    cancel_event = threading.Event()

    def busy() -> bool:
        return bool(state["running"])

    def current_solution() -> Solution | None:
        values = state["solutions"]
        return values[state["index"]] if values else None

    def target_pose() -> TargetPose:
        return TargetPose()

    def planning_settings() -> PlanningSettings:
        # Keep numerical planner knobs internal; the GUI exposes only the
        # target, solution budget, start pose, playback, and video controls.
        return PlanningSettings().checked()

    def reset_camera():
        state["zoom"] = 1.0
        state["pan"][:] = 0.0

    def reset_playback():
        state["playing"] = False
        state["play_offset"] = 0.0
        state["play_started_wall"] = None

    def invalidate_motion(message: str | None = None):
        state["picked_index"] = None
        state["motion_goal"] = None
        state["good_start"] = None
        state["motion_plan"] = None
        state["trajectory"] = None
        reset_playback()
        if message:
            state["status"] = message

    def invalidate_static(message="Static inputs changed. Press Solve."):
        state["solutions"] = ()
        state["index"] = 0
        state["solve_stats"] = {}
        state["solve_settings"] = None
        invalidate_motion()
        state["status"] = message

    def set_target(target: Target, description: str):
        state["target"] = target
        state["solutions"] = ()
        state["index"] = 0
        invalidate_motion()
        reset_camera()
        state["status"] = "Target ready. Set world pose, then Solve."
        state["report"] = (
            f"{description}\nvertices = {len(target.vertices)}\n"
            f"area = {target.area:.6f}\nmajor axis = {target.major_axis:.6f}"
        )

    def close_polygon():
        try:
            draft = np.asarray(state["vertices"], dtype=float)
            if len(draft) < 3:
                raise DesignError("custom polygon needs at least 3 points before closing")
            # Make the closing edge explicit at the GUI boundary.  The geometry
            # normalizer removes the repeated final point again, while Shapely
            # still receives an unambiguous closed ring.
            closed = np.vstack([draft, draft[0]])
            target = make_custom_target(closed, float(state["major_axis"]))
        except DesignError as exc:
            state["status"], state["report"] = "Invalid polygon", f"ERROR: {exc}"
            return
        state["vertices"] = target.vertices.tolist()
        set_target(target, "Custom uniform polygon")

    def spawn_template():
        kind = TEMPLATES[int(state["template_index"])]
        if kind == "custom":
            close_polygon()
            return
        try:
            target = make_template_target(kind, float(state["template_size"]))
        except DesignError as exc:
            state["status"], state["report"] = "Invalid template", f"ERROR: {exc}"
            return
        state["vertices"] = target.vertices.tolist()
        unit = "radius" if kind == "circle" else "side"
        set_target(target, f"{kind.title()} ({unit} = {state['template_size']:.6f})")

    def start_solve():
        if busy() or state["target"] is None:
            return
        try:
            settings = Settings(
                solution_count=int(state["solution_count"]),
                time_limit=float(state["time_limit"]),
            ).checked()
        except DesignError as exc:
            state["status"], state["report"] = "Invalid settings", f"ERROR: {exc}"
            return
        target = state["target"]
        cancel_event.clear()
        state["running"] = True
        state["running_kind"] = "solve"
        state["overtime"] = False
        state["solutions"] = ()
        state["index"] = 0
        state["solve_stats"] = {}
        state["solve_settings"] = settings
        invalidate_motion()
        state["status"] = "Starting static contact search..."
        state["report"] = "Constructing multiple exact P1/P2 grasp candidates."

        def progress(value):
            messages.put(("solve_progress", value))

        def worker():
            started = time.perf_counter()
            try:
                solutions = solve_target(target, settings, progress, cancel_event)
                messages.put(("solve_success", (solutions, time.perf_counter() - started)))
            except Exception as exc:
                messages.put(("solve_error", str(exc)))

        threading.Thread(target=worker, daemon=True, name="hug-static-solve").start()

    def start_pick_and_go():
        solution = current_solution()
        if busy() or solution is None:
            return
        try:
            psettings = planning_settings()
            goal = grasp_goal_from_solution(solution, target_pose(), psettings)
        except Exception as exc:
            state["status"], state["report"] = "Invalid motion goal", f"ERROR: {exc}"
            return

        # Explicitly freeze which solver result was picked.  Browsing to another
        # solution later does not silently redirect this plan.
        state["picked_index"] = int(state["index"])
        state["motion_goal"] = goal
        state["good_start"] = None
        state["motion_plan"] = None
        state["trajectory"] = None
        reset_playback()
        cancel_event.clear()
        state["running"] = True
        state["running_kind"] = "motion"
        start_turns = (
            float(np.radians(state["start_turn1_deg"])),
            float(np.radians(state["start_turn2_deg"])),
        )
        state["status"] = (
            f"Picked solution #{state['picked_index'] + 1}. "
            "Generating a collision-safe path from the configured start turns..."
        )
        state["report"] = (
            "Generate path + Play\n"
            f"fixed heading = {np.degrees(goal.base_yaw):+.2f} deg\n"
            "allowed base motion = one scalar slide parallel to heading\n"
            f"configured start turns = ({state['start_turn1_deg']:+.1f}, "
            f"{state['start_turn2_deg']:+.1f}) deg"
        )

        def progress(value):
            messages.put(("motion_progress", value))

        def worker():
            try:
                good_start, plan = pick_and_go_plan(
                    goal,
                    psettings,
                    progress,
                    cancel_event,
                    start_turns=start_turns,
                )
                if not plan.success:
                    messages.put(("motion_failure", (good_start, plan)))
                    return
                trajectory = time_parameterize(
                    plan,
                    max_turn_rate=np.radians(DEFAULT_MOTION_MAX_TURN_RATE_DEG),
                    max_slide_speed=DEFAULT_MOTION_MAX_SLIDE_SPEED,
                )
                messages.put(("motion_success", (goal, good_start, plan, trajectory)))
            except Exception as exc:
                messages.put(("motion_error", str(exc)))

        threading.Thread(target=worker, daemon=True, name="hug-pick-and-go").start()

    def toggle_playback():
        trajectory = state["trajectory"]
        if trajectory is None:
            return
        now = time.perf_counter()
        speed = max(float(state["playback_speed"]), 1.0e-6)
        if state["playing"]:
            started = state["play_started_wall"]
            if started is not None:
                state["play_offset"] = min(
                    trajectory.duration,
                    float(state["play_offset"]) + (now - float(started)) * speed,
                )
            state["playing"] = False
            state["play_started_wall"] = None
        else:
            if float(state["play_offset"]) >= trajectory.duration - 1.0e-12:
                state["play_offset"] = 0.0
            state["playing"] = True
            state["play_started_wall"] = now

    def playback_state() -> TimedState | None:
        trajectory = state["trajectory"]
        if trajectory is None:
            return None
        elapsed = float(state["play_offset"])
        if state["playing"] and state["play_started_wall"] is not None:
            elapsed += (time.perf_counter() - float(state["play_started_wall"])) * max(
                float(state["playback_speed"]), 1.0e-6
            )
            if elapsed >= trajectory.duration:
                elapsed = trajectory.duration
                state["play_offset"] = elapsed
                state["playing"] = False
                state["play_started_wall"] = None
        return trajectory_state_at(trajectory, elapsed)

    def save_current_animation():
        goal = state["motion_goal"]
        trajectory = state["trajectory"]
        if goal is None or trajectory is None or busy():
            return
        try:
            raw_path = str(state["animation_output"]).strip()
            if not raw_path:
                raise DesignError("animation output path is required")
            path = WindowVideoRecorder.normalized_path(Path(raw_path))
        except Exception as exc:
            state["status"], state["report"] = "Animation save failed", f"ERROR: {exc}"
            return

        # The GUI recorder reads the actual OpenGL framebuffer after ImGui has
        # rendered it.  Reset playback so the file contains the full motion.
        state["recording_request"] = path
        state["recording_frames"] = 0
        state["recording_next_frame"] = None
        state["running"] = True
        state["running_kind"] = "window-recording"
        state["status"] = f"Recording hug window to {path}..."
        state["report"] = (
            "Recording the visible GLFW/OpenGL window; no separate Matplotlib figure."
        )
        state["play_offset"] = 0.0
        state["playing"] = True
        state["play_started_wall"] = time.perf_counter()

    def finish_window_recording(*, abort: bool = False, reason: str | None = None):
        recorder = state["window_recorder"]
        state["window_recorder"] = None
        state["recording_request"] = None
        state["recording_rect"] = None
        state["recording_next_frame"] = None
        state["playing"] = False
        state["play_started_wall"] = None
        state["running"] = False
        state["running_kind"] = None
        if recorder is None:
            if reason:
                state["status"], state["report"] = "Window recording failed", f"ERROR: {reason}"
            return
        try:
            if abort:
                recorder.abort()
                if reason:
                    state["status"] = "Window recording failed"
                    state["report"] = f"ERROR: {reason}"
                else:
                    state["status"] = "Window recording cancelled"
                    state["report"] = f"Partial file may remain: {recorder.path}"
            else:
                recorder.close()
                state["status"] = f"Window animation saved: {recorder.path}"
                frame_count = int(state["recording_frames"])
                encoded_duration = frame_count / max(int(recorder.fps), 1)
                state["report"] = (
                    "=== VIDEO RECORDING SUMMARY ===\n"
                    "result = SUCCESS\n"
                    f"output = {recorder.path}\n"
                    f"playback speed = {float(state['playback_speed']):.2f}x\n"
                    f"frames / fps = {frame_count} / {recorder.fps}\n"
                    f"encoded duration = {encoded_duration:.3f} s\n"
                    f"crop size = {recorder.width}x{recorder.height}"
                )
        except Exception as exc:
            state["status"] = "Window recording failed"
            state["report"] = f"ERROR: {reason or exc}"

    def start_window_recording(width: int, height: int):
        path = state["recording_request"]
        if path is None or state["window_recorder"] is not None:
            return
        if width < 1 or height < 1:
            return
        try:
            crop = _framebuffer_crop_rect(state["preview_rect"], width, height)
            state["window_recorder"] = WindowVideoRecorder(
                path,
                crop[2],
                crop[3],
                fps=int(state["recording_fps"]),
            )
            state["recording_rect"] = crop
            state["recording_request"] = None
            state["recording_next_frame"] = time.perf_counter()
            state["status"] = f"Recording preview canvas: {state['window_recorder'].path}"
        except Exception as exc:
            state["recording_request"] = None
            state["playing"] = False
            state["play_started_wall"] = None
            state["running"] = False
            state["running_kind"] = None
            state["status"] = "Window recording failed"
            state["report"] = f"ERROR: {exc}"

    def capture_window_frame(width: int, height: int):
        recorder = state["window_recorder"]
        if recorder is None:
            return
        now = time.perf_counter()
        next_frame = state["recording_next_frame"]
        if next_frame is not None and now < float(next_frame):
            return
        try:
            crop = state["recording_rect"]
            if crop is None:
                raise DesignError("recording crop rectangle is missing")
            x, y, crop_width, crop_height = crop
            if x + crop_width > width or y + crop_height > height:
                raise DesignError("window framebuffer changed size during recording")
            pixels = glReadPixels(
                x, y, crop_width, crop_height, GL_RGBA, GL_UNSIGNED_BYTE
            )
            if isinstance(pixels, (bytes, bytearray, memoryview)):
                frame = bytes(pixels)
            else:
                frame = np.asarray(pixels, dtype=np.uint8).tobytes()
            recorder.write(frame)
            state["recording_frames"] += 1
            interval = 1.0 / max(int(state["recording_fps"]), 1)
            state["recording_next_frame"] = now + interval
        except Exception as exc:
            finish_window_recording(abort=True, reason=str(exc))

    def draw_canvas(width: float, height: float):
        width, height = max(width, 1.0), max(height, 1.0)
        left, top = imgui.get_cursor_screen_pos()
        state["preview_rect"] = (left, top, width, height)
        imgui.invisible_button("##hug_canvas", width, height)
        hovered = imgui.is_item_hovered()
        if imgui.is_item_active() and imgui.is_mouse_dragging(0):
            delta = imgui.get_io().mouse_delta
            state["pan"] += np.array([delta.x, delta.y], dtype=float)

        canvas = imgui.get_window_draw_list()
        color = imgui.get_color_u32_rgba
        canvas.push_clip_rect(left, top, left + width, top + height, True)
        # Keep the application chrome dark, but use a day-mode plotting
        # surface so the coordinate plane remains easy to read.
        canvas.add_rect_filled(left, top, left + width, top + height, color(0.98, 0.98, 0.98, 1.0))

        target = state["target"]
        solution = current_solution()
        goal: GraspGoal | None = state["motion_goal"]
        playback = playback_state()

        scene_target: Polygon | None = None
        scene_gripper: Gripper | None = None
        scene_body: Polygon | None = None
        base_point: Array | None = None
        heading: Array | None = None
        final_contacts: tuple[Array, Array] | None = None

        if goal is not None:
            scene_target = goal.target
            if playback is not None:
                q = np.array([playback.slide, playback.turn1, playback.turn2], dtype=float)
                scene_gripper = gripper_at_state(goal, q, samples=81)
                scene_body = robot_body_polygon(goal, playback.slide)
                base_point = goal.base_at(playback.slide)
            else:
                scene_gripper = gripper_at_state(
                    goal, np.array([0.0, goal.turn1, goal.turn2]), samples=81
                )
                scene_body = robot_body_polygon(goal, 0.0)
                base_point = goal.final_base
            heading = goal.heading
            final_contacts = (goal.p1, goal.p2)
        elif solution is not None:
            try:
                preview_goal = grasp_goal_from_solution(solution, target_pose(), planning_settings())
                scene_target = preview_goal.target
                scene_gripper = gripper_at_state(
                    preview_goal,
                    np.array([0.0, preview_goal.turn1, preview_goal.turn2]),
                    samples=81,
                )
                scene_body = robot_body_polygon(preview_goal, 0.0)
                base_point = preview_goal.final_base
                heading = preview_goal.heading
                final_contacts = (preview_goal.p1, preview_goal.p2)
            except Exception:
                pass
        elif target is not None:
            scene_target = _placed_target_polygon(target, target_pose())

        # Determine camera scale from visible geometry.
        parts: list[Array] = []
        if scene_target is not None:
            parts.append(np.asarray(scene_target.exterior.coords, dtype=float))
        if scene_gripper is not None:
            parts.extend([scene_gripper.arc1, scene_gripper.arc2, scene_gripper.stick])
        if scene_body is not None:
            parts.append(np.asarray(scene_body.exterior.coords, dtype=float))
        if not parts and state["vertices"]:
            parts.append(np.asarray(state["vertices"], dtype=float))

        wheel = float(imgui.get_io().mouse_wheel)
        if hovered and abs(wheel) > 1.0e-9:
            state["zoom"] = float(np.clip(state["zoom"] * (1.12**wheel), 0.25, 5.0))

        drafting_custom = state["target"] is None and int(state["template_index"]) == 0
        if parts and not drafting_custom:
            cloud = np.vstack(parts)
            min_x, min_y = np.min(cloud, axis=0)
            max_x, max_y = np.max(cloud, axis=0)
            span_x = max(max_x - min_x, 1.0e-6)
            span_y = max(max_y - min_y, 1.0e-6)
            center = np.array([(min_x + max_x) / 2.0, (min_y + max_y) / 2.0])
            scale = 0.82 * min(width / span_x, height / span_y) * float(state["zoom"])
            origin = np.array([left + width / 2.0, top + height / 2.0]) + np.array(
                [-scale * center[0], scale * center[1]]
            )
        else:
            scale = min(width, height) / 5.0 * float(state["zoom"])
            origin = np.array([left + width / 2.0, top + height / 2.0])
        origin += state["pan"]

        def screen(points):
            points = np.asarray(points, dtype=float)
            result = np.empty_like(points, dtype=float)
            result[..., 0] = origin[0] + scale * points[..., 0]
            result[..., 1] = origin[1] - scale * points[..., 1]
            return result

        def world(point):
            return np.array([(point[0] - origin[0]) / scale, (origin[1] - point[1]) / scale])

        # Grid and world axes.
        grid_color = color(0.55, 0.58, 0.60, 0.20)
        axis_color = color(0.42, 0.47, 0.48, 0.60)
        world_left = (left - origin[0]) / scale
        world_right = (left + width - origin[0]) / scale
        world_low = (origin[1] - (top + height)) / scale
        world_high = (origin[1] - top) / scale
        span = max(world_right - world_left, world_high - world_low)
        rough = max(span / 10.0, 1.0e-12)
        decade = 10.0 ** np.floor(np.log10(rough))
        multiple = next(value for value in (1.0, 2.0, 5.0, 10.0) if value * decade >= rough)
        spacing = multiple * decade
        for value in np.arange(np.floor(world_left / spacing), np.ceil(world_right / spacing) + 1) * spacing:
            a, b = screen([[value, world_low], [value, world_high]])
            canvas.add_line(*a, *b, axis_color if abs(value) < 1.0e-9 else grid_color, 1.0)
        for value in np.arange(np.floor(world_low / spacing), np.ceil(world_high / spacing) + 1) * spacing:
            a, b = screen([[world_left, value], [world_right, value]])
            canvas.add_line(*a, *b, axis_color if abs(value) < 1.0e-9 else grid_color, 1.0)

        if scene_target is not None:
            fill = color(*TARGET_COLOR, 0.28)
            outline_color = color(*TARGET_COLOR, 1.0)
            for triangle in _mesh(scene_target):
                shown = screen(triangle)
                canvas.add_triangle_filled(*shown.ravel(), fill)
            outline = screen(np.asarray(scene_target.exterior.coords, dtype=float))
            canvas.add_polyline(outline.tolist(), outline_color, True, 2.4)

        if scene_body is not None:
            body_screen = screen(np.asarray(scene_body.exterior.coords[:-1], dtype=float))
            body_fill = color(0.20, 0.24, 0.28, 0.30)
            body_edge = color(0.12, 0.15, 0.18, 0.95)
            # PyImGui 2.0 exposes filled triangles but not Dear ImGui's
            # AddConvexPolyFilled wrapper.  The robot body is a rectangle, so
            # two triangles provide the same fill and remain API-compatible.
            canvas.add_triangle_filled(*body_screen[[0, 1, 2]].ravel(), body_fill)
            canvas.add_triangle_filled(*body_screen[[0, 2, 3]].ravel(), body_fill)
            canvas.add_polyline(body_screen.tolist(), body_edge, True, 2.0)

        if scene_gripper is not None:
            for part, rgb in (
                (scene_gripper.arc1, ARC1_COLOR),
                (scene_gripper.arc2, ARC2_COLOR),
                (scene_gripper.stick, STICK_COLOR),
            ):
                shown = screen(part)
                if len(shown) > 1:
                    canvas.add_polyline(shown.tolist(), color(*rgb, 1.0), False, 3.0)

        if base_point is not None:
            b = screen(base_point[None, :])[0]
            canvas.add_rect_filled(b[0] - 4, b[1] - 4, b[0] + 4, b[1] + 4, color(0.05, 0.05, 0.05, 1.0))
        if base_point is not None and heading is not None:
            size = 0.35 * (goal.characteristic_size if goal is not None else 1.0)
            a, b = screen(np.vstack([base_point, base_point + size * heading]))
            canvas.add_line(*a, *b, color(0.10, 0.15, 0.20, 0.90), 2.0)
            canvas.add_circle_filled(*b, 3.5, color(0.10, 0.15, 0.20, 0.90), 10)

        if final_contacts is not None:
            contacts = screen(np.vstack(final_contacts))
            for p in contacts:
                canvas.add_circle(*p, 5.0, color(0.08, 0.08, 0.08, 0.95), 16, 1.8)

        # Custom target drafting only when target not spawned yet.
        if scene_target is None and state["target"] is None:
            vertices = np.asarray(state["vertices"], dtype=float)
            if len(vertices):
                shown = screen(vertices)
                if len(shown) > 1:
                    # Show the final edge while drafting as well, so the
                    # polygon never appears open between clicks and Close.
                    canvas.add_polyline(shown.tolist(), color(*TARGET_COLOR, 1.0), True, 2.2)
                for point in shown:
                    canvas.add_circle_filled(*point, 4.0, color(*TARGET_COLOR, 1.0), 12)
            if (
                int(state["template_index"]) == 0
                and hovered
                and not busy()
                and imgui.is_mouse_clicked(0)
            ):
                mouse = imgui.get_io().mouse_pos
                state["vertices"].append(world((mouse.x, mouse.y)).tolist())
                state["status"] = f"Draft vertices: {len(state['vertices'])}"

        # Overlay current motion state.
        if playback is not None and goal is not None:
            base = goal.base_at(playback.slide)
            text = (
                f"{playback.mode.value.upper()}   "
                f"slide={playback.slide:+.3f}   "
                f"base=({base[0]:+.2f},{base[1]:+.2f})   "
                f"turn=({np.degrees(playback.turn1):+.1f},{np.degrees(playback.turn2):+.1f}) deg"
            )
            canvas.add_text(left + 12, top + 10, color(0.10, 0.10, 0.12, 1.0), text)

        canvas.pop_clip_rect()

    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            renderer.process_inputs()

            while True:
                try:
                    kind, payload = messages.get_nowait()
                except queue.Empty:
                    break
                if kind == "solve_progress":
                    data = payload
                    state["solve_stats"] = dict(data)
                    state["overtime"] = bool(data.get("overtime", False))
                    state["status"] = (
                        f"Static: {data.get('stage','search')} | pairs={data.get('pairs',0)} "
                        f"roots={data.get('roots',0)} exact={data.get('exact',0)} "
                        f"solutions={data.get('solutions',0)}"
                    )
                elif kind == "solve_success":
                    solutions, elapsed = payload
                    state["running"] = False
                    state["running_kind"] = None
                    state["solutions"] = solutions
                    state["index"] = 0
                    state["status"] = (
                        f"Static solve finished: {len(solutions)} solution(s). "
                        "Browse, then Generate path + Play."
                    )
                    state["report"] = solution_report(
                        solutions,
                        elapsed,
                        state["solve_stats"],
                        state["solve_settings"],
                    )
                    reset_camera()
                elif kind == "solve_error":
                    state["running"] = False
                    state["running_kind"] = None
                    state["status"] = "Static solve failed"
                    state["report"] = f"ERROR: {payload}"
                elif kind == "motion_progress":
                    data = payload
                    stage = str(data.get("stage", "planning"))
                    if stage == "good_start":
                        turn1 = data.get("turn1")
                        turn2 = data.get("turn2")
                        if turn1 is not None and turn2 is not None:
                            label = (
                                f"({np.degrees(float(turn1)):+.1f},"
                                f"{np.degrees(float(turn2)):+.1f}) deg"
                            )
                            label_name = "turns"
                        else:
                            label = (
                                "+180,-180"
                                if int(data.get("chirality", 1)) > 0
                                else "-180,+180"
                            )
                            label_name = "S"
                        state["status"] = (
                            f"Good start {data.get('candidate',0)}/{data.get('candidate_total',0)}: "
                            f"slide={float(data.get('slide',0.0)):+.3f}, "
                            f"{label_name}={label}"
                        )
                    else:
                        state["status"] = (
                            f"Motion {stage}: expanded={data.get('expanded',0)} "
                            f"open={data.get('open',0)} edges={data.get('edge_checks',0)}"
                        )
                elif kind == "motion_failure":
                    good_start, plan = payload
                    state["running"] = False
                    state["running_kind"] = None
                    state["good_start"] = good_start
                    state["motion_plan"] = plan
                    state["trajectory"] = None
                    state["status"] = "Path generation failed under the internal finite-grid assumptions."
                    state["report"] = motion_plan_report(plan, good_start)
                elif kind == "motion_success":
                    goal, good_start, plan, trajectory = payload
                    state["running"] = False
                    state["running_kind"] = None
                    state["motion_goal"] = goal
                    state["good_start"] = good_start
                    state["motion_plan"] = plan
                    state["trajectory"] = trajectory
                    state["status"] = "Path ready. Playback started."
                    state["report"] = (
                        motion_plan_report(plan, good_start, trajectory)
                        + f"\nbase heading = {np.degrees(goal.base_yaw):+.3f} deg"
                    )
                    state["play_offset"] = 0.0
                    state["playing"] = True
                    state["play_started_wall"] = time.perf_counter()
                    reset_camera()
                elif kind == "motion_error":
                    state["running"] = False
                    state["running_kind"] = None
                    state["status"] = "Motion planning error"
                    state["report"] = f"ERROR: {payload}"
            width, height = glfw.get_framebuffer_size(window)
            start_window_recording(width, height)
            imgui.new_frame()
            imgui.set_next_window_position(0.0, 0.0)
            imgui.set_next_window_size(float(width), float(height))
            flags = (
                imgui.WINDOW_NO_TITLE_BAR
                | imgui.WINDOW_NO_MOVE
                | imgui.WINDOW_NO_RESIZE
                | imgui.WINDOW_NO_COLLAPSE
            )
            imgui.begin("hug##main", flags=flags)
            available_width, available_height = imgui.get_content_region_available()
            controls = min(430.0, max(360.0, available_width * 0.35))
            imgui.begin_child("controls", controls, available_height, border=True)
            imgui.text("hug | rail-constrained Generate path + Play")
            imgui.separator()
            disabled = busy()

            # TARGET SHAPE -------------------------------------------------
            _hug_section_title("Target definition")
            if not disabled:
                changed, value = imgui.combo(
                    "Target template", int(state["template_index"]), list(TEMPLATE_LABELS)
                )
                if changed:
                    state["template_index"] = int(value)
                    state["vertices"] = []
                    state["target"] = None
                    invalidate_static("Template changed. Define target and press Spawn.")
                    reset_camera()
                if int(state["template_index"]) == 0:
                    changed, value = imgui.input_float(
                        "Major axis", float(state["major_axis"]), format="%.4f"
                    )
                    if changed:
                        state["major_axis"] = max(float(value), 1.0e-6)
                        state["target"] = None
                        invalidate_static("Major axis changed. Close polygon again.")
                else:
                    label = "Radius" if TEMPLATES[int(state["template_index"])] == "circle" else "Side length"
                    changed, value = imgui.input_float(label, float(state["template_size"]), format="%.4f")
                    if changed:
                        state["template_size"] = max(float(value), 1.0e-6)
                        state["target"] = None
                        state["vertices"] = []
                        invalidate_static("Target size changed. Press Spawn.")

            # STATIC SOLVER ------------------------------------------------
            imgui.separator()
            _hug_section_title("Static grasp solver")
            if not disabled:
                changed, value = imgui.input_int("Solutions", int(state["solution_count"]))
                if changed:
                    state["solution_count"] = int(np.clip(value, 1, 20)); invalidate_static()
                changed, value = imgui.input_float(
                    "Time limit", float(state["time_limit"]), step=1.0, step_fast=5.0, format="%.1f"
                )
                if changed:
                    state["time_limit"] = float(np.clip(value, 0.1, 120.0)); invalidate_static()

            # HUG001 MOTION MODEL ----------------------------------------
            imgui.separator()
            _hug_section_title("Start pose")
            imgui.text_wrapped(
                "Base heading is fixed from the picked grasp. Base moves only on that rail; "
                "the initial turns below are user-configured."
            )
            if not disabled:
                changed, value = imgui.slider_float(
                    "Start turn1 [deg]",
                    float(state["start_turn1_deg"]),
                    -180.0,
                    180.0,
                    format="%.1f",
                )
                if changed:
                    state["start_turn1_deg"] = float(value)
                    invalidate_motion("Start turn1 changed. Plan again.")
                changed, value = imgui.slider_float(
                    "Start turn2 [deg]",
                    float(state["start_turn2_deg"]),
                    -180.0,
                    180.0,
                    format="%.1f",
                )
                if changed:
                    state["start_turn2_deg"] = float(value)
                    invalidate_motion("Start turn2 changed. Plan again.")

            # MAIN ACTIONS -------------------------------------------------
            imgui.separator()
            if disabled:
                if imgui.button("Cancel", width=110.0, height=30.0):
                    if state["running_kind"] == "window-recording":
                        finish_window_recording(abort=True)
                    else:
                        cancel_event.set()
                        state["status"] = "Cancelling..."
            else:
                if state["target"] is None:
                    label = "Close polygon" if int(state["template_index"]) == 0 and len(state["vertices"]) >= 3 else "Spawn"
                    if imgui.button(label, width=120.0, height=30.0):
                        spawn_template()
                    if int(state["template_index"]) == 0 and state["vertices"]:
                        imgui.same_line()
                        if imgui.button("Clear draft", width=105.0, height=30.0):
                            state["vertices"] = []
                else:
                    if imgui.button("Solve", width=100.0, height=30.0):
                        start_solve()
                    imgui.same_line()
                    if imgui.button("Edit target", width=110.0, height=30.0):
                        state["target"] = None
                        state["solutions"] = ()
                        invalidate_motion("Editing target.")

            solutions = state["solutions"]
            if solutions:
                imgui.separator()
                _hug_section_title("Static solutions")
                if imgui.button("Previous", width=90.0):
                    state["index"] = (state["index"] - 1) % len(solutions)
                imgui.same_line()
                imgui.text(f"{state['index'] + 1}/{len(solutions)}")
                imgui.same_line()
                if imgui.button("Next", width=75.0):
                    state["index"] = (state["index"] + 1) % len(solutions)
                picked = state["picked_index"]
                if picked is not None:
                    imgui.text(f"Picked solution: #{picked + 1} (frozen)")
                if not busy() and imgui.button("Generate path + Play", width=190.0, height=34.0):
                    start_pick_and_go()
                imgui.same_line()
                if state["motion_goal"] is not None and imgui.button("Clear motion", width=110.0, height=34.0):
                    invalidate_motion("Motion cleared; static solutions preserved.")

            trajectory = state["trajectory"]
            if trajectory is not None:
                imgui.separator()
                _hug_section_title("Playback and video")
                if not busy():
                    changed, value = imgui.slider_float(
                        "Playback speed", float(state["playback_speed"]), 0.1, 4.0, format="%.2fx"
                    )
                    if changed:
                        # Preserve current logical playback time before changing speed.
                        if state["playing"]:
                            toggle_playback()
                            state["playback_speed"] = max(float(value), 0.05)
                            toggle_playback()
                        else:
                            state["playback_speed"] = max(float(value), 0.05)
                if not busy():
                    if imgui.button("Pause" if state["playing"] else "Play", width=80.0):
                        toggle_playback()
                    imgui.same_line()
                    if imgui.button("Reset playback", width=120.0):
                        reset_playback()
                now_state = playback_state()
                if now_state is not None:
                    imgui.text(
                        f"Playback {now_state.mode.value}: "
                        f"{now_state.time:.2f}/{trajectory.duration:.2f} s"
                    )
                if not busy():
                    edited, value = imgui.input_text(
                        "Video output", str(state["animation_output"]), 2048
                    )
                    if edited:
                        state["animation_output"] = value
                    if imgui.button("Save video", width=150.0, height=30.0):
                        save_current_animation()

            imgui.separator()
            imgui.text_wrapped(f"Status: {state['status']}")
            imgui.end_child()

            imgui.same_line()
            imgui.begin_child("right", 0.0, available_height)
            _, right_height = imgui.get_content_region_available()
            details = min(260.0, max(150.0, right_height * 0.30))
            camera_row = 36.0
            imgui.begin_child(
                "canvas",
                0.0,
                max(240.0, right_height - details - camera_row - 10.0),
                border=True,
            )
            canvas_width, canvas_height = imgui.get_content_region_available()
            draw_canvas(canvas_width, canvas_height)
            imgui.end_child()
            if imgui.button("Reset Camera", width=120.0, height=28.0):
                reset_camera()
            imgui.begin_child("report", 0.0, 0.0, border=True)
            _hug_section_title("Log / report")
            report_text = str(state["report"])
            if imgui.button("Copy log", width=100.0, height=26.0):
                imgui.set_clipboard_text(report_text)
                state["status"] = "Log copied to clipboard."
            imgui.same_line()
            imgui.text_disabled("read-only; Ctrl+A / Ctrl+C also works")
            log_width, log_height = imgui.get_content_region_available()
            imgui.input_text_multiline(
                "##hug_report_log",
                report_text,
                max(len(report_text) + 1, 1024),
                max(float(log_width), 1.0),
                max(float(log_height), 80.0),
                flags=imgui.INPUT_TEXT_READ_ONLY,
            )
            imgui.end_child()
            imgui.end_child()
            imgui.end()

            glClearColor(0.055, 0.065, 0.085, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)
            imgui.render()
            renderer.render(imgui.get_draw_data())
            capture_window_frame(width, height)
            trajectory = state["trajectory"]
            if (
                state["window_recorder"] is not None
                and trajectory is not None
                and not state["playing"]
                and float(state["play_offset"]) >= trajectory.duration - 1.0e-9
            ):
                finish_window_recording()
            glfw.swap_buffers(window)
    finally:
        cancel_event.set()
        if state["window_recorder"] is not None or state["recording_request"] is not None:
            finish_window_recording(abort=True)
        renderer.shutdown()
        glfw.terminate()


def main() -> None:
    args = parser().parse_args()
    if len(sys.argv) == 1 or args.gui:
        try:
            launch_gui()
        except RuntimeError as exc:
            raise SystemExit(f"ERROR: {exc}") from exc
        return
    if not args.cli:
        raise SystemExit("use --cli for headless/testing mode, or run with no arguments for GUI")
    if args.template == "custom" and not args.vertices:
        raise SystemExit("--vertices is required for a custom target")

    try:
        static_settings = Settings(
            n=args.n,
            solution_count=args.solutions,
            time_limit=args.time_limit,
            wait_for_first=args.wait_first,
        ).checked()
        search_stats: dict = {}

        def static_progress(value):
            search_stats.update(value)

        if args.template == "custom":
            vertices = resize_major_axis(parse_vertices(args.vertices), args.major_axis)
            solutions, elapsed = solve_vertices(
                vertices, static_settings, progress=static_progress
            )
        else:
            solutions, elapsed = solve_template(
                args.template, args.size, static_settings, progress=static_progress
            )
        print(solution_report(solutions, elapsed, search_stats, static_settings))
        for index, solution in enumerate(solutions, 1):
            save_solution(solution, _numbered_path(args.output, index))

        if args.pick_and_go or args.plan_and_execute or args.plan_motion:
            selected = int(args.motion_solution) - 1
            if not 0 <= selected < len(solutions):
                raise DesignError(
                    f"--motion-solution must be 1..{len(solutions)}, got {args.motion_solution}"
                )
            psettings = PlanningSettings(
                angle_grid_step=np.radians(args.angle_grid_step_deg),
                slide_step_relative=args.slide_step_relative,
                edge_angle_step=np.radians(args.edge_angle_step_deg),
                edge_slide_step_relative=args.edge_slide_step_relative,
                slide_search_span_relative=args.slide_search_span_relative,
                start_search_step_relative=args.start_search_step_relative,
                start_min_clearance_relative=args.start_min_clearance_relative,
                start_candidate_limit=args.start_candidate_limit,
                body_length_relative_arc=args.body_length_relative_arc,
                body_width_relative_arc=args.body_width_relative_arc,
                max_expansions=args.max_expansions,
            ).checked()
            pose = TargetPose()
            goal = grasp_goal_from_solution(solutions[selected], pose, psettings)
            print(
                f"\nPicked static solution #{selected + 1}\n"
                f"  target pose = ({pose.x:+.4f}, {pose.y:+.4f}, {np.degrees(pose.angle):+.2f} deg)\n"
                f"  final base = ({goal.final_base[0]:+.6f}, {goal.final_base[1]:+.6f})\n"
                f"  fixed heading = {np.degrees(goal.base_yaw):+.3f} deg"
            )
            start_turns = (
                float(np.radians(args.start_turn1_deg)),
                float(np.radians(args.start_turn2_deg)),
            )
            good_start, plan = pick_and_go_plan(
                goal,
                psettings,
                start_turns=start_turns,
            )
            if not plan.success:
                raise DesignError(plan.reason)
            trajectory = time_parameterize(
                plan,
                max_turn_rate=np.radians(args.max_turn_rate_deg),
                max_slide_speed=args.max_slide_speed,
            )
            print(motion_plan_report(plan, good_start, trajectory))
            if args.animate or args.save_animation:
                animate_trajectory(
                    goal,
                    trajectory,
                    show=bool(args.animate),
                    save_path=args.save_animation,
                    playback_speed=args.playback_speed,
                )
    except DesignError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


if __name__ == "__main__":
    main()
