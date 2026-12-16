"""Joint-space return candidates for mobile scans and the operator Home button."""
from dataclasses import dataclass
from itertools import permutations

from .swept_bounds import sphere_intervals

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def home_waypoints(start, points, goal):
    """Drop only consecutive identical targets. Preserve nonzero final corrections."""
    previous = start
    steps = []
    for point in points:
        if not np.array_equal(previous, point):
            steps.append(point)
            previous = point
    if not steps or not np.array_equal(previous, goal):
        steps.append(goal)
    return steps


def retracted_return_paths(current, goal, retract_limit):
    if goal[0] < current[0] - 1e-9:
        before = current.copy()
        before[0] = goal[0]
        yield 'retract_first', [before, goal]
    linear = min(current[0], goal[0], retract_limit)
    if linear < max(current[0], goal[0]) - 1e-9:
        before, after = current.copy(), goal.copy()
        before[0] = after[0] = linear
        yield 'retract_transform_extend', [before, after, goal]


def plan_home_detour(guard, start, goal, world, body, previous):
    """Yield after each certificate so DDS can process feedback between checks."""
    def candidates():
        # A single unsynchronised target covers an entire joint-space box.
        # Measured waypoints can safely narrow that box around the diagonal,
        # allowing the motors to travel together instead of in series.
        delta = abs(goal-start)
        if np.count_nonzero(delta > guard.geometry.arm.uncertainty) > 1:
            span = 8 * guard.geometry.arm.uncertainty
            count = int(np.ceil(np.max(delta/span)))
            if 1 < count <= 32:
                yield np.linspace(start, goal, count+1)[1:]
        limit = guard.bounds[0, 0] + guard.geometry.arm.uncertainty[0]
        for _, path in retracted_return_paths(start, goal, limit):
            yield path
        # Uncoordinated axes can sweep an unsafe configuration even with the
        # slide retracted. Try ordering their changes instead.
        for order in permutations(np.flatnonzero(abs(start-goal) > 1e-9)):
            q = start.copy()
            path = []
            for axis in order:
                q = q.copy()
                q[axis] = goal[axis]
                path.append(q)
            yield path

    checked = {}
    for path in candidates():
        a = start
        steps = []
        for b in path:
            if np.array_equal(a, b):
                continue
            key = (tuple(a), tuple(b), not steps)
            if key not in checked:
                try:
                    guard.require_path(a, b, world, body, previous=previous if not steps else None)
                    checked[key] = True
                except ValueError:
                    checked[key] = False
                yield None
            if not checked[key]:
                break
            steps.append(b)
            a = b
        else:
            if steps:
                yield steps
                return

def home_world_boxes(world_path):
    """Only shortcut worlds whose obstacles we can bound in the planner frame."""
    if world_path is None:
        return None
    world = yaml.safe_load(world_path.read_text())
    if not isinstance(world, dict) or set(world) - {'cuboid'}:
        return None
    boxes = []
    cuboids = world.get('cuboid', {})
    if not isinstance(cuboids, dict):
        return None
    for box in cuboids.values():
        if not isinstance(box, dict) or not {'pose', 'dims'} <= box.keys():
            return None
        pose = np.asarray(box['pose'], dtype=float)
        dims = np.asarray(box['dims'], dtype=float)
        if (pose.shape != (7,) or dims.shape != (3,) or not np.all(dims > 0)
                or not np.isfinite(dims).all() or not np.isfinite(pose).all()):
            raise ValueError('invalid cuRobo Home world cuboid')
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        boxes.append((pose[:3], rotation, dims / 2))
    return boxes


def require_home_shortcut(guard, left, right, world, body, previous, boxes):
    guard.require_path(left, right, world, body, previous=previous)
    if not boxes:
        return
    geometry = guard.geometry
    points = [left, right] if previous is None else [left, right, previous]
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    centers = geometry._centers((low + high) / 2)
    radius = (geometry._radii + geometry.margin_m + geometry._tracking_margin
              + geometry._lipschitz @ ((high - low) / 2))
    extents = None
    for origin, rotation, half_size in boxes:
        outside = np.maximum(abs((centers - origin) @ rotation) - half_size, 0.)
        if np.all(np.linalg.norm(outside, axis=1) > radius):
            continue
        if extents is None:
            _, widths = sphere_intervals(geometry.arm, (low + high) / 2, (high - low) / 2)
            extents = np.concatenate([widths[name] for name in geometry.arm.names])
        nearest = np.maximum(outside - extents @ abs(rotation), 0.)
        if np.any(np.linalg.norm(nearest, axis=1) <=
                  geometry._radii + geometry.margin_m + geometry._tracking_margin):
            raise ValueError('Home shortcut overlaps a cuRobo world obstacle bound')


@dataclass
class PreparedHomeStep:
    index: int
    low: np.ndarray
    high: np.ndarray
    floor: np.ndarray
    body: np.ndarray | None
    reach: float

    @classmethod
    def check(cls, guard, index, waypoint, target, world, body, boxes):
        geometry = guard.geometry
        tol = geometry.arm.uncertainty
        low = np.maximum(guard.bounds[:, 0], np.minimum(waypoint - tol, target))
        high = np.minimum(guard.bounds[:, 1], np.maximum(waypoint + tol, target))
        # Include the actual target in the certified box even at a joint limit.
        geometry.arm._q(target)
        floor = world.copy()
        floor[2, 3] -= .001  # Reserve a millimetre of clearance for measured base drift.
        require_home_shortcut(guard, low, high, floor, body, None, boxes)
        centers = geometry._centers((low + high) / 2)
        reach = np.max(np.linalg.norm(centers, axis=1) + geometry._tracking_margin
                       + geometry._lipschitz @ ((high - low) / 2))
        return cls(index, low, high, floor[2].copy(), None if body is None else body.copy(), reach)

    def covers(self, index, start, previous, world, body):
        if self.index != index or not np.array_equal(body, self.body):
            return False
        for q in (start, previous):
            if q is not None and not np.all((self.low <= q) & (q <= self.high)):
                return False
        # Any sphere center can lose at most reach * |delta normal| in height.
        return world[2, 3] - self.floor[3] >= self.reach * np.linalg.norm(world[2, :3] - self.floor[:3])


def compact_home_path(guard, start, steps, world, body, previous, boxes):
    """Bisect uncertifiable spans. Original edges are certified before any motion."""
    if boxes is None:
        return list(range(len(steps)))
    pending = [(0, len(steps))]
    points = [start, *steps]
    kept = []
    while pending:
        first, last = pending.pop()
        if last - first > 1:
            try:
                require_home_shortcut(guard, points[first], points[last], world, body,
                                      previous if first == 0 else None, boxes)
            except ValueError:
                middle = (first + last) // 2
                pending.extend(((middle, last), (first, middle)))
                yield None
                continue
            yield None
        kept.append(last - 1)
    return kept
