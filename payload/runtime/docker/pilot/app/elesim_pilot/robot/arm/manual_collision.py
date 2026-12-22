"""CPU certificate for a manual arm target on a level world floor."""
from copy import copy
from itertools import product
import time

import numpy as np

from elesim_pilot.reconstruction.scan_collision import ScanCollision
from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from .go2_world import BODY_MIN as _BODY_MIN, BODY_MAX as _BODY_MAX
from .swept_bounds import roll_sweep, sphere_intervals, sphere_sets_separated


_HOUSING_LOW = np.array([-.201, -.06, -.0069])
_HOUSING_HIGH = np.array([0., .06, .163])


class ArmClearanceViolation(ValueError):
    """Configuration at which a joint-box clearance test failed."""
    def __init__(self, reason, q):
        super().__init__(reason)
        self.q = np.array(q, copy=True)


class ManualArmCollision:
    def __init__(self, model_dir):
        arm = ArmSelfCollision(model_dir, joint_uncertainty=[.001, .015, .015, .015], cover_claw_travel=True)
        self.geometry = ScanCollision(arm, np.eye(4))
        self.link = np.repeat(arm.names, [len(arm.radii[name]) for name in arm.names])
        self.bounds = arm.bounds
        self.motion = np.vstack((arm.pair_lipschitz, self.geometry._lipschitz))

    def _self_clearances(self, q, gaps, span, deadline):
        return gaps - self.geometry.arm.required_gap

    def require_path(self, start, goal, world_from_arm, body_from_arm=None, previous=None):
        """Cover independent motor rates and any target still being superseded."""
        self._sweep(start, goal, world_from_arm, body_from_arm, previous)

    def retreat(self, start, goal, world, body, previous, *, home, deadline=None):
        """Find a single-axis exit from an existing external margin violation."""
        g = self.geometry
        arm = g.arm
        start, goal = arm._q(start), arm._q(goal)
        if previous is not None and np.any(abs(arm._q(previous)-start) > arm.uncertainty):
            raise ValueError('retreat blocked: outstanding arm target')
        centers = g._centers(start)
        floor = centers @ world[2, :3] + world[2, 3] - g._radii
        base = centers @ body[:3,:3].T + body[:3,3]
        delta = base[:,None] - np.clip(base[:,None], _BODY_MIN, _BODY_MAX)
        length = np.linalg.norm(delta, axis=2)
        trunk = length - g._radii[:,None]
        trunk[np.isin(self.link, ['plate','housing'])] = np.inf
        reserve = g._tracking_margin
        near = floor <= reserve + g.margin_m
        boxes = trunk <= (reserve + g.margin_m)[:,None]
        if not (near.any() or boxes.any()):
            raise ValueError('no external retreat margin')
        if np.any(floor <= reserve) or np.any(trunk <= reserve[:,None]):
            raise ValueError('retreat blocked: possible contact within tracking error')
        # A supporting plane at the closest point bounds distance to each
        # convex box from below. Keep each active box and sphere independent.
        rows, cols = np.nonzero(boxes)
        indices = np.r_[np.flatnonzero(near), rows]
        normals = np.vstack((np.tile(world[2,:3], (near.sum(),1)),
                             (delta[rows,cols]/length[rows,cols,None]) @ body[:3,:3]))
        axes = np.flatnonzero(abs(goal-start) > 1e-9)
        if not home and len(axes) != 1:
            raise ValueError('retreat requires one slider axis')
        for axis in reversed(axes):
            # Each downstream translation is multiplied by rotations whose
            # frequencies add. Speed bound times total frequency bounds
            # acceleration, including all mimic joints on this axis.
            frequency = sum(abs(j['multiplier'])*np.linalg.norm(j['axis'])
                            for j in arm.joints if j['index']==axis and j['kind']!='prismatic')
            curvature = g._lipschitz[indices,axis] * frequency
            step = goal[axis]-start[axis]
            count = max(1, int(np.ceil(abs(step)/.025)))
            left = centers[indices]
            for n in range(1, count+1):
                if deadline is not None and time.monotonic() >= deadline:
                    raise ValueError('manual arm retreat timed out')
                end = start.copy()
                end[axis] += step*n/count
                right = g._centers(end)[indices]
                # Distance to a convex solid along a curve has second
                # derivative >= -curvature. Use the current outward normal
                # and bound initial velocity by the chord plus Taylor error.
                if rows.size:
                    pos = left[near.sum():] @ body[:3,:3].T + body[:3,3]
                    direction = pos - np.clip(pos, _BODY_MIN[cols], _BODY_MAX[cols])
                    normals[near.sum():] = (direction/np.linalg.norm(direction,axis=1)[:,None]) @ body[:3,:3]
                rise = np.sum((right-left)*normals,axis=1)
                if not np.all(rise > 1.5*curvature*(step/count)**2 + 1e-10):
                    break
                left = right
                if home:
                    z = right[:near.sum()] @ world[2,:3] + world[2,3]
                    if np.any(z <= (g._radii+reserve+g.margin_m)[near]):
                        continue
                    try:
                        self.require_path(end,end,world,body)
                    except ValueError:
                        continue
                elif n != count:
                    continue
                self._sweep(start,end,world,body,previous,(near,boxes),deadline=deadline)
                return end
        raise ValueError('retreat blocked: no certified increasing clearance')

    def _sweep(self, start, goal, world_from_arm, body_from_arm, previous, retreat=None, *, deadline=None):
        g = self.geometry
        points = [g.arm._q(q) for q in (start, goal)]
        if previous is not None:
            points.append(g.arm._q(previous))
        world = np.asarray(world_from_arm)
        for frame in (world,) if body_from_arm is None else (world, body_from_arm):
            if frame.shape != (4, 4) or not np.isfinite(frame).all():
                raise ValueError('manual arm check requires a finite 4x4 mount transform')

        def external_gaps(q, centers, width, linear_span):
            floor = centers @ world[2, :3] + world[2, 3] - g._radii - width @ abs(world[2, :3])
            if retreat is not None:
                floor += g.margin_m * retreat[0]
            external = floor
            if body_from_arm is not None:
                rot, origin = body_from_arm[:3, :3], body_from_arm[:3, 3]
                body = centers @ rot.T + origin
                distances = np.maximum(np.maximum(_BODY_MIN - body[:, None],
                                                  body[:, None] - _BODY_MAX) - (width @ abs(rot.T))[:, None], 0.)
                gaps = np.linalg.norm(distances, axis=2)
                if retreat is not None:
                    gaps += g.margin_m * retreat[1]
                trunk = gaps.min(axis=1) - g._radii
                # The plate is the rigid attachment. For the prismatic housing
                # the mesh bounding box is tighter than its sphere cover.
                trunk[self.link == 'plate'] = np.inf
                center = rot @ ((_HOUSING_LOW + _HOUSING_HIGH)/2 + [q[0], 0, 0]) + origin
                extent = abs(rot) @ ((_HOUSING_HIGH - _HOUSING_LOW)/2 + [linear_span, 0, 0])
                delta = np.maximum(np.maximum(_BODY_MIN-center-extent, center-extent-_BODY_MAX), 0.)
                trunk[self.link == 'housing'] = np.linalg.norm(delta, axis=1).min()
                external = np.minimum(floor, trunk)
            return external - g.margin_m - g._tracking_margin, external == floor

        def clearances(q, span=None):
            centers, gaps = g.arm.centers_and_clearances(q)
            centers = centers @ g.base[:3, :3].T + g.base[:3, 3]
            env, floor_closest = external_gaps(q, centers, np.zeros_like(centers), 0.)
            own = self._self_clearances(q, gaps, span, deadline)
            if np.any(own <= 0):
                a, b = g.arm.pairs[int(np.argmin(own))]
                raise ArmClearanceViolation(f'manual arm path blocked: self-collision margin between {a} and {b}', q)
            if np.any(env <= 0):
                index = np.argmin(env)
                obstacle = 'floor' if floor_closest[index] else 'Go2 body'
                raise ArmClearanceViolation(f'manual arm path blocked: {self.link[index]} near {obstacle}', q)
            return np.r_[own, env]

        # The operator dispatcher shares a thread with DDS feedback. Leave
        # time in the 350 ms feedback window for transport and command issue.
        if deadline is None:
            deadline = time.monotonic() + .20
        if np.count_nonzero(np.ptp(points, axis=0) > g.arm.uncertainty) > 1:
            clearances(points[0])
        root_low, root_high = np.min(points, axis=0), np.max(points, axis=0)
        pending = [(root_low, root_high)]
        check_corners = np.count_nonzero((root_high-root_low)/2 > g.arm.uncertainty) > 1
        for index in range(512):
            if time.monotonic() > deadline:
                break
            low, high = pending.pop()
            mid = (low + high) * .5
            radii = (high - low) * .5
            other = radii.copy()
            other[1] = 0.
            # Float32 encoder readback can leave sub-micrometre/radian
            # changes on untouched axes. Their motion bound is included.
            if radii[1] > .1 and np.all(other <= 1e-6):
                centers, radial, tangent = roll_sweep(g.arm, mid, radii[1], other)
                gap, floor_closest = external_gaps(mid, centers, np.zeros_like(centers), 0.)
                if np.any(gap <= 0.):
                    i = np.argmin(gap)
                    obstacle = 'floor' if floor_closest[i] else 'Go2 body'
                    raise ArmClearanceViolation(f'manual arm path blocked: {self.link[i]} near {obstacle}', mid)
                width = abs(radial)*(1-np.cos(radii[1])) + abs(tangent)*np.sin(min(radii[1], np.pi/2))
                env, _ = external_gaps(mid, centers, width, other[0])
                if np.all(env > g._lipschitz @ other + 1e-12):
                    if not pending:
                        return
                    continue
                left, right = high.copy(), low.copy()
                left[1] = right[1] = mid[1]
                pending.extend(((low, left), (right, high)))
                continue
            gaps = clearances(mid, radii)
            uncertain = gaps <= self.motion @ radii
            if uncertain.any():
                centers, widths = sphere_intervals(g.arm, mid, radii)
                n = len(g.arm.pairs)
                for i in np.flatnonzero(uncertain[:n]):
                    a, b = g.arm.pairs[i]
                    if sphere_sets_separated(a, b, centers, widths, g.arm.radii, g.arm.required_gap[i]):
                        uncertain[i] = False
                env, _ = external_gaps(mid, np.concatenate(list(centers.values())),
                                       np.concatenate(list(widths.values())), radii[0])
                uncertain[n:] &= env <= 1e-12
            if uncertain.any():
                if index >= 8 and check_corners:
                    # Detect unsafe combinations of fast/slow axes before
                    # spending the subdivision budget on the easy half.
                    for corner in product(*[(a, b) if a < b else (a,) for a, b in zip(root_low, root_high)]):
                        if time.monotonic() > deadline:
                            break
                        # The initial multi-axis check already covered this corner.
                        if not np.array_equal(corner, points[0]):
                            clearances(np.asarray(corner))
                    check_corners = False
                axis = np.argmax(np.max(self.motion[uncertain] * radii, axis=0))
                left, right = high.copy(), low.copy()
                left[axis] = right[axis] = mid[axis]
                pending.extend(((low, left), (right, high)))
            if not pending:
                return
        raise ValueError('manual arm path blocked: clearance could not be certified within budget')

class HomePreflightCollision(ManualArmCollision):
    """Reuse manual sweep proofs for a single stationary Home planning snapshot."""

    def __init__(self, guard, world, body):
        arm = copy(guard.geometry.arm)
        arm._pose_cache = {}
        self.geometry = ScanCollision(arm, guard.geometry.base, margin_m=guard.geometry.margin_m)
        self.link, self.bounds, self.motion = guard.link, guard.bounds, guard.motion
        self._world = np.array(world, copy=True)
        self._body = None if body is None else np.array(body, copy=True)
        self._ranges = []
        self.record_ranges = True

    def require_path(self, start, goal, world_from_arm, body_from_arm=None, previous=None):
        if not (np.array_equal(self._world, world_from_arm) and np.array_equal(self._body, body_from_arm)):
            return super().require_path(start, goal, world_from_arm, body_from_arm, previous)
        points = [self.geometry.arm._q(q) for q in (start, goal)]
        if previous is not None:
            points.append(self.geometry.arm._q(previous))
        low, high = np.min(points, axis=0), np.max(points, axis=0)
        if any(np.all(lo <= low) and np.all(high <= hi) for lo, hi in self._ranges):
            return
        super().require_path(start, goal, world_from_arm, body_from_arm, previous)
        if self.record_ranges and len(self._ranges) < 256:
            self._ranges.append((low, high))
