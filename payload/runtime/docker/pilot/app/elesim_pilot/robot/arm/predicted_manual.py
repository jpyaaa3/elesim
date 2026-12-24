"""Short CPU collision checks for physical operator moves only."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import time

import numpy as np

from elesim_protocol.arm_speed import MOTOR_DEG_S_PER_UNIT, PhysicalArmProfile

from .go2_world import BODY_NAMES, collision_frame
from .mounted_manual import mounted_model
from .manual_collision import ArmClearanceViolation

LIBRARY = Path('/opt/elesim/native/libelesim_manual.so')
BUDGET_S = .010
# Bisection resolution in m/rad. Never inflate geometry by this amount.
SLIDER_RESOLUTION = np.array([.00025, .00375, .00375, .00375])


class ManualBudgetExceeded(ValueError):
    """The command was not certified in the operator time budget."""


class ServoProfile:
    """Nominal velocity-based XM540 profiles, in m, rad and seconds."""

    def __init__(self, mapping, velocity=PhysicalArmProfile().arm_velocity,
                 acceleration=PhysicalArmProfile().arm_acceleration):
        # Use the same motor-to-joint calibration as command generation.
        joint_per_degree = np.array([
            (mapping.linear_q_max_m-mapping.linear_q_min_m)/(mapping.linear_u_max-mapping.linear_u_min),
            (mapping.roll_q_max_rad-mapping.roll_q_min_rad)/(mapping.roll_u_max-mapping.roll_u_min),
            (mapping.seg1_q_max_rad-mapping.seg1_q_min_rad)/(mapping.seg_u_max-mapping.seg_u_min),
            (mapping.seg2_q_max_rad-mapping.seg2_q_min_rad)/(mapping.seg_u_max-mapping.seg_u_min),
        ])
        # Profile Velocity is 0.229 rev/min per unit, Profile Acceleration
        # is 214.577 rev/min² per unit. Convert to motor deg/s and deg/s².
        self.speed = joint_per_degree * MOTOR_DEG_S_PER_UNIT * np.asarray(velocity)
        self.accel = joint_per_degree * (214.577 / 10.) * np.asarray(acceleration)
        for values in (self.speed, self.accel):
            if values.shape != (4,) or not np.isfinite(values).all() or np.any(values <= 0):
                raise ValueError('invalid velocity-based manual arm profile')

    def checkpoints(self, start, goal, velocity=None):
        """Split constant-acceleration motion at every speed change and reversal."""
        v = np.zeros(4) if velocity is None else np.asarray(velocity, dtype=float)
        if v.shape != (4,) or not np.isfinite(v).all():
            raise ValueError('invalid arm velocity')
        # If the requested endpoint is inside the braking distance, the
        # servo must first travel past it, stop and return.
        stop = v * abs(v) / (2*self.accel)
        direction = np.where(goal-start >= stop, 1., -1.)
        u = direction*v
        distance = direction*(goal-start)
        peak = np.minimum(self.speed, np.sqrt(np.maximum(0., self.accel*distance + .5*u*u)))
        # A measured speed can slightly exceed the nominal profile limit.
        acceleration = np.where(peak >= u, self.accel, -self.accel)
        ramp = (peak-u)/acceleration
        ramp_distance = .5*(peak+u)*ramp
        cruise = np.where(peak == self.speed,
                          np.maximum(0., distance-ramp_distance-.5*peak**2/self.accel)/self.speed, 0.)
        brake = ramp+cruise
        end = brake+peak/self.accel
        turn = np.minimum(ramp, np.maximum(0., -u/self.accel))
        knots = np.unique(np.concatenate(([0.], turn, ramp, brake, end)))
        if len(knots) == 1:
            return np.zeros(3), np.tile(start, (3, 1))
        times = np.empty(2*len(knots)-1)
        times[::2] = knots
        times[1::2] = (knots[:-1]+knots[1:])*.5
        t = times[:, None]
        traveled = np.where(t < ramp, u*t+.5*acceleration*t*t,
                            np.where(t < brake, ramp_distance+peak*(t-ramp),
                                     distance-.5*self.accel*np.maximum(end-t, 0.)**2))
        points = start+direction*traveled
        points = np.where(t >= end, goal, points)
        points[0], points[-1] = start, goal
        return times, points


class PredictedManualCollision:
    def __init__(self, guard, profile, library=LIBRARY):
        self.diagnostic = None
        self.profile = profile
        g = guard.geometry
        arm = self.arm = g.arm
        self.margin = g.margin_m
        if arm.names[:2] != ['plate', 'housing'] or arm.base != 'plate' or len(arm.names) > 64:
            raise ValueError('unsupported manual arm geometry')
        # Pack constant data once. The C++ reader uses the same link order as the URDF.
        joints = {j['child']: j for j in arm.joints}
        links = []
        for i, name in enumerate(arm.names):
            parent, axis, multiplier, offset = -1, -1, 0., 0.
            direction, origin = np.zeros(3), np.eye(4)
            if i:
                j = joints[name]
                parent = arm.names.index(j['parent'])
                if parent >= i:
                    raise ValueError('manual collision links must be in parent order')
                origin = j['t']
                if j['index'] is not None:
                    axis, multiplier, offset = j['index'], j['multiplier'], j['offset']
                    direction = j['axis']
                    expected = 'prismatic' if axis == 0 else 'revolute'
                    if (axis not in range(4) or j['kind'] != expected
                            or abs(np.linalg.norm(direction)-1) > 1e-10):
                        raise ValueError('invalid manual arm joint')
            # Fill the remaining sphere range and movement bounds from the mounted model.
            links.append([*origin[:3].flat, parent, axis, multiplier, offset, *direction] + [0.]*7)
        self.links = np.array(links, dtype=np.float64)
        self.spheres, self.pairs, self.boxes = mounted_model(arm, self.links)
        if (self.links.shape[1] != 26 or self.pairs.shape[1] != 7 or self.boxes.shape != (5, 6)
                or self.spheres.shape != (int(self.links[:, 20].sum()), 4)
                or not all(x.flags.c_contiguous and np.isfinite(x).all()
                           for x in (self.links, self.spheres, self.pairs, self.boxes))):
            raise ValueError('invalid manual collision model')
        native = ct.CDLL(str(library))
        self._kernel = native.manual_sweep_v4
        ptr = ct.c_void_p
        self._kernel.argtypes = [ptr, ct.c_int, ptr, ptr, ct.c_int, ptr, ptr, ptr, ct.c_double,
                                 ptr, ct.c_int, ct.c_double, ptr, ct.c_double]
        self._kernel.restype = ct.c_int

    def slider_target(self, start, goal, world, body, edited, *, velocity=None, deadline=None):
        """Return one checked target. Never send the probes or change untouched axes."""
        deadline = time.monotonic()+BUDGET_S if deadline is None else deadline
        start, goal = self.arm._q(start), self.arm._q(goal)
        try:
            self.require_path(start, goal, world, body, velocity=velocity, deadline=deadline)
            return goal
        except ArmClearanceViolation as blocked:
            rejection = self.diagnostic
            if np.array_equal(start, blocked.q):
                raise
            low, high = np.where(edited, start, goal), goal
            # Only a single moving joint can reuse a certified spatial interval.
            # After braking, every target beyond the stopping point traverses
            # the same positions even when the velocity profile changes.
            v = np.zeros(4) if velocity is None else np.asarray(velocity)
            stop = start + v*abs(v)/(2*self.profile.accel)
            single = np.count_nonzero((start != goal) | (v != 0)) == 1
            if single and np.all((blocked.q-low)*(blocked.q-high) <= 0):
                high = blocked.q
            best = None
            accepted = None
            longest = 0.
            for _ in range(10):
                if np.all(abs(high-low) <= SLIDER_RESOLUTION):
                    break
                before = time.monotonic()
                if best is not None and deadline-before < 1.5*longest:
                    break
                mid = .5*(low+high)
                reuse = single and best is not None and np.all((stop-low)*(goal-low) <= 0)
                try:
                    self.require_path(low if reuse else start, mid, world, body,
                                      velocity=None if reuse else velocity, deadline=deadline)
                except ArmClearanceViolation:
                    high = mid
                else:
                    accepted = self.diagnostic
                    best = low = mid
                longest = max(longest, time.monotonic()-before)
            if best is None:
                self.diagnostic = rejection
                raise
            self.diagnostic = dict(accepted, clipped=True, limit=rejection)
            return best

    def require_path(self, start, goal, world, body=None, *, velocity=None, deadline=None):
        deadline = time.monotonic()+BUDGET_S if deadline is None else deadline
        self.diagnostic = None
        if body is None:
            raise ValueError('mounted manual check requires Go2 pose')
        start, goal = self.arm._q(start), self.arm._q(goal)
        world = collision_frame(world)
        body = collision_frame(body)
        _, points = self.profile.checkpoints(start, goal, velocity)
        points = np.ascontiguousarray(points, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 4 or len(points) > 33
                or not np.isfinite(points).all()):
            raise ValueError('invalid manual arm profile samples')
        # Reversal extrema are explicit knots, so bounds include braking overshoot.
        if (np.any(points < self.arm.bounds[:, 0]-1e-9) or np.any(points > self.arm.bounds[:, 1]+1e-9)):
            raise ValueError('manual braking path exceeds joint limits')
        report = np.zeros(9)
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise ManualBudgetExceeded('manual arm check timed out')
        result = self._kernel(self.links.ctypes.data, len(self.links), self.spheres.ctypes.data,
                              self.pairs.ctypes.data, len(self.pairs), self.boxes.ctypes.data,
                              world.ctypes.data, body.ctypes.data,
                              self.margin, points.ctypes.data, len(points),
                              remaining, report.ctypes.data, self.arm.margin_m)
        if result == 4 or time.monotonic() >= deadline:
            raise ManualBudgetExceeded('manual arm clearance not certified within budget')
        self.diagnostic = dict(state='CLEAR', checks=int(report[0]))
        if result:
            a, b = map(int, report[1:3])
            other = self.arm.names[b] if b >= 0 else ('floor', *BODY_NAMES, 'plate_0', 'plate_1')[-b-1]
            gap, required = report[7:9]*1000
            state = 'OVERLAP' if gap <= 0 else 'MARGIN'
            pair = f'{self.arm.names[a]} / {other}'
            self.diagnostic.update(state=state, pair=pair, gap_mm=float(gap),
                                   reserve_mm=float(gap-required), margin_mm=float(required))
            raise ArmClearanceViolation(f'manual arm path blocked: {state} {pair}', report[3:7])
        return int(report[0])
