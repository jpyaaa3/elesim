"""Arm self-collision plus conservative separation from observed RGB-D surfaces.

This checks modeled spheres and measured surfaces. Unknown/occluded geometry,
GO2, cables and dynamics are not certified; the runtime entrypoint is Sim-only.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from elesim_pilot.vision.partial_cloud import VoxelCloud, reconstruct_view


class ScanCollision:
    def __init__(self, arm, base_world_transform, *, margin_m=.015, reserve_tracking=False):
        self.arm = arm
        self.base = np.array(base_world_transform, dtype=float, copy=True)
        self.margin_m = margin_m
        self.reserve_tracking = bool(reserve_tracking)
        self.cloud = VoxelCloud(voxel_m=.01, max_voxels=50_000)
        self.tree = None
        self._radii = np.concatenate([arm.radii[name] for name in arm.names])
        lipschitz = []
        for name in arm.names:
            bound = np.zeros(4)
            reach = float(np.max(np.linalg.norm(arm.local[name], axis=1)))
            for index in reversed(arm.ancestry[name]):
                joint = arm.joints[index]
                axis = joint['index']
                if axis is not None:
                    bound[axis] += abs(joint['multiplier'])*(1. if joint['kind'] == 'prismatic' else reach)
                reach += float(np.linalg.norm(joint['t'][:3, 3]))
                if joint['kind'] == 'prismatic':
                    reach += float(np.max(np.abs(arm.bounds[axis])))
            lipschitz.extend([bound]*len(arm.radii[name]))
        self._lipschitz = np.array(lipschitz)
        self._tracking_margin = self._lipschitz@np.asarray(arm.uncertainty)

    def __getattr__(self, name):
        return getattr(self.arm, name)

    def _centers(self, q):
        poses = self.arm.link_poses(q)
        local = np.concatenate([self.arm.local[name]@poses[name][:3, :3].T+poses[name][:3, 3]
                                for name in self.arm.names])
        return local@self.base[:3, :3].T+self.base[:3, 3]

    def observe(self, measurement, world_from_camera):
        if getattr(measurement, 'base_world_transform', None) is not None:
            self.base = np.array(measurement.base_world_transform, copy=True)
        sensor = measurement.sensor
        view = reconstruct_view(sensor, np.ones(sensor.depth_raw.shape, bool), world_from_camera,
            max_points=6000)
        centers = self._centers(sensor.encoder_q)
        points = view.points_before
        # Remove the modeled arm from its own depth observations. Chunking
        # bounds temporary memory independently of the scene resolution.
        kept = []
        for start in range(0, len(points), 256):
            block = points[start:start+256]
            gap = np.linalg.norm(block[:, None, :]-centers[None, :, :], axis=2)-self._radii
            kept.append(block[np.all(gap > self.margin_m, axis=1)])
        if kept:
            self.add_observed(np.concatenate(kept))

    def add_observed(self, points):
        self.cloud.add(points)
        fused = self.cloud.points()
        self.tree = cKDTree(fused) if len(fused) else None

    def _gaps(self, q):
        if self.tree is None:
            return np.full(len(self._radii), np.inf)
        return self.tree.query(self._centers(q))[0]-self._radii-self.margin_m-self._tracking_margin

    def configuration_free(self, q):
        if self.reserve_tracking:
            # A realized endpoint may differ from its command by uncertainty.
            # Reserve that displacement so its *next* ordinary certificate
            # still has the existing tracking bound. Path limits stay intact.
            if not self.arm.configuration_free(q,uncertainty_scale=2.):
                return False
        elif not self.arm.configuration_free(q):
            return False
        extra=self._tracking_margin if self.reserve_tracking else 0.
        return bool(np.all(self._gaps(q)>extra))

    def floor_endpoint(self,q,*,refine=False,max_boxes=512,deadline=None,cancelled=lambda:False):
        """Inspect a floor-view endpoint and optionally refine only its self test.

        Observed-surface separation and the complete path certificate remain
        unchanged. The returned diagnostics are local data, not a motion grant.
        """
        scale=2. if self.reserve_tracking else 1.
        gaps=self.arm.pair_clearances(q,uncertainty_scale=scale)
        required=self.arm._scaled_required_gap(scale)
        pair=int(np.argmin(gaps-required))
        self_ok=bool(np.all(gaps>required))
        report=dict(accepted=False,reason='self_margin',self_fast_accepted=self_ok,
                    self_pair=list(self.arm.pairs[pair]),self_gap_m=float(gaps[pair]),
                    self_required_m=float(required[pair]),
                    self_margin_m=float(gaps[pair]-required[pair]),
                    environment_margin_m=None,environment_link=None,
                    environment_point_m=None,refinement=None)
        environment_ok=True
        if self.tree is not None:
            centers=self._centers(q)
            distances,nearest=self.tree.query(centers)
            raw=distances-self._radii
            required_environment=self.margin_m+scale*self._tracking_margin
            margins=raw-required_environment
            sphere=int(np.argmin(margins))
            link=int(np.searchsorted(np.cumsum([len(self.arm.radii[name]) for name in self.arm.names]),
                                     sphere,side='right'))
            environment_ok=bool(np.all(margins>0))
            report.update(environment_margin_m=float(margins[sphere]),
                          environment_gap_m=float(raw[sphere]),
                          environment_required_m=float(required_environment[sphere]),
                          environment_link=self.arm.names[link],
                          environment_point_m=self.tree.data[int(nearest[sphere])].tolist())
        if not environment_ok:
            report['reason']='observed_surface_margin'
            return report
        if not self_ok and refine:
            certificate=self.arm.certify_uncertainty_box(q,uncertainty_scale=scale,max_boxes=max_boxes,
                                                        deadline=deadline,cancelled=cancelled)
            report['refinement']=certificate
            if certificate['accepted']:
                report.update(accepted=True,reason='self_box_certified')
            else:
                report['reason']='self_'+certificate['reason']
            return report
        if self_ok:report.update(accepted=True,reason='fast_admission')
        return report

    def configuration_margins(self,q,*,base_position_error_m=0.,base_angle_error_rad=0.):
        """Expose the same signed admission margins for continuous IK."""
        position=float(base_position_error_m);angle=float(base_angle_error_rad)
        if not np.isfinite([position,angle]).all() or position<0 or not 0<=angle<=np.pi:
            raise ValueError('invalid arm-base uncertainty')
        scale=2. if self.reserve_tracking else 1.
        own=(self.arm.pair_clearances(q,uncertainty_scale=scale)
            -self.arm._scaled_required_gap(scale))
        extra=self._tracking_margin if self.reserve_tracking else 0.
        environment=self._gaps(q)-extra
        if position or angle:
            reach=np.linalg.norm(self._centers(q)-self.base[:3,3],axis=1)
            environment-=position+2*reach*np.sin(angle/2)
        return np.r_[own,environment]

    def certify_segment(self, start, goal, *, max_checks=512, self_max_checks=None,
                        base_drift=None):
        budget = {} if self_max_checks is None else {'max_checks': self_max_checks}
        own = self.arm.certify_segment(start, goal, **budget)
        if not own['accepted']:
            return own
        if self.tree is None:
            return {**own, 'environment_scope': 'not_observed_yet'}
        start, goal = np.array(start), np.array(goal)
        reserve = 0.
        if base_drift is not None:
            position, angle = base_drift
            # Bound the lever arm throughout the segment, including interior bends.
            reach = (np.linalg.norm(self._centers(start)-self.base[:3, 3], axis=1)
                     + self._lipschitz @ np.abs(goal-start))
            reserve = position + 2*reach*np.sin(angle/2)
        left, right = self._gaps(start)-reserve, self._gaps(goal)-reserve
        pending = [(start, goal, left, right)]
        checks = 2
        if min(left.min(), right.min()) <= 0:
            return {'accepted': False, 'reason': 'observed_surface_collision'}
        while pending:
            a, b, ca, cb = pending.pop()
            if np.all(np.minimum(ca, cb)-self._lipschitz@np.abs(b-a)*.5 > 0):
                continue
            if checks >= max_checks:
                return {'accepted': False, 'reason': 'observed_surface_certificate_budget'}
            mid = (a+b)*.5
            cm = self._gaps(mid)-reserve
            checks += 1
            if np.any(cm <= 0):
                return {'accepted': False, 'reason': 'observed_surface_collision_on_path'}
            pending.extend(((a, mid, ca, cm), (mid, b, cm, cb)))
        return {**own, 'environment_scope': 'observed_surfaces_only', 'environment_checks': checks}


def refresh_camera_clearance(motion, collision, measured_base, start, goal):
    """Reuse a bounded clearance certificate, refreshing it at the measured pose."""
    from elesim_pilot.arm_trajectory import arm_base_pose_delta, arm_base_clearance_reserve

    if collision.tree is None:
        return True
    reserve = arm_base_clearance_reserve(reconstruction_only=True)
    previous = motion.get('clearance_base')
    if previous is not None and motion.get('clearance_tree') is collision.tree:
        distance, angle = arm_base_pose_delta(previous, measured_base)
        if distance <= reserve[0] and angle <= reserve[1]:
            return True
    # Keep the planner's world frame immutable while the control tick checks the tail.
    checker = ScanCollision(collision.arm, measured_base, margin_m=collision.margin_m,
                            reserve_tracking=collision.reserve_tracking)
    checker.tree = collision.tree
    if not checker.certify_segment(start, goal, base_drift=reserve)['accepted']:
        return False
    motion.update(clearance_base=np.array(measured_base, copy=True), clearance_tree=checker.tree)
    return True
