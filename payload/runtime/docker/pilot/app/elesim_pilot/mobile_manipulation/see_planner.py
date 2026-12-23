"""SEE camera goals solved jointly over measured planar base and arm coordinates."""
from dataclasses import dataclass, field
from copy import copy, deepcopy
from functools import partial
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.vision.see_planner import SeeViewPlanner
from elesim_pilot.reconstruction.scan_collision import ScanCollision
from .base_executor import CAMERA_PARK_DISTANCE, CAMERA_PARK_YAW, PLANTED_TRIM_DISTANCE, PLANTED_TRIM_YAW
from .base_planner import body_frame, FloorObservationRequired
from .contracts import BaseGoal, angle
from .local_map import transport_footprint
from .see_collision_cache import SearchCollisionCache, array_key
from .see_optics import _camera_errors, _planted_camera_trim


class _IKDeadline(Exception):
    pass


@dataclass
class _IKBudget:
    deadline: float
    limit: int
    calls: int = 0
    exhausted: bool = False
    refined: set = field(default_factory=set)

    def available(self):
        self.exhausted = self.calls >= self.limit or time.monotonic() >= self.deadline
        return not self.exhausted

    def check_time(self):
        if time.monotonic() >= self.deadline:
            self.exhausted = True
            raise _IKDeadline


def _certification_candidates(ranked, current):
    """Budget checks across both fixed and moving views, keeping one score."""
    stationary, moving = [], []
    for row in sorted(ranked, key=lambda item: -item[0]):
        delta = row[1]-current
        if np.linalg.norm(delta[:2]) <= 1e-6 and abs(angle(delta[2])) <= 1e-6:
            stationary.append(row)
        else:
            moving.append(row)
    # Stationary certificates are cheap and should not be crowded out by many
    # unobserved-floor moving candidates; moving and stationary still compete
    # using the same information/travel score once certified.
    fixed_count = min(len(stationary), 8)
    moving_count = min(len(moving), 16-fixed_count)
    fixed_count = min(len(stationary), 16-moving_count)
    return stationary[:fixed_count]+moving[:moving_count]


def _framing_residual(corners, camera, intrinsics):
    """Penalize camera-space excursions beyond the task ROI frustum."""
    fx, fy, cx, cy, width, height = intrinsics
    local = (corners-camera[:3, 3]) @ camera[:3, :3]
    z = local[:, 2:3]
    low = np.array([(4.-cx)/fx, (4.-cy)/fy])
    high = np.array([(width-4.-cx)/fx, (height-4.-cy)/fy])
    outside = np.maximum(z*low-local[:, :2], local[:, :2]-z*high)
    return np.r_[np.maximum(outside, 0.).ravel(), np.maximum(.10-z[:, 0], 0.),
                 np.maximum(z[:, 0]-.80, 0.)]


@dataclass(frozen=True)
class ViewMotion:
    base: BaseGoal
    start_q: np.ndarray
    footprint: np.ndarray
    certificate: dict
    start_arm_base: np.ndarray
    travel_s: float
    reach_m: float = 0.


class _ViewMotionChecks:
    """Estimate travel time and certify arm and chassis motion for one candidate view."""

    def _ideal_timing(self):
        cache = SearchCollisionCache.current(self)
        return self._read_ideal_timing() if cache is None else cache.arm_timing

    def _read_ideal_timing(self):
        profile = getattr(self.ports, '_latest', {}).get('physics_profile') or {}
        if (profile.get('arm_control_mode') != 'ideal' or profile.get('mirroring') is not False
                or not getattr(self.ports, 'can_time_home', None)
                or not self.ports.can_time_home(self.ports.route())):
            return None
        rates = np.asarray(profile.get('command_slew_per_s'), dtype=float)
        dt = profile.get('dt_s')
        if (rates.shape != (4,) or not np.isfinite(rates).all() or not (rates > 0).all()
                or not isinstance(dt,(int,float)) or not .005 <= dt <= .05):
            return None
        return rates, dt

    def _arm_seconds(self, start, goal, phase='coupled'):
        timing = self._ideal_timing()
        if timing is not None and phase != 'coupled':
            rates, dt = timing
            raw = float(np.max(np.abs(goal-start) / rates))
            cruise = max(1, np.ceil((raw if phase == 'home' else max(.1,raw)) / dt)) * dt
            if phase in ('camera', 'home'):
                # Nominal straight segment, before physical stops or detours.
                if phase == 'camera':
                    cruise *= 2.
                return float(np.ceil((cruise + min(.5,cruise))/dt) * dt)
            return float(cruise)
        rates = getattr(getattr(self, 'mobility', None), 'rates', JointApproach.rates)
        if timing is not None:
            rates = np.minimum(rates, timing[0])
        times = np.abs(goal - start) / rates
        # D100 Sim telemetry measured outward slide travel at about 1.7 mm/s.
        # Only the forecast changes. Motor commands retain their configured rates.
        if not getattr(self, 'general_object', False) and goal[0] > start[0]:
            times[0] = max(times[0], (goal[0] - start[0]) / .0017)
        return float(times.max())

    def _minimum_motion_seconds(self, current_base, current_q, base, q, timing):
        s = self.ports.s
        base_s = max(np.linalg.norm(base[:2]-current_base[:2]) / s.base_speed_mps,
                     abs(angle(base[2]-current_base[2])) / s.yaw_speed_radps)
        # A heuristic rate cannot prove a candidate loses. With an unknown
        # actuator profile, allow even zero arm duration in the pruning bound.
        if timing is None:
            return base_s
        rates, _ = timing
        outward = np.max(abs(q-current_q)/rates)
        inward = np.max(abs(q-self.return_q)/rates)
        return max(base_s,outward) + inward

    def motion(self, base_pose, q, snapshot, *, cancelled, direct_only=False, return_via=None):
        cache = SearchCollisionCache.current(self)
        if cache is None:
            return self._certify_motion(base_pose, q, snapshot, cancelled, direct_only, return_via, None)
        if cancelled():
            raise InterruptedError('mobile SEE path cancelled')
        key = cache.route_key(base_pose, q, snapshot, direct_only, return_via)
        if key not in cache.routes:
            result = self._certify_motion(base_pose, q, snapshot, cancelled, direct_only, return_via, cache)
            cache.routes[key] = result, self.last_motion_rejection
        result, self.last_motion_rejection = cache.routes[key]
        return result

    def _walking_envelope(self, checker, start_q, goal_q, snapshot, count, displacement, cache):
        p = self.ports
        body = p._measured_body(snapshot)
        fixed = np.array_equal(start_q, goal_q)
        key = None
        if fixed and cache is not None:
            key = array_key(start_q), array_key(checker.base), array_key(body)
            if key in cache.walking_envelopes:
                return cache.walking_envelopes[key]
        inverse_body = np.linalg.inv(body)
        centers = (checker._centers(start_q) if fixed else
                   np.concatenate([checker._centers(start_q+(goal_q-start_q)*f)
                                   for f in np.linspace(0., 1., count+1)]))
        reach = float(np.max(np.linalg.norm(centers-checker.base[:3,3],axis=1))+checker._radii.max())
        centers = centers @ inverse_body[:3, :3].T + inverse_body[:3, 3]
        # Every shape between adjacent samples lies inside these enlarged
        # spheres, including the existing joint tracking allowance.
        radii = np.tile(checker._radii+checker._tracking_margin+
                        displacement/(2*count), 1 if fixed else count+1)
        footprint = transport_footprint(centers, radii, spacing=p.grid.resolution/2)
        radius = float(np.max(np.linalg.norm(footprint, axis=1)))
        margin = p.s.base_position_tolerance_m+2*radius*np.sin(p.s.base_yaw_tolerance_rad/2)
        # Reserve the body-height and attitude changes observed during
        # D100 gait transitions, measured from the body's rotation centre.
        # The live sweep still uses the actual measured deviation.
        mount_radius = float(np.linalg.norm(p.arm_in_body[:3,3]))
        margin += .025 + 2*(reach+mount_radius)*np.sin(np.deg2rad(6)/2)
        envelope = footprint, reach, margin
        if key is not None:
            cache.walking_envelopes[key] = envelope
        return envelope

    def _certify_motion(self, base_pose, q, snapshot, cancelled, direct_only, return_via, cache):
        """Certify all arm shapes independently of base/arm execution timing.

        Intermediate joint shapes are enclosed by sphere-motion bounds before
        projection to the floor map. A free swept footprint therefore supports
        concurrent, feedback-paced base and arm movement, including either
        actuator finishing first.
        """
        self.last_motion_rejection = None
        p = self.ports
        start_q = snapshot['joint']['q']
        current = snapshot['pose']
        moved = np.linalg.norm(base_pose[:2]-current[:2]) > 1e-6 or abs(angle(base_pose[2]-current[2])) > 1e-6
        if cache is None:
            checker = ScanCollision(p.arm, self.collision_checker.base, reserve_tracking=True)
            checker.cloud, checker.tree = p.collision.cloud, p.collision.tree
        else:
            checker = cache.checker(self.collision_checker.base)
        if direct_only and not checker.arm.configuration_free(q,uncertainty_scale=2.):
            self.last_motion_rejection = 'self_collision_endpoint'
            return None
        budget = {'max_checks':96} if direct_only else {}
        if not moved:
            limit = {'self_max_checks': 96} if direct_only else {}
            if getattr(p, 'reconstruction_only', False):
                from elesim_pilot.arm_trajectory import arm_base_clearance_reserve
                limit['base_drift'] = arm_base_clearance_reserve(reconstruction_only=True)
            certificate = checker.certify_segment(start_q, q, **budget, **limit)
            if not certificate['accepted']:
                self.last_motion_rejection = certificate.get('reason') or 'arm_segment'
                return None
            path = current[None].copy()
            footprint = p.footprint
            base_time = 0.
            reach = 0.
        else:
            own = checker.arm.certify_segment(start_q, q, **budget)
            if not own['accepted']:
                self.last_motion_rejection = own.get('reason') or 'self_collision_segment'
                return None
            delta = abs(np.asarray(q)-start_q)
            displacement = checker._lipschitz @ delta
            count = max(1, int(np.ceil(float(displacement.max())/.01)))
            if count > 128:
                self.last_motion_rejection = 'swept_sample_budget'
                return None
            footprint, reach, margin = self._walking_envelope(
                checker, start_q, q, snapshot, count, displacement, cache)
            for position in (current, base_pose):
                status = p.grid.footprint_status(position, footprint, margin_m=margin)
                if status['blocked_cells']:
                    self.last_motion_rejection = 'blocked_footprint'
                    return None
                if status['unknown_cells']:
                    if p.grid.assume_flat_floor:
                        self.last_motion_rejection = 'unknown_footprint'
                        return None
                    raise FloorObservationRequired(position,footprint=footprint,margin_m=margin)
            try:
                if direct_only:
                    if not p.grid.segment_free(current,base_pose,footprint,margin_m=margin):
                        self.last_motion_rejection = 'blocked_swept_path'
                        return None
                    path = np.stack((current,base_pose))
                else:
                    path = p.grid.path(current, base_pose, footprint, margin_m=margin, max_expansions=512,
                                       cancelled=cancelled)
            except ValueError:
                if p.grid.assume_flat_floor:
                    self.last_motion_rejection = 'flat_floor_path'
                    return None
                difference=base_pose-current;difference[2]=angle(difference[2])
                for fraction in np.linspace(0.,1.,17):
                    position=current+difference*fraction
                    status=p.grid.footprint_status(position,footprint,margin_m=margin)
                    if status['unknown_cells'] and not status['blocked_cells']:
                        raise FloorObservationRequired(position,footprint=footprint,margin_m=margin)
                self.last_motion_rejection = 'no_floor_path'
                return None
            if cancelled():
                raise InterruptedError('mobile SEE path cancelled')
            difference = np.diff(path, axis=0)
            difference[:, 2] = angle(difference[:, 2])
            base_time = float(np.sum(np.maximum(np.linalg.norm(difference[:, :2], axis=1)/p.s.base_speed_mps,
                                               abs(difference[:, 2])/p.s.yaw_speed_radps)))
            floor_scope = ('assumed_flat_floor_with_observed_obstacles'
                           if p.grid.assume_flat_floor else 'observed_swept_floor')
            certificate = {**own, 'environment_scope': floor_scope,
                           'swept_joint_samples': count+1, 'map_revision': p.grid.revision,
                           'swept_margin_m': margin}
        goal_base = body_frame(base_pose, snapshot['base']['pos'][2], snapshot['base']['rpy'][:2]) @ p.arm_in_body
        if cache is None:
            checker.base = goal_base
        else:
            checker = cache.checker(goal_base)
        if not checker.configuration_free(q):
            self.last_motion_rejection = 'collision_at_goal'
            return None
        if not getattr(self,'general_object',False) and not checker.certify_segment(q, self.return_q)['accepted']:
            if (moved or return_via is None or not checker.configuration_free(return_via)
                    or not checker.certify_segment(q, return_via)['accepted']
                    or not checker.certify_segment(return_via, self.return_q)['accepted']):
                self.last_motion_rejection = 'return_segment'
                return None
            certificate = {**certificate, 'return_via': np.asarray(return_via).tolist()}
        arm_time = self._arm_seconds(start_q, q, 'coupled' if moved else 'planted')
        goal = BaseGoal(base_pose, path, q, dict(kind='observation'))
        return ViewMotion(goal, start_q.copy(), footprint, certificate,
                          self.collision_checker.base.copy(), max(base_time, arm_time),reach)


class MobileSeePlanner(_ViewMotionChecks, SeeViewPlanner):
    """A single next-view objective for both stationary and moving-base views.

    The local base box bounds each planning step, not the object's presumed
    location. Only measured surfaces produce SEE proposals or free floor cells.
    """

    def __init__(self, model, ports, mobility, **options):
        options['collision_checker'] = ports.collision
        self.general_object = getattr(ports,'reconstruction_only',False)
        return_q = ports.reconstruction_start_q if self.general_object else ports.model.meta['home']
        if not self.general_object:
            # Keep the entire allowed roll tracking interval above the negative stop.
            # Reserve travel only at the calibrated negative stop, for IK goals.
            bounds = options.get('operating_bounds')
            bounds = np.column_stack((model.lower, model.upper)) if bounds is None else np.array(bounds, dtype=float)
            if bounds[1, 0] < bounds[1, 1]:
                bounds[1, 0] = max(bounds[1, 0], model.lower[1] + JointApproach.tolerance[1])
            options['operating_bounds'] = bounds
        super().__init__(model, fallback=False, return_q=return_q,
                         partial_views=self.general_object, **options)
        # SEE may aim at any measured target frontier when the grasp ROI
        # still fits in the resulting image.
        self.limit_frontiers_to_roi = not ports.grid.assume_flat_floor
        height = ports.s.parked_body_height_m if not self.general_object and ports.grid.assume_flat_floor else None
        self.walk_stance = None if height is None else (height, np.zeros(2))
        self.transport_postures = []
        self.ports, self.mobility = ports, mobility
        self.local_poses = np.linalg.inv(self.collision_checker.base)[None] @ self.poses

    def remember_walk_stance(self, state):
        if self.walk_stance is not None:
            self.walk_stance = (float(state['base']['pos'][2]), np.array(state['base']['rpy'][:2], copy=True))

    def _parked_snapshot(self, pose, state, forecast):
        height, tilt = self.walk_stance if forecast else (state['base']['pos'][2], state['base']['rpy'][:2])
        return dict(state, pose=pose, base=dict(state['base'], pos=np.r_[pose[:2], height],
                                                rpy=np.r_[tilt, pose[2]]))

    def update_base(self, snapshot):
        p = self.ports
        base = p.service._go2_arm_mount.arm_base_world_transform(
            snapshot['base']['pos'], snapshot['base']['rpy'])
        self.model.context['base_world_T'] = base.copy()
        self.collision_checker.base = base.copy()
        self.poses = base[None] @ self.local_poses
        return base

    def camera_at(self, pose, q, snapshot):
        p = self.ports
        base = body_frame(pose, snapshot['base']['pos'][2], snapshot['base']['rpy'][:2]) @ p.arm_in_body
        local = np.linalg.inv(self.collision_checker.base) @ self.model.camera_pose(q)
        return base @ local

    def choose(self, observed_base, current_q, accepted_poses, attempted_q, *, cancelled=lambda: False):
        proposals = self.frontiers(observed_base, cancelled=cancelled)
        if proposals is None:
            return None
        target = None
        if not self.general_object and getattr(self.ports,'planner',None) is not None:
            from .target_track import TargetTrack
            try:
                target = TargetTrack().update(observed_base, stamp=time.monotonic(),
                                              source=getattr(self.ports, 'scan_source', ()))
            except ValueError:
                pass  # The patch may not identify a cylinder yet.
        while True:
            snapshot = self.ports.feedback.snapshot(self.ports.route()[:2])
            self.update_base(snapshot)
            self.grasp_preview = None
            self._pending_preview = None
            if target is not None:
                # IK needs only the capture and body pose. Parking cost is
                # first consumed when the resulting poses are ranked.
                planner = copy(self.ports.planner)
                planner.grid = deepcopy(planner.grid)
                planner._frame_cache = {}
                planner.rows = dict(planner.rows)
                def preview():
                    start = time.monotonic()
                    result = planner.scan_grasp_preview(target, snapshot, cancelled)
                    return result, time.monotonic() - start
                self._pending_preview = self.ports.pool.submit(preview)
            try:
                with SearchCollisionCache.scope(self):
                    choice, missing = self._choose_snapshot(proposals, observed_base, snapshot, accepted_poses, cancelled)
            finally:
                pending, self._pending_preview = self._pending_preview, None
                if pending is not None and not pending.cancel():
                    pending.result()
            if choice is not None:
                return choice
            if missing is None:
                return None
            # Floor recovery preserves this scan's accepted measurements and
            # SEE frontiers. It neither changes the target nor restarts a scan.
            self.mobility.observe_floor(missing, cancelled=cancelled)

    def _choose_snapshot(self, proposals, observed_base, snapshot, accepted_poses, cancelled):
        self.last_search.pop('initial_search', None)
        near_first = getattr(self, 'walk_stance', None) is not None
        search_window = {'step_limit': 2*(CAMERA_PARK_DISTANCE + self.ports.s.base_position_tolerance_m)} if near_first else {}
        alternatives = []
        home_first = not self.general_object and self.ports.grid.assume_flat_floor
        if home_first:
            measured = snapshot['joint']['q']
            at_home = np.all(abs(measured-self.return_q) <= JointApproach.tolerance)
            transport = measured if at_home else self.return_q
            # The walking endpoint keeps this arm shape in every base frame.
            self.last_search['home_walk_self_free'] = bool(
                self.ports.arm.configuration_free(transport, uncertainty_scale=2.))
        home_options = {'alternatives': alternatives} if home_first else {}
        choice, missing = self._choose_mobile(proposals, observed_base, snapshot, accepted_poses,
                                               cancelled=cancelled, **search_window, **home_options)
        refined = self.last_search.get('refined_proposals', [])
        untried = len(refined) < len(proposals)
        remaining = max(0., 5. - self.last_search.get('ik_s', 0.))
        defer_wide_walk = near_first and home_first and not self.last_search['home_walk_self_free']
        stationary_search = None
        wide_walk_used = False
        if (not self.general_object and choice is None and missing is None
                and (near_first or (untried and self.last_search.get('ik_budget_exhausted'))
                     or (self.last_search.get('extent_rejections',0) and (untried or remaining > 0.)))):
            initial = self.last_search.copy()
            # Work on other SEE poses from this observation. Visibility
            # is still scored against the entire upstream frontier cloud.
            if defer_wide_walk:
                # A stationary capture can still be safe. Check it without solving
                # Go2 translations; keep the nearby ranked rows for transport B.
                choice, missing = self._choose_mobile(proposals, observed_base, snapshot, accepted_poses,
                    cancelled=cancelled, keep_extent=True, stationary_only=True, alternatives=[])
                stationary_search = {k:self.last_search[k] for k in
                    ('parked_ik_calls','coupled_ik_calls','ik_s','ranked_views')}
            else:
                choice, missing = self._choose_mobile(proposals, observed_base, snapshot, accepted_poses,
                    cancelled=cancelled, keep_extent=True, ik_seconds=5. if near_first or untried else remaining,
                    skip_indices=frozenset(refined) if untried and not near_first else (), **home_options)
            self.last_search['initial_search'] = initial
        if choice is None and missing is None:
            choice, missing = self._try_transport_alternatives(alternatives)
        if defer_wide_walk and choice is None and missing is None:
            wide_walk_used = True
            wide = []
            choice, missing = self._choose_mobile(proposals, observed_base, snapshot, accepted_poses,
                cancelled=cancelled, keep_extent=True, alternatives=wide)
            alternatives.extend(wide)
            if choice is None and missing is None:
                choice, missing = self._try_transport_alternatives(wide)
        if stationary_search is not None:
            self.last_search['stationary_retry'] = stationary_search
            self.last_search['wide_walk_search_used'] = wide_walk_used
        if home_first:
            self.last_search['home_failed_windows'] = [
                dict(candidates=record['certificate_candidates'], reasons=record['home_rejections'],
                     step_limit_m=record.get('walk_search_limit_m'), seconds=record['certification_s'])
                for _, record in alternatives
            ]
        return choice, missing

    def _try_transport_alternatives(self, alternatives):
        for certify, search_record in alternatives:
            self.last_search = search_record.copy()
            with SearchCollisionCache.scope(self):
                choice, missing = certify(transport_mode='alternate')
            if choice is not None or missing is not None:
                return choice, missing
        return None, None

    def recover_view(self, missed, observed, accepted, *, cancelled):
        self.grasp_preview = None
        snapshot = self.ports.feedback.snapshot(self.ports.route()[:2])
        self.update_base(snapshot)
        proposals = self.frontiers(observed, cancelled=cancelled)
        if proposals is None:
            return None
        original = missed.get('see_proposal')
        if original is not None:
            pose = np.r_[original['camera_xyz'], original['view_vector']]
            proposals = proposals[~np.all(np.isclose(proposals[:, :6], pose, rtol=0., atol=1e-6), axis=1)]
            if not len(proposals):
                return None
        choice, _ = self._choose_mobile(proposals, observed, snapshot, accepted,
                                        cancelled=cancelled, stationary_only=True,
                                        reserve_stationary_room=True, single_candidate=missed.get('parked_rejection') == 'return_segment')
        if choice is not None:
            choice['recovery'] = 'stationary_see_view'
            return choice
        rejection = missed.get('parked_rejection')
        if rejection not in {'nominal_parking_space','no_planted_optical_fit','planted_workspace_used'}:
            return None
        stationary = dict(self.last_search)
        if not self.general_object:
            choice, _ = self._choose_mobile(proposals, observed, snapshot, accepted, cancelled=cancelled,
                                            stationary_only=True, keep_extent=True, framed_stationary=True, reserve_stationary_room=True)
            self.last_search['fast_stationary'] = stationary
            if choice is not None:
                choice['recovery'] = 'stationary_see_view'
                return choice
            stationary = dict(self.last_search)
        planted = None
        if rejection != 'planted_workspace_used':
            choice, _ = self._choose_mobile(proposals, observed, snapshot, accepted,
                                            cancelled=cancelled, planted_only=True, keep_extent=True)
            self.last_search['stationary_recovery'] = stationary
            if choice is not None:
                choice['recovery'] = 'planted_see_view'
                return choice
            planted = dict(self.last_search)
        if rejection != 'no_planted_optical_fit':
            choice, _ = self._choose_mobile(proposals, observed, snapshot, accepted,
                                            cancelled=cancelled, keep_extent=True,
                                            require_step=rejection == 'planted_workspace_used')
            self.last_search['stationary_recovery'] = stationary
            if planted is not None:
                self.last_search['planted_recovery'] = planted
            if choice is not None:
                choice['recovery'] = 'mobile_see_view_after_parking_miss'
        return choice

    def _planted_candidates(self, proposals, snapshot, cancelled, budget):
        """Refine native views near the measured stance with bounded XY and yaw."""
        seeds = []
        positions = self.poses[:, :3, 3]
        axes = self.poses[:, :3, 2]
        for i, proposal in enumerate(proposals):
            budget.check_time()
            delta = positions - proposal[:3]
            xy = np.maximum(np.linalg.norm(delta[:, :2],axis=1) - (PLANTED_TRIM_DISTANCE-.002),0.)
            ray = proposal[3:6] / max(np.linalg.norm(proposal[3:6]),1e-9)
            cost = (delta[:,2]/.01)**2 + (xy/.01)**2
            cost += np.sum(((axes-ray)/(2*np.sin(np.deg2rad(2))))**2,axis=1)
            k = int(cost.argmin())
            seeds.append((cost[k],i,k))
        candidates = []
        def stop():
            budget.check_time()
            return cancelled()
        for _, i, k in sorted(seeds)[:budget.limit]:
            if not budget.available():
                break
            budget.calls += 1
            budget.refined.add(i)
            proposal = dict(camera_xyz=proposals[i,:3],view_vector=proposals[i,3:6])
            try:
                base, q, residual = _planted_camera_trim(self, proposal, snapshot, self.q[k],
                                                          self.operating_bounds, stop)
            except _IKDeadline:
                break
            distance, aim = _camera_errors(residual)
            if max(distance,aim) <= 1.:
                candidates.append((base,q,i,float(.01*distance),
                    float(np.degrees(2*np.arcsin(aim*np.sin(np.deg2rad(2)))))))
        return candidates

    def _parked_candidates(self, proposals, snapshot, cancelled, budget=None, skip_indices=()):
        """Rank all SEE poses by fixed-base FK, then refine the closest fits."""
        current_q = snapshot['joint']['q']
        seeds = []
        for index, prop in enumerate(proposals):
            if index in skip_indices:
                continue
            if cancelled():
                raise InterruptedError('stationary SEE screening cancelled')
            if budget is not None and not budget.available():
                return []
            ray = prop[3:6]/max(np.linalg.norm(prop[3:6]), 1e-9)
            cost = np.sum(((self.poses[:,:3,3]-prop[:3])/.01)**2,axis=1)
            cost += np.sum(((self.poses[:,:3,2]-ray)/np.deg2rad(4))**2,axis=1)
            k = int(cost.argmin())
            seeds.append((cost[k],index,k,ray))
        result = []
        for _,index,k,ray in sorted(seeds,key=lambda item:item[0])[:48]:
            def residual(q):
                if cancelled():
                    raise InterruptedError('stationary SEE alignment cancelled')
                if budget is not None:
                    budget.check_time()
                cam = self.model.camera_pose(q)
                return np.r_[(cam[:3,3]-proposals[index,:3])/.01,
                             (cam[:3,2]-ray)/(2*np.sin(np.deg2rad(2)))]
            for seed in (self.q[k],current_q):
                if budget is not None:
                    if not budget.available():
                        return result
                    budget.refined.add(index)
                    if np.any(np.ptp(self.operating_bounds, axis=1) > 1e-9):
                        budget.calls += 1
                try:
                    q = self._bounded_fit(residual,seed,*self.operating_bounds.T)
                    r = residual(q)
                except _IKDeadline:
                    return result
                distance, aim = np.linalg.norm(r.reshape(2,3),axis=1)
                if max(distance,aim)<=1.:
                    degrees = np.rad2deg(2*np.arcsin(aim*np.sin(np.deg2rad(2))))
                    result.append((snapshot['pose'].copy(),q,index,.01*distance,degrees))
                    break
        return result

    def _reach_candidates(self, proposals, snapshot, cancelled, corners=None, budget=None, skip_indices=(), step_limit=.50):
        """Score every upstream pose against the cached FK samples, allowing planar motion."""
        current = snapshot['pose']
        q0 = snapshot['joint']['q']
        low, high = self.operating_bounds.T
        # This is the IK search window. Every resulting step still requires
        # the measured map, swept footprint and arm collision certificates.
        yaw_limit = np.pi/2
        xyz = self.poses[:,:3,3]
        axis = self.poses[:,:3,2]
        offset = xyz[:,:2]-current[:2]
        azimuth = np.arctan2(axis[:,1],axis[:,0])
        # Rotating the base rotates both the optical axis and camera offset.
        # Match optical azimuth analytically, then solve for the translation.
        # Rank seeds from all sides of the observed surface before refining.
        ranked = []
        for index, proposal in enumerate(proposals):
            if index in skip_indices:
                continue
            if cancelled():
                raise InterruptedError('SEE reach screening cancelled')
            if budget is not None and not budget.available():
                return []
            pos = proposal[:3]
            ray = proposal[3:6]/max(np.linalg.norm(proposal[3:6]),1e-9)
            yaw = np.clip(angle(np.arctan2(ray[1],ray[0])-azimuth),-yaw_limit,yaw_limit)
            c,s = np.cos(yaw),np.sin(yaw)
            dx = pos[0]-current[0]-c*offset[:,0]+s*offset[:,1]
            dy = pos[1]-current[1]-s*offset[:,0]-c*offset[:,1]
            cost = ((xyz[:,2]-pos[2])/.01)**2
            cost += ((c*axis[:,0]-s*axis[:,1]-ray[0])**2+
                     (s*axis[:,0]+c*axis[:,1]-ray[1])**2+(axis[:,2]-ray[2])**2)/np.deg2rad(4)**2
            cost += (np.maximum(abs(dx)-step_limit,0)**2+np.maximum(abs(dy)-step_limit,0)**2)/.01**2
            cost += (dx*dx+dy*dy)/step_limit**2+(yaw/yaw_limit)**2
            # Avoid advancing the body into the observed frontier while the
            # camera is reaching it. This orders seeds; admission is geometric.
            gap = np.hypot(current[0]+dx-proposal[6],current[1]+dy-proposal[7])
            cost += (np.maximum(0.,.90-gap)/.08)**2
            k = int(cost.argmin())
            priority = cost[k]
            if corners is not None:
                rotation = np.array([[c[k], -s[k], 0], [s[k], c[k], 0], [0, 0, 1]])
                approximate = self.poses[k].copy()
                approximate[:3, :3] = rotation @ approximate[:3, :3]
                approximate[:3, 3] = pos
                excess = _framing_residual(corners, approximate, self.intrinsics)
                priority += np.sum((excess/.01)**2)
            ranked.append((priority,index,k,yaw[k],ray))
        candidates = []
        for _,index,k,yaw,ray in sorted(ranked,key=lambda r:r[0])[:48]:
            desired = proposals[index,:3]
            def evaluate(v):
                base = current.copy()
                base[2] += v[-1]
                cam = self.camera_at(base,v[:4],snapshot)
                shift = np.clip(desired[:2]-cam[:2,3],-step_limit,step_limit)
                cam[:2,3] += shift
                base[:2] += shift
                return cam,base
            def residual(v):
                if cancelled():
                    raise InterruptedError('SEE reach refinement cancelled')
                if budget is not None:
                    budget.check_time()
                cam,base = evaluate(v)
                fit = np.r_[(cam[:3,3]-desired)/.01,(cam[:3,2]-ray)/np.deg2rad(4),
                             .25*(base[:2]-current[:2])/step_limit,.25*v[-1]/yaw_limit,
                             .1*(v[:4]-self.q[k])/np.maximum(high-low,1e-6),
                             max(0.,.90-np.linalg.norm(base[:2]-proposals[index,6:8]))/.12]
                if corners is not None:
                    fit = np.r_[fit, _framing_residual(corners, cam, self.intrinsics)/.01]
                return fit
            for start in (np.r_[self.q[k],yaw],np.r_[q0,0.]):
                if budget is not None:
                    if not budget.available():
                        return candidates
                    budget.refined.add(index)
                    budget.calls += 1
                try:
                    v = self._bounded_fit(residual,start,np.r_[low,-yaw_limit],np.r_[high,yaw_limit])
                except _IKDeadline:
                    return candidates
                cam,base = evaluate(v)
                distance = float(np.linalg.norm(cam[:3,3]-desired))
                error = float(np.degrees(np.arccos(np.clip(cam[:3,2]@ray,-1.,1.))))
                if distance<=.01 and error<=4.:
                    candidates.append((base,v[:4],index,distance,error))
        return candidates

    @staticmethod
    def _bounded_fit(residual,start,low,high):
        v = np.clip(start,low,high)
        active = high-low>1e-9
        def unpack(x):
            full = v.copy()
            full[active] = x
            return full
        if not active.any():
            return v
        result = least_squares(lambda x: residual(unpack(x)),v[active],
                               bounds=(low[active],high[active]),max_nfev=40)
        return unpack(result.x)

    def set_transport_postures(self, measured):
        self.transport_postures = [np.asarray(q, float).copy() for q in measured]

    def _transport_seeds(self,snapshot,cancelled):
        """Find compact poses reachable in place from this measured posture."""
        current = snapshot['joint']['q']
        body = self.ports._measured_body(snapshot)
        cache = SearchCollisionCache.current(self)
        arm = cache.checker(self.collision_checker.base) if cache is not None else self.collision_checker
        ranked = []
        # Use the same FK sampling as the view solver. A compact wrist alone
        # can hide a protruding elbow, so measure the entire sphere envelope.
        for q in self.q[::4]:
            if cancelled():
                raise InterruptedError('transport posture search cancelled')
            centers = (arm._centers(q)-body[:3,3]) @ body[:3,:3]
            radius = np.max(np.linalg.norm(centers[:,:2],axis=1)+arm._radii)
            ranked.append((radius,q))
        seeds = []
        ordered = [q for _, q in sorted(ranked, key=lambda item:item[0])]
        batch = getattr(self.ports, 'see_segments', None) if cache is not None else None
        stats = dict(batches=0, segments=0, admitted=0, rejected=0, boundary_checks=0,
                     budget_rejections=0, roundtrip_s=0.)
        if batch is not None:
            self.last_search['transport_batch'] = stats
        for first in range(0, len(ordered), 16):
            block = ordered[first:first+16]
            if batch is not None:
                starts, goals = [current]*len(block), list(block)
                if not self.general_object:
                    starts += block
                    goals += [self.return_q]*len(block)
                started = time.monotonic()
                try:
                    reply = batch(starts, goals, arm.arm)
                except (OSError, ValueError, RuntimeError) as exc:
                    stats['fallback'] = str(exc)
                    reply = None
                stats['roundtrip_s'] += time.monotonic()-started
                if reply is None:
                    batch = None
                else:
                    certificates, edges, budget = reply
                    for left, right, certificate in zip(starts, goals, certificates):
                        cache.remember_segment(left, right, certificate)
                    stats['batches'] += 1
                    stats['segments'] += len(certificates)
                    stats['admitted'] += sum(c['accepted'] for c in certificates)
                    stats['rejected'] += sum(not c['accepted'] for c in certificates)
                    stats['boundary_checks'] += edges
                    stats['budget_rejections'] += int(budget)
            for q in block:
                if cancelled():
                    raise InterruptedError('transport posture search cancelled')
                if any(np.max(np.abs(q-old))<.25 for old in seeds):
                    continue
                if self.motion(snapshot['pose'],q,snapshot,cancelled=cancelled) is not None:
                    seeds.append(q)
                    if len(seeds)==3:
                        return seeds
        return seeds

    def _via_capture_posture(self, base, q, snapshot, cancelled, **walk_options):
        # Even on the first capture we can prepare part or all of the final
        # arm motion in place before walking. All three legs are certified.
        start = snapshot['joint']['q']
        neutral = self.operating_bounds.mean(axis=1)
        postures = [*reversed(self.transport_postures), *getattr(self,'compact_postures',()),
                    (start+neutral)/2, (start+q)/2, q]
        for transport in postures:
            if cancelled():
                raise InterruptedError('capture posture search cancelled')
            if np.all(abs(transport-snapshot['joint']['q']) <= JointApproach.tolerance):
                continue
            prepare = self.motion(snapshot['pose'], transport, snapshot, cancelled=cancelled)
            if prepare is None:
                continue
            folded = dict(snapshot, joint=dict(snapshot['joint'], q=transport))
            stages = self._walk_then_arm(base, q, folded, cancelled, **walk_options)
            if stages is not None:
                walk, align_s = stages
                return walk, prepare.travel_s + align_s, transport.copy()
        return None

    def nominal_parking_space(self, walk, snapshot):
        """Check space for the final gait-to-stand transition at this camera stop."""
        goal = walk.base.pose
        if len(walk.base.path) == 1:
            return True
        if walk.base.report.get('planted_only'):
            # This motion explicitly prohibits starting a gait.
            return True
        settings = self.ports.s
        # The ordinary swept certificate already reserves the configured XY/yaw
        # tolerance and body sway. Extend only the endpoint to the coarse
        # parking envelope. Rotating the actual footprint retains its shape.
        margin = walk.certificate['swept_margin_m'] + max(
            0., CAMERA_PARK_DISTANCE - settings.base_position_tolerance_m)
        yaw = max(0., CAMERA_PARK_YAW - settings.base_yaw_tolerance_rad)
        yaw_delta = np.array([0., 0., yaw])
        grid = self.ports.grid
        failed = grid.first_unsafe_pose(goal-yaw_delta, goal+yaw_delta, walk.footprint, margin_m=margin)
        result = dict(admitted=failed is None, margin_m=margin, yaw_range_rad=yaw)
        if failed is not None:
            cells = grid.footprint_status(failed, walk.footprint, margin_m=margin)
            self.last_motion_rejection = ('blocked_parking_space' if cells['blocked_cells']
                                          else 'unknown_parking_space')
            result.update(pose=failed.tolist(), reason=self.last_motion_rejection, **cells)
        walk.certificate['parking_space'] = result
        return failed is None

    def _walk_then_arm(self,base,q,snapshot,cancelled, *, forecast=False):
        walk = self.motion(base,snapshot['joint']['q'],snapshot,cancelled=cancelled)
        if walk is None or len(walk.base.path)<2:
            return None
        if forecast and not self.nominal_parking_space(walk, snapshot):
            return None
        parked = self._parked_snapshot(base, snapshot, forecast)
        try:
            self.update_base(parked)
            arm = self.motion(base,q,parked,cancelled=cancelled)
        finally:
            self.update_base(snapshot)
        if arm is not None:
            return walk,arm.travel_s
        return None

    def _choose_mobile(self, proposals, observed, snapshot, accepted, *, cancelled, keep_extent=False, stationary_only=False, planted_only=False, framed_stationary=False, reserve_stationary_room=False, require_step=False, ik_seconds=5., single_candidate=False, skip_indices=(), step_limit=.50, alternatives=None):
        with SearchCollisionCache.scope(self):
            return self._search_mobile(proposals, observed, snapshot, accepted, cancelled=cancelled,
                keep_extent=keep_extent, stationary_only=stationary_only, planted_only=planted_only,
                framed_stationary=framed_stationary, reserve_stationary_room=reserve_stationary_room, require_step=require_step, ik_seconds=ik_seconds,
                single_candidate=single_candidate, skip_indices=skip_indices, step_limit=step_limit, alternatives=alternatives)

    def _search_mobile(self, proposals, observed, snapshot, accepted, *, cancelled, keep_extent=False, stationary_only=False, planted_only=False, framed_stationary=False, reserve_stationary_room=False, require_step=False, ik_seconds=5., single_candidate=False, skip_indices=(), step_limit=.50, alternatives=None):
        p = self.ports
        current, current_q = snapshot['pose'], snapshot['joint']['q']
        lower, upper = self.operating_bounds.T
        center = np.mean(np.percentile(observed, [5, 95], axis=0), axis=0)
        corners = self._extent_corners(observed) if keep_extent else None
        blockers = np.concatenate([observed, p.collision.cloud.points()])
        tree = cKDTree(blockers)
        seen = np.array([pose[:3, 3]-center for pose in accepted])
        seen /= np.maximum(np.linalg.norm(seen, axis=1)[:, None], 1e-9)
        nearest = np.argsort(np.linalg.norm(proposals[:, :3]-self.model.camera_pose(current_q)[:3, 3], axis=1))
        # Both Sim tasks can use the coupled transport search in the bounded
        # flat-floor map. Task-specific framing and return checks apply below.
        wide_search = self.general_object or p.grid.assume_flat_floor
        forecast = getattr(self, 'walk_stance', None) is not None and not (stationary_only or planted_only)
        arrival = self._parked_snapshot(current, snapshot, True) if forecast else snapshot
        candidates = []
        order = [index for index in nearest if index not in skip_indices][:16]
        started = time.monotonic()
        parked_budget = _IKBudget(started + (ik_seconds if stationary_only else .25 * ik_seconds), 48 if stationary_only else 24)
        moving_budget = _IKBudget(started + ik_seconds, 64)
        if framed_stationary:
            from .see_stationary import framed_stationary_candidates
            candidates, metrics = framed_stationary_candidates(self,proposals,snapshot,observed,cancelled,
                                                              seconds=ik_seconds, fit_limit=.8 if reserve_stationary_room else 1.)
            self.last_search['framed_stationary_fit'] = metrics
            parked_budget.calls = metrics['ik_calls']
            parked_budget.refined.update(metrics['refined_proposals'])
            parked_budget.exhausted = metrics['ik_budget_exhausted']
            order = []
        elif planted_only:
            moving_budget.limit = 32
            try:
                candidates = self._planted_candidates(proposals,snapshot,cancelled,moving_budget)
            except _IKDeadline:
                candidates = []
            order = []
        elif wide_search and ik_seconds <= 0.:
            order = []
        elif wide_search:
            if not require_step:
                candidates = self._parked_candidates(proposals,snapshot,cancelled,parked_budget,skip_indices)
            if not stationary_only:
                if forecast:
                    self.update_base(arrival)
                try:
                    options = {'step_limit': step_limit} if forecast else {}
                    candidates.extend(self._reach_candidates(proposals,arrival,cancelled,corners,moving_budget,skip_indices,**options))
                finally:
                    if forecast:
                        self.update_base(snapshot)
            order = []
        evaluations = 0
        narrow_calls = 0
        for index in order:
            if cancelled():
                raise InterruptedError('mobile SEE IK cancelled')
            if time.monotonic() >= moving_budget.deadline:
                break
            desired, view_vector, _ = np.split(proposals[index], 3)
            length = np.linalg.norm(view_vector)
            if length < 1e-9:
                continue
            aim_direction = view_vector/length
            seed_cost = np.linalg.norm(self.poses[:, :3, 3]-desired, axis=1)
            for seed in (current_q, self.q[np.argmin(seed_cost)]):
                # Fixed-base and coupled solutions compete on the same SEE
                # score, with no separate observation-position stage.
                for moving in ((False,) if stationary_only else (False, True)):
                    start = np.r_[np.zeros(3), np.clip(seed, lower, upper)]
                    low = np.r_[[-.25, -.25, -np.pi/6], lower]
                    high = np.r_[[.25, .25, np.pi/6], upper]
                    active = high-low > 1e-9
                    if not moving:
                        active[:3] = False
                    def unpack(value):
                        full = start.copy()
                        full[active] = value
                        return current+full[:3], full[3:]
                    def residual(value):
                        nonlocal evaluations
                        if cancelled():
                            raise InterruptedError('mobile SEE IK cancelled')
                        moving_budget.check_time()
                        evaluations += 1
                        if evaluations % 16 == 0:
                            time.sleep(.001)
                        base_pose, q = unpack(value)
                        camera = self.camera_at(base_pose, q, snapshot)
                        aim = np.r_[(camera[:3, 3]-desired)/.15,
                                    2*(camera[:3, 2]-aim_direction), .08*(base_pose-current)]
                        if corners is None:
                            return aim
                        return np.r_[aim, 12.*_framing_residual(corners, camera, self.intrinsics)]
                    value = start[active]
                    if active.any():
                        if time.monotonic() >= moving_budget.deadline:
                            break
                        narrow_calls += 1
                        moving_budget.refined.add(int(index))
                        try:
                            value = least_squares(residual, value,
                                bounds=(low[active], high[active]), max_nfev=24).x
                        except _IKDeadline:
                            break
                    base_pose, q = unpack(value)
                    pose = self.camera_at(base_pose, q, snapshot)
                    position_error = float(np.linalg.norm(pose[:3,3]-desired))
                    aim_error = float(np.rad2deg(np.arccos(np.clip(pose[:3,2] @ aim_direction, -1., 1.))))
                    if position_error > .01 or aim_error > 4.:
                        continue
                    candidates.append((base_pose, q, index, position_error, aim_error))
        self.last_search.update(ik_s=time.monotonic()-started,
                                ik_calls=parked_budget.calls+moving_budget.calls+narrow_calls,
                                parked_ik_calls=parked_budget.calls, coupled_ik_calls=moving_budget.calls,
                                narrow_ik_calls=narrow_calls,
                                ik_budget_exhausted=parked_budget.exhausted or moving_budget.exhausted,
                                refined_proposals=sorted(parked_budget.refined | moving_budget.refined))
        self.last_search.update(mobile_candidates=len(candidates), unknown_floor=0,
                                rejected_views=0, rejected_paths=0, extent_rejections=0,
                                novelty_rejections=0, frontier_rejections=0,
                                extent_in_objective=keep_extent, stationary_room_rejections=0)
        self.last_search.pop('certificate_budget_exhausted', None)
        ranking_start = time.monotonic()
        ranked = []
        seen_solutions = set()
        for base_pose, q, index, position_error, aim_error in candidates:
            if cancelled():
                raise InterruptedError('mobile SEE ranking cancelled')
            # A stationary recovery has no subsequent planted correction. Reserve
            # the same optical headroom as a staged arrival before committing.
            if reserve_stationary_room and (position_error > .008 or
                    np.sin(np.deg2rad(aim_error / 2)) > .8 * np.sin(np.deg2rad(2))):
                self.last_search['stationary_room_rejections'] += 1
                continue
            if (require_step and np.linalg.norm(base_pose[:2]-current[:2])<=PLANTED_TRIM_DISTANCE
                    and abs(angle(base_pose[2]-current[2]))<=PLANTED_TRIM_YAW):
                continue
            walking = np.max(np.abs(base_pose-current)) > 1e-6
            pose = self.camera_at(base_pose, q, arrival if walking else snapshot)
            key = (int(index), tuple(base_pose.round(6)), tuple(q.round(6)))
            if key in seen_solutions:
                continue
            seen_solutions.add(key)
            direction = pose[:3, 3]-center
            direction /= max(np.linalg.norm(direction), 1e-9)
            novelty = np.degrees(np.arccos(np.clip(seen @ direction, -1., 1.))).min()
            fresh_aim = self.general_object and all(pose[:3,2]@old[:3,2]<np.cos(np.deg2rad(7))
                                                    for old in accepted)
            # A wide SEE baseline can still see the same measured surface.
            # Use line-of-sight overlap to screen it. The scan map separately
            # registers the actual capture before it can count toward handoff.
            overlap_ok = False
            if wide_search and not self.general_object and novelty > 42.:
                sample = observed[np.linspace(0, len(observed)-1, min(96, len(observed)), dtype=int)]
                overlap_ok = self._visible(sample, pose, tree, cancelled=cancelled).mean() >= .2
            if not (fresh_aim or overlap_ok or 8. <= novelty <= (180. if self.general_object else 42.)):
                self.last_search['novelty_rejections'] += 1
                self.last_search['rejected_views'] += 1
                continue
            framed = (self._contains_overlap(observed,pose) if self.general_object
                      else self._contains_extent(observed,pose))
            if not framed:
                self.last_search['extent_rejections'] += 1
                self.last_search['rejected_views'] += 1
                continue
            if any(np.linalg.norm(pose[:3, 3]-old[:3, 3])<.01 and
                   pose[:3, 2] @ old[:3, 2] > np.cos(np.deg2rad(4)) for old in self.mobility.attempted):
                continue
            visible = self._visible(proposals[:, 6:9], pose, tree, normals=proposals[:, 3:6],
                                    cancelled=cancelled)
            count = int(visible.sum())
            if not visible[index]:
                self.last_search['frontier_rejections'] += 1
                continue
            arm_time = self._arm_seconds(current_q, q, 'coupled' if walking else 'camera')
            base_time = max(np.linalg.norm(base_pose[:2]-current[:2])/p.s.base_speed_mps,
                            abs(angle(base_pose[2]-current[2]))/p.s.yaw_speed_radps)
            back_time = self._arm_seconds(q, self.return_q, 'home')
            score = count/(1.+max(arm_time, base_time)+back_time+p.s.settle_s)
            ranked.append((score, base_pose, q, pose, count, back_time, index, position_error, aim_error))
        # Expensive swept geometry is bounded; within either motion category,
        # candidates are score ordered and cannot beat a better certified bound.
        self.last_search['ranked_views'] = len(ranked)
        self.last_search['ranking_s'] = time.monotonic() - ranking_start
        certify = partial(self._certify_ranked, ranked, proposals, snapshot, cancelled,
                          wide_search=wide_search, stationary_only=stationary_only, planted_only=planted_only,
                          single_candidate=single_candidate, forecast=forecast, step_limit=step_limit)
        if alternatives is None:
            return certify(transport_mode='standard')
        choice, missing = certify(transport_mode='home')
        if ranked and choice is None and missing is None:
            alternatives.append((certify, self.last_search.copy()))
        return choice, missing

    def _certify_ranked(self, ranked, proposals, snapshot, cancelled, *, wide_search, stationary_only,
                        planted_only, single_candidate, forecast, step_limit, transport_mode):
        p = self.ports
        current, current_q = snapshot['pose'], snapshot['joint']['q']
        best = missing = None
        self.last_search['transport_search'] = transport_mode
        if transport_mode == 'home':
            self.last_search['home_rejections'] = {}
        preparation_start = time.monotonic()
        if transport_mode != 'home' and wide_search and ranked and not stationary_only and not planted_only:
            self.compact_postures = self._transport_seeds(snapshot,cancelled)
        ordered = _certification_candidates(ranked,current)
        if wide_search:
            # Nearby SEE frontiers often induce the same parking maneuver.
            # Try different base/arm branches before spending the remaining
            # budget on closely neighboring configurations.
            first, later, visited = [], [], set()
            for entry in sorted(ranked,key=lambda row:-row[0]):
                key = tuple(np.rint(np.r_[entry[1]-current,entry[2]]/
                                     [.06,.06,.15,.04,.30,.16,.16]).astype(int))
                (later if key in visited else first).append(entry)
                visited.add(key)
            ordered = first+later
        if single_candidate:
            ordered = sorted(ranked, key=lambda entry: -entry[0])[:1]
        if getattr(self, '_pending_preview', None) is not None:
            pending, self._pending_preview = self._pending_preview, None
            wait = time.monotonic()
            self.grasp_preview, elapsed = pending.result()
            self.last_search.update(grasp_preview_s=elapsed, grasp_preview_wait_s=time.monotonic()-wait,
                                    grasp_preview_goals=0 if self.grasp_preview is None else len(self.grasp_preview.poses))
        certified_at = time.monotonic()
        self.last_search['certificate_preparation_s'] = certified_at - preparation_start
        self.last_search['certificate_candidates'] = 0
        certified = []
        preview = getattr(self, 'grasp_preview', None)
        attempted_entries = set()
        timing = self._ideal_timing()
        self.last_search['arm_time_profile'] = 'planted_ideal' if timing is not None else 'fallback'
        self.last_search['score_bound_skips'] = 0
        minimum = {id(e): self._minimum_motion_seconds(current,current_q,e[1],e[2],timing)
                   for e in ordered}
        class OptionalCertificateExpired(Exception):
            pass

        def certification_order():
            for entry in ordered:
                if (transport_mode != 'home' or best is not None) and time.monotonic()-certified_at > (35. if wide_search and best is None else 5.):
                    self.last_search['certificate_budget_exhausted'] = True
                    break
                upper = entry[4] / (1. + minimum[id(entry)] + p.s.settle_s)
                if best is None or upper > best['score']:
                    attempted_entries.add(id(entry))
                    yield entry, (certified_at + 5. if best is not None else None)
                else:
                    self.last_search['score_bound_skips'] += 1
            if preview is None or best is None or single_candidate:
                return
            # The original upper bound excludes parking. Give cheaper remaining
            # routes a bounded chance without displacing the original winner.
            def lower_bound(entry):
                return minimum[id(entry)] + preview.nearest(entry[1])[0]
            cutoff = best['travel_s'] + best['return_s'] + preview.nearest(best['base_pose'])[0]
            remaining = [entry for entry in ordered if id(entry) not in attempted_entries
                         and entry[4] >= best['visible_frontiers'] and minimum[id(entry)] < cutoff]
            self.last_search['extra_total_cost_checks'] = 0
            extra_started = time.monotonic()
            for entry in sorted(remaining,key=lower_bound)[:2]:
                if time.monotonic()-extra_started > 5.:
                    break
                self.last_search['extra_total_cost_checks'] += 1
                yield entry, extra_started + 5.

        home_preparation_checked = False
        home_preparation = None
        def candidate_cancelled():
            if cancelled():
                return True
            if optional_deadline is not None and time.monotonic() >= optional_deadline:
                raise OptionalCertificateExpired
            return False

        for entry, optional_deadline in certification_order():
            upper_score, base_pose, q, pose, count, back_time, index, position_error, aim_error = entry
            if cancelled():
                raise InterruptedError('mobile SEE certification cancelled')
            self.last_search['certificate_candidates'] += 1
            try:
                walking = np.max(np.abs(base_pose-current)) > 1e-6
                if transport_mode == 'home' and walking and not self.last_search['home_walk_self_free']:
                    reasons = self.last_search['home_rejections']
                    reasons['home_walk_self_margin'] = reasons.get('home_walk_self_margin', 0) + 1
                    self.last_search['rejected_paths'] += 1
                    continue
                if wide_search and not self.ports.arm.configuration_free(q,uncertainty_scale=2.):
                    self.last_search['unsafe_endpoints'] += 1
                    continue
                options = {'return_via': current_q} if single_candidate else {}
                walked_forecast = forecast and np.max(np.abs(base_pose-current)) > 1e-6
                walk_options = {'forecast': True} if walked_forecast else {}
                staged_walk = walked_forecast or (transport_mode != 'standard' and walking)
                motion = None if planted_only or staged_walk else self.motion(base_pose, q, snapshot, cancelled=candidate_cancelled, **options)
                transport_q = None
                sequential = False
                arm_seconds = 0.
                if motion is None and wide_search and not stationary_only:
                    walk_start = snapshot
                    prepare = None
                    if transport_mode == 'home' and np.any(abs(current_q-self.return_q) > JointApproach.tolerance):
                        if not home_preparation_checked:
                            home_preparation = self.motion(current, self.return_q, snapshot, cancelled=candidate_cancelled)
                            home_preparation_checked = True
                        prepare = home_preparation
                        if prepare is None:
                            self.last_search['rejected_paths'] += 1
                            continue
                        walk_start = dict(snapshot, joint=dict(snapshot['joint'], q=self.return_q))
                    at_home = np.all(abs(current_q-self.return_q) <= JointApproach.tolerance) if transport_mode == 'alternate' else False
                    # The Home pass already tried the measured posture when it was at Home.
                    stages = (None if at_home else
                              self._walk_then_arm(base_pose,q,walk_start,candidate_cancelled,**walk_options))
                    if stages is not None and (not planted_only or len(stages[0].base.path)==2):
                        motion,arm_seconds = stages
                        if prepare is not None:
                            arm_seconds += prepare.travel_s
                            transport_q = self.return_q.copy()
                        sequential = True
                        if planted_only:
                            motion.base.report['planted_only'] = True
                    elif not planted_only and transport_mode != 'home':
                        via = self._via_capture_posture(base_pose,q,snapshot,candidate_cancelled,**walk_options)
                        if via is not None:
                            motion,arm_seconds,transport_q = via
                            sequential = True
            except OptionalCertificateExpired:
                self.last_search['certificate_budget_exhausted'] = True
                continue
            except FloorObservationRequired as request:
                self.last_search['unknown_floor'] += 1
                if missing is None:
                    missing = request
                continue
            if motion is None:
                self.last_search['rejected_paths'] += 1
                if transport_mode == 'home':
                    reasons = self.last_search['home_rejections']
                    reason = self.last_motion_rejection or 'uncertified'
                    reasons[reason] = reasons.get(reason, 0) + 1
                if stationary_only:
                    reasons = self.last_search.setdefault('stationary_path_rejections', {})
                    reason = self.last_motion_rejection or 'uncertified'
                    reasons[reason] = reasons.get(reason, 0) + 1
                continue
            travel = motion.travel_s + arm_seconds
            if timing is not None and (not walking or (sequential and transport_q is None)):
                # A camera move without an explicit transport posture uses
                # the shaped stationary executor, including after a walk.
                travel = self._arm_seconds(current_q, q, 'camera')
                if walking:
                    travel += motion.travel_s
            via = motion.certificate.get('return_via')
            if via is not None:
                back_time = self._arm_seconds(q,np.asarray(via),'planted') + self._arm_seconds(
                    np.asarray(via),self.return_q,'planted')
            score = count/(1.+travel+back_time+p.s.settle_s)
            candidate = dict(proposal_index=int(index), q=q.copy(), base_pose=base_pose.copy(), pose=pose,
                            motion=motion, path_certificate=motion.certificate, score=score,
                            expected_visibility_gain=count/len(proposals), visible_frontiers=count,
                            transport_q=transport_q, walk_then_arm=sequential, travel_s=travel, return_s=back_time, policy='see',
                            planted_only=planted_only,
                            see_proposal=dict(camera_xyz=proposals[index,:3].tolist(),
                                view_vector=proposals[index,3:6].tolist(), frontier_xyz=proposals[index,6:9].tolist(),
                                position_error_m=position_error,
                                aim_error_deg=aim_error))
            time.sleep(.001)
            certified.append(candidate)
            if best is None or score > best['score']:
                best = candidate
        if best is not None and preview is not None:
            # Preserve the coverage of the original winner among admitted views.
            eligible = [c for c in certified if c['visible_frontiers'] >= best['visible_frontiers']]
            costs = []
            for candidate in certified:
                parking, parking_pose = preview.nearest(candidate['base_pose'])
                candidate['parking_s'] = parking
                candidate['total_motion_s'] = candidate['travel_s'] + candidate['return_s'] + parking
                costs.append(dict(proposal_index=candidate['proposal_index'], camera_q=candidate['q'].tolist(),
                    camera_base_pose=candidate['base_pose'].tolist(), preview_grasp_pose=parking_pose.tolist(),
                    transport_q=(candidate['transport_q'].tolist() if candidate['transport_q'] is not None else None),
                    visible_frontiers=candidate['visible_frontiers'], travel_s=candidate['travel_s'],
                    return_s=candidate['return_s'], projected_grasp_travel_s=parking,
                    projected_total_motion_s=candidate['total_motion_s']))
            best = min(eligible, key=lambda c: (c['total_motion_s'], -c['visible_frontiers']))
            self.last_search.update(certified_costs=costs,
                                    selected_cost_index=next(i for i,c in enumerate(certified) if c is best),
                                    projected_grasp_travel_s=best['parking_s'],
                                    projected_total_motion_s=best['total_motion_s'],
                                    eligible_certified_views=len(eligible))
        self.last_search['certification_s'] = time.monotonic() - certified_at
        self.last_search['reason'] = 'selected' if best else 'needs_floor' if missing is not None else 'no_mobile_view'
        if forecast:
            self.last_search.update(walk_height_m=float(self.walk_stance[0]), walk_search_limit_m=step_limit)
        if best is not None:
            self.last_search['walk_then_arm'] = best['walk_then_arm']
            if best['transport_q'] is not None:
                self.last_search['transport_q'] = best['transport_q'].tolist()
            self.last_search.update(selected_score=best['score'], travel_s=best['travel_s'],
                                    return_s=best['return_s'], visible_frontiers=best['visible_frontiers'])
            self.last_search['selected_proposal'] = best['see_proposal']
            self.last_search['selected_base_pose'] = best['base_pose'].tolist()
        return best, missing
