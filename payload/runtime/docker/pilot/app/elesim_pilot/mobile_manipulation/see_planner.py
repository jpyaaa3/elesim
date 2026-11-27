"""SEE camera goals solved jointly over measured planar base and arm coordinates."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from elesim_pilot.robot.arm.approach import JointApproach
from elesim_pilot.vision.see_planner import SeeViewPlanner
from elesim_pilot.reconstruction.scan_collision import ScanCollision
from .base_planner import body_frame, FloorObservationRequired
from .contracts import BaseGoal, angle
from .local_map import transport_footprint


class _IKDeadline(Exception):
    pass


@dataclass
class _IKBudget:
    deadline: float
    limit: int
    calls: int = 0
    exhausted: bool = False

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


class MobileSeePlanner(SeeViewPlanner):
    """A single next-view objective for both stationary and moving-base views.

    The local base box bounds each planning step, not the object's presumed
    location. Only measured surfaces produce SEE proposals or free floor cells.
    """

    def __init__(self, model, ports, mobility, **options):
        options['collision_checker'] = ports.collision
        self.general_object = getattr(ports,'reconstruction_only',False)
        return_q = ports.reconstruction_start_q if self.general_object else ports.model.meta['home']
        if not self.general_object:
            # D100 settled roll undershot its command by up to 0.067 degrees.
            # Reserve travel only at the calibrated negative stop, for IK goals.
            bounds = options.get('operating_bounds')
            bounds = np.column_stack((model.lower, model.upper)) if bounds is None else np.array(bounds, dtype=float)
            if bounds[1, 0] < bounds[1, 1]:
                bounds[1, 0] = max(bounds[1, 0], model.lower[1] + np.deg2rad(.15))
            options['operating_bounds'] = bounds
        super().__init__(model, fallback=False, return_q=return_q,
                         partial_views=self.general_object, **options)
        # SEE may aim at any measured target frontier when the grasp ROI
        # still fits in the resulting image.
        self.limit_frontiers_to_roi = not ports.grid.assume_flat_floor
        self.transport_postures = []
        self.ports, self.mobility = ports, mobility
        self.local_poses = np.linalg.inv(self.collision_checker.base)[None] @ self.poses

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

    def _arm_seconds(self, start, goal):
        rates = getattr(getattr(self, 'mobility', None), 'rates', JointApproach.rates)
        times = np.abs(goal - start) / rates
        # D100 Sim telemetry measured outward slide travel at about 1.7 mm/s.
        # Only the forecast changes. Motor commands retain their configured rates.
        if not getattr(self, 'general_object', False) and goal[0] > start[0]:
            times[0] = max(times[0], (goal[0] - start[0]) / .0017)
        return float(times.max())

    def motion(self, base_pose, q, snapshot, *, cancelled, direct_only=False, return_via=None):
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
        checker = ScanCollision(p.arm, self.collision_checker.base, reserve_tracking=True)
        checker.cloud, checker.tree = p.collision.cloud, p.collision.tree
        if direct_only and not checker.arm.configuration_free(q,uncertainty_scale=2.):
            self.last_motion_rejection = 'self_collision_endpoint'
            return None
        budget = {'max_checks':96} if direct_only else {}
        if not moved:
            limit = {'self_max_checks': 96} if direct_only else {}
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
            inverse_body = np.linalg.inv(p._measured_body(snapshot))
            centers = np.concatenate([checker._centers(start_q+(q-start_q)*f)
                                      for f in np.linspace(0., 1., count+1)])
            reach = float(np.max(np.linalg.norm(centers-checker.base[:3,3],axis=1))+checker._radii.max())
            centers = centers @ inverse_body[:3, :3].T + inverse_body[:3, 3]
            # Every shape between adjacent samples lies inside these enlarged
            # spheres, including the existing joint tracking allowance.
            radii = np.tile(checker._radii+checker._tracking_margin+
                            displacement/(2*count), count+1)
            footprint = transport_footprint(centers, radii, spacing=p.grid.resolution/2)
            radius = float(np.max(np.linalg.norm(footprint, axis=1)))
            margin = p.s.base_position_tolerance_m+2*radius*np.sin(p.s.base_yaw_tolerance_rad/2)
            # Reserve the body-height and attitude changes observed during
            # D100 gait transitions, measured from the body's rotation centre.
            # The live sweep still uses the actual measured deviation.
            mount_radius = float(np.linalg.norm(p.arm_in_body[:3,3]))
            margin += .025 + 2*(reach+mount_radius)*np.sin(np.deg2rad(6)/2)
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
        checker.base = goal_base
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
        arm_time = self._arm_seconds(start_q, q)
        goal = BaseGoal(base_pose, path, q, dict(kind='observation'))
        return ViewMotion(goal, start_q.copy(), footprint, certificate,
                          self.collision_checker.base.copy(), max(base_time, arm_time),reach)

    def choose(self, observed_base, current_q, accepted_poses, attempted_q, *, cancelled=lambda: False):
        proposals = self.frontiers(observed_base, cancelled=cancelled)
        if proposals is None:
            return None
        while True:
            snapshot = self.ports.feedback.snapshot(self.ports.route()[:2])
            self.update_base(snapshot)
            self.last_search.pop('initial_search', None)
            choice, missing = self._choose_mobile(proposals, observed_base, snapshot, accepted_poses,
                                                   cancelled=cancelled)
            if (not self.general_object and choice is None and missing is None
                    and self.last_search.get('extent_rejections',0)):
                initial = self.last_search.copy()
                choice, missing = self._choose_mobile(proposals, observed_base, snapshot, accepted_poses,
                                                       cancelled=cancelled, keep_extent=True,
                                                       ik_seconds=max(0., 5. - initial.get('ik_s', 0.)))
                self.last_search['initial_search'] = initial
            if choice is not None:
                return choice
            if missing is None:
                return None
            # Floor recovery preserves this scan's accepted measurements and
            # SEE frontiers. It neither changes the target nor restarts a scan.
            self.mobility.observe_floor(missing, cancelled=cancelled)

    def recover_view(self, missed, observed, accepted, *, cancelled):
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
                                        single_candidate=missed.get('parked_rejection') == 'return_segment')
        if choice is not None:
            choice['recovery'] = 'stationary_see_view'
        return choice

    def _parked_candidates(self, proposals, snapshot, cancelled, budget=None):
        """Rank all SEE poses by fixed-base FK, then refine the closest fits."""
        current_q = snapshot['joint']['q']
        seeds = []
        for index, prop in enumerate(proposals):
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

    def _reach_candidates(self, proposals, snapshot, cancelled, corners=None, budget=None):
        """Score every upstream pose against the cached FK samples, allowing planar motion."""
        current = snapshot['pose']
        q0 = snapshot['joint']['q']
        low, high = self.operating_bounds.T
        # This is the IK search window. Every resulting step still requires
        # the measured map, swept footprint and arm collision certificates.
        step_limit = .50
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
            ranked.append((cost[k],index,k,yaw[k],ray))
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
        arm = self.collision_checker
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
        for _, q in sorted(ranked,key=lambda item:item[0]):
            if any(np.max(np.abs(q-old))<.25 for old in seeds):
                continue
            if self.motion(snapshot['pose'],q,snapshot,cancelled=cancelled) is not None:
                seeds.append(q)
                if len(seeds)==3:
                    break
        return seeds

    def _via_capture_posture(self, base, q, snapshot, cancelled):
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
            stages = self._walk_then_arm(base, q, folded, cancelled)
            if stages is not None:
                walk, align_s = stages
                return walk, prepare.travel_s + align_s, transport.copy()
        return None

    def _walk_then_arm(self,base,q,snapshot,cancelled):
        walk = self.motion(base,snapshot['joint']['q'],snapshot,cancelled=cancelled)
        if walk is None or len(walk.base.path)<2:
            return None
        parked = dict(snapshot,pose=base,base=dict(snapshot['base'],
            pos=np.r_[base[:2],snapshot['base']['pos'][2]],
            rpy=np.r_[snapshot['base']['rpy'][:2],base[2]]))
        try:
            self.update_base(parked)
            arm = self.motion(base,q,parked,cancelled=cancelled)
        finally:
            self.update_base(snapshot)
        if arm is not None:
            return walk,arm.travel_s
        return None

    def _choose_mobile(self, proposals, observed, snapshot, accepted, *, cancelled, keep_extent=False, stationary_only=False, ik_seconds=5., single_candidate=False):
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
        candidates = []
        order = nearest[:16]
        started = time.monotonic()
        parked_budget = _IKBudget(started + (ik_seconds if stationary_only else .25 * ik_seconds), 48 if stationary_only else 24)
        moving_budget = _IKBudget(started + ik_seconds, 64)
        if wide_search and ik_seconds <= 0.:
            order = []
        elif wide_search:
            candidates = self._parked_candidates(proposals,snapshot,cancelled,parked_budget)
            if not stationary_only:
                candidates.extend(self._reach_candidates(proposals,snapshot,cancelled,corners,moving_budget))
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
                                ik_budget_exhausted=parked_budget.exhausted or moving_budget.exhausted)
        best, missing = None, None
        self.last_search.update(mobile_candidates=len(candidates), unknown_floor=0,
                                rejected_views=0, rejected_paths=0, extent_rejections=0,
                                novelty_rejections=0, frontier_rejections=0,
                                extent_in_objective=keep_extent)
        self.last_search.pop('certificate_budget_exhausted', None)
        ranking_start = time.monotonic()
        ranked = []
        seen_solutions = set()
        for base_pose, q, index, position_error, aim_error in candidates:
            if cancelled():
                raise InterruptedError('mobile SEE ranking cancelled')
            pose = self.camera_at(base_pose, q, snapshot)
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
            arm_time = self._arm_seconds(current_q, q)
            base_time = max(np.linalg.norm(base_pose[:2]-current[:2])/p.s.base_speed_mps,
                            abs(angle(base_pose[2]-current[2]))/p.s.yaw_speed_radps)
            back_time = self._arm_seconds(q, self.return_q)
            score = count/(1.+max(arm_time, base_time)+back_time+p.s.settle_s)
            ranked.append((score, base_pose, q, pose, count, back_time, index, position_error, aim_error))
        # Expensive swept geometry is bounded; within either motion category,
        # candidates are score ordered and cannot beat a better certified bound.
        self.last_search['ranked_views'] = len(ranked)
        self.last_search['ranking_s'] = time.monotonic() - ranking_start
        preparation_start = time.monotonic()
        if wide_search and ranked and not stationary_only:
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
        certified_at = time.monotonic()
        self.last_search['certificate_preparation_s'] = certified_at - preparation_start
        self.last_search['certificate_candidates'] = 0
        for upper_score, base_pose, q, pose, count, back_time, index, position_error, aim_error in ordered:
            if cancelled():
                raise InterruptedError('mobile SEE certification cancelled')
            if time.monotonic()-certified_at > (35. if wide_search and best is None else 5.):
                self.last_search['certificate_budget_exhausted'] = True
                break
            if best is not None and upper_score <= best['score']:
                continue
            self.last_search['certificate_candidates'] += 1
            try:
                if wide_search and not self.ports.arm.configuration_free(q,uncertainty_scale=2.):
                    self.last_search['unsafe_endpoints'] += 1
                    continue
                options = {'return_via': current_q} if single_candidate else {}
                motion = self.motion(base_pose, q, snapshot, cancelled=cancelled, **options)
                transport_q = None
                sequential = False
                arm_seconds = 0.
                if motion is None and wide_search and not stationary_only:
                    stages = self._walk_then_arm(base_pose,q,snapshot,cancelled)
                    if stages is not None:
                        motion,arm_seconds = stages
                        sequential = True
                    else:
                        via = self._via_capture_posture(base_pose,q,snapshot,cancelled)
                        if via is not None:
                            motion,arm_seconds,transport_q = via
                            sequential = True
            except FloorObservationRequired as request:
                self.last_search['unknown_floor'] += 1
                if missing is None:
                    missing = request
                continue
            if motion is None:
                self.last_search['rejected_paths'] += 1
                if stationary_only:
                    reasons = self.last_search.setdefault('stationary_path_rejections', {})
                    reason = self.last_motion_rejection or 'uncertified'
                    reasons[reason] = reasons.get(reason, 0) + 1
                continue
            score = count/(1.+motion.travel_s+arm_seconds+back_time+p.s.settle_s)
            if best is None or score > best['score']:
                best = dict(q=q.copy(), base_pose=base_pose.copy(), pose=pose,
                            motion=motion, path_certificate=motion.certificate, score=score,
                            expected_visibility_gain=count/len(proposals), visible_frontiers=count,
                            transport_q=transport_q, walk_then_arm=sequential, travel_s=motion.travel_s+arm_seconds, return_s=back_time, policy='see',
                            see_proposal=dict(camera_xyz=proposals[index,:3].tolist(),
                                view_vector=proposals[index,3:6].tolist(), frontier_xyz=proposals[index,6:9].tolist(),
                                position_error_m=position_error,
                                aim_error_deg=aim_error))
            time.sleep(.001)
        self.last_search['certification_s'] = time.monotonic() - certified_at
        self.last_search['reason'] = 'selected' if best else 'needs_floor' if missing is not None else 'no_mobile_view'
        if best is not None:
            self.last_search['walk_then_arm'] = best['walk_then_arm']
            if best['transport_q'] is not None:
                self.last_search['transport_q'] = best['transport_q'].tolist()
            self.last_search.update(selected_score=best['score'], travel_s=best['travel_s'],
                                    return_s=best['return_s'], visible_frontiers=best['visible_frontiers'])
            self.last_search['selected_proposal'] = best['see_proposal']
            self.last_search['selected_base_pose'] = best['base_pose'].tolist()
        return best, missing
