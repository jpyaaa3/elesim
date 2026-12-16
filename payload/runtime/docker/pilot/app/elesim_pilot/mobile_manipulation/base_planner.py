"""Observation goals and C-band placement; all geometry stays in Pilot."""
from copy import copy
from itertools import chain, islice
from subprocess import TimeoutExpired

import numpy as np
import time
from scipy.spatial.transform import Rotation
from .local_map import placement_rejection
from .contracts import BaseGoal,planar,angle
from .base_executor import PLANTED_TRIM_DISTANCE
from ..reconstruction.wide_hug import policy_diameter


class NoFlatFloorRoute(ValueError):
    pass


class FloorObservationRequired(ValueError):
    def __init__(self,pose,*,footprint=None,margin_m=0.):
        super().__init__('no observed-free local path to a supported C-band goal')
        self.pose=np.array(pose,float,copy=True)
        self.footprint=None if footprint is None else np.array(footprint,float,copy=True)
        self.margin_m=float(margin_m)


def body_frame(base_pose,body_z,roll_pitch=(0.,0.)):
    t=planar(base_pose);t[2,3]=body_z
    t[:3,:3]=Rotation.from_euler('xyz',[*roll_pitch,base_pose[2]]).as_matrix()
    return t


def node_frame(base_pose,node_in_body,body_z,roll_pitch=(0.,0.)):
    t=body_frame(base_pose,body_z,roll_pitch)
    return t@node_in_body


def solver_xy(target,frame,offset_mm=144.5):
    n=frame[:3,2];den=float(n@target.axis)
    if abs(den)<.9:raise ValueError('unsupported cylinder/arm-plane alignment')
    point=target.origin+target.axis*float(n@(frame[:3,3]-target.origin)/den)
    local=frame[:3,:3].T@(point-frame[:3,3])
    return np.array([-local[1]*1000,local[0]*1000+offset_mm])


def inflated_errors(radius):
    # Declared deterministic error probes, not a continuous robustness proof.
    return np.array([[0.,0.]]+[[np.cos(a)*radius,np.sin(a)*radius] for a in np.linspace(0,2*np.pi,16,endpoint=False)])


class GraspPreview:
    """Travel estimate to observed-free C-band endpoints; never a motion authorization."""
    def __init__(self,poses,settings):
        self.poses=np.asarray(poses)
        self.speed=settings.base_speed_mps
        self.turn_speed=settings.yaw_speed_radps
        self._travel = {}

    def nearest(self,pose):
        key = tuple(pose)
        if key in self._travel:
            return self._travel[key]
        distance=np.linalg.norm(self.poses[:,:2]-pose[:2],axis=1)
        turn=abs(angle(self.poses[:,2]-pose[2]))
        pivot=(distance>.24)&(turn*min(.055,self.speed)>distance*min(.04,self.turn_speed))
        travel=distance/self.speed
        seconds=np.where(pivot, travel+turn/self.turn_speed,
                         np.maximum(travel,turn/min(.04,self.turn_speed)))
        index=int(np.argmin(seconds))
        result = float(seconds[index]),self.poses[index]
        if len(self._travel) < 4096:
            self._travel[key] = result
        return result


class BasePlanner:
    def __init__(self,model,grid,footprint,node_in_body,body_z,settings):
        self.model,self.grid,self.footprint=model,grid,footprint
        self.node_in_body=np.asarray(node_in_body,float);self.body_z=body_z;self.s=settings
        self.offset=model.meta.get('solver_origin_offset_mm',144.5)
        self.rows={}
        self._frame_cache = {}
        self.rejected_goal=None
        self.roll_pitch=(0.,0.)
        radius=0. if footprint is None else float(np.max(np.linalg.norm(footprint,axis=1)))
        # An actual tracking error must fit measured floor around the route,
        # including its starting stance. This never changes arrival criteria.
        self.clearance_m=(settings.base_position_tolerance_m
            +2*radius*np.sin(settings.base_yaw_tolerance_rad/2))
    def frame(self,pose):return node_frame(pose,self.node_in_body,self.body_z,self.roll_pitch)
    def _table(self, target):
        d = policy_diameter(target.diameter*1000)
        if d == 100:
            return getattr(self.model, 'capture', None)
        if d is None or not hasattr(self.model, 'table_for'):
            raise ValueError('Diameter outside supported cylinder layers')
        return self.model.table_for(d)

    def robust_solution(self,target,pose,error_m,measured_body=None,*,diagnostic=None):
        frame=self.frame(pose) if measured_body is None else measured_body@self.node_in_body
        xy=solver_xy(target,frame,self.offset)
        d = policy_diameter(target.diameter*1000)
        if d is None:
            if diagnostic is not None:
                diagnostic.update(reason='diameter_mismatch', diameter_mm=target.diameter*1000)
            return None
        if self._table(target) is not None:
            options = {} if d == 100 else dict(diameter=d)
            row = self.model.capture_solution(xy, error_m*1000, diagnostic=diagnostic, **options)
            if diagnostic is not None:
                diagnostic.update(allowance_m=float(error_m), measured_xy_mm=xy.tolist())
                if row is None:
                    diagnostic.setdefault('reason', 'outside_capture')
                else:
                    diagnostic.update(capture_point=row['point'], nominal_xy_mm=row['xy_mm'],
                                      capture_margin_mm=row['capture_margin_mm'])
            return row
        points=xy+inflated_errors(error_m*1000)
        rows=self.model.solve_many(points)
        if len(rows) != len(points):
            raise RuntimeError('grasp solver changed the sample count')
        if diagnostic is not None:
            diagnostic['allowance_m'] = float(error_m)
            diagnostic['probes'] = [
                dict(xy_mm=point.tolist(), solution=row) for point, row in zip(points, rows)
            ]
        return self._robust_branch(rows, diagnostic)

    @staticmethod
    def _robust_branch(rows, diagnostic=None):
        if any(r is None for r in rows):
            if diagnostic is not None: diagnostic['reason'] = 'unsupported_probe'
            return None
        # All perturbations must remain on the same analytic contact branch.
        if len({(r['feature'],r['root']) for r in rows})!=1:
            if diagnostic is not None: diagnostic['reason'] = 'mixed_contact_branches'
            return None
        return rows[0]
    def _require_current_clearance(self,current_pose):
        if not self.grid.footprint_free(current_pose,self.footprint,margin_m=self.clearance_m):
            if self.grid.footprint_status(current_pose,self.footprint,margin_m=self.clearance_m)['blocked_cells']:
                raise ValueError('current transport footprint intersects an observed obstacle')
            if self.grid.assume_flat_floor:
                raise ValueError('current transport footprint extends outside the flat-floor map')
            raise FloorObservationRequired(current_pose)
    def _interior(self,error,resolution,cancelled):
        if resolution not in self.rows:
            self.rows[resolution]=self.model.sample_triangle(resolution)
        rows = self.rows[resolution]
        probes = inflated_errors(error*1000)
        # A single failed cardinal probe rules out the centre. Only solve the
        # other twelve directions for survivors, on exactly the same branch.
        if len(rows) > 64:
            first = [0, 1, 5, 9, 13]
            counts = self._supported_probe_counts(rows, probes[first], cancelled)
            rows = [row for row, count in zip(rows, counts) if count == len(first)]
            probes = np.delete(probes, first[1:], axis=0)
        counts = self._supported_probe_counts(rows, probes, cancelled)
        return [row for row, count in zip(rows, counts) if count == len(probes)]

    def _supported_probe_counts(self, rows, probes, cancelled):
        if not rows:return []
        batch=np.concatenate([np.asarray(row['xy_mm'])+probes for row in rows])
        solutions=[]
        for begin in range(0,len(batch),4000):
            if cancelled():raise InterruptedError('grasp planning cancelled')
            solutions.extend(self.model.solve_many(batch[begin:begin+4000]))
        if len(solutions)!=len(batch):raise RuntimeError('grasp solver changed the sample count')
        counts = []
        for i in range(len(rows)):
            ring = solutions[i*len(probes):(i+1)*len(probes)]
            center = ring[0]
            counts.append(sum(sol is not None and sol['feature'] == center['feature']
                              and sol['root'] == center['root'] for sol in ring) if center else 0)
        return counts

    def scan_grasp_preview(self,target,snapshot,cancelled):
        if policy_diameter(target.diameter*1000) is None or target.error_m>.012:
            return None
        error=target.error_m+self.s.arrival_error_m+self.s.hug_drift_error_m
        table = self._table(target)
        interior = (table.centers_for(error*1000) if table is not None
                    else self._interior(error,20,cancelled))
        if not interior:
            return None
        # Use the same geometry, yaw grid, forward alignment and obstacle
        # precedence as final planning. Preview carries no motion authority.
        preview = copy(self)
        preview.body_z = snapshot['base']['pos'][2]
        preview.roll_pitch = snapshot['base']['rpy'][:2].copy()
        preview.last_grasp_report = dict(blocked_goals=0,unknown_goals=0,observed_goals=0)
        indices = np.linspace(0, len(interior)-1, min(16, len(interior)), dtype=int)
        yaws = snapshot['pose'][2] + np.arange(-12,12)*np.pi/12
        options, _ = preview._grasp_candidates(target, snapshot['pose'],
            [interior[i] for i in indices], yaws, cancelled)
        return GraspPreview([pose for _,pose in options], self.s) if options else None

    def _placement(self,target,row,yaw,frame):
        x,y=row['xy_mm']
        local=np.array([(y-self.offset)/1000,-x/1000,0.])
        relative=frame[:3,:3]@local+frame[:3,3]
        return np.r_[(target.at_height(relative[2])-relative)[:2],yaw]

    def _planted_capture(self, target, pose, error, cancelled):
        """Search reachable fan centres with feet planted before asking to restart."""
        relative = self.frame(pose).copy()
        relative[:2, 3] -= pose[:2]
        candidates = []
        for row in self._table(target).centers_for(error*1000):
            goal = self._placement(target, row, pose[2], relative)
            distance = np.linalg.norm(goal[:2] - pose[:2])
            if self.s.arrival_error_m < distance <= PLANTED_TRIM_DISTANCE and not self.rejected(target, goal):
                candidates.append((distance, goal))
        for _, goal in sorted(candidates, key=lambda item: item[0]):
            if cancelled():
                raise InterruptedError('grasp planning cancelled')
            if not self.grid.segment_free(pose, goal, self.footprint, margin_m=self.clearance_m):
                continue
            row = self.robust_solution(target, goal, error)
            if row is not None:
                self.last_grasp_report.update(stage='planted_capture')
                return BaseGoal(goal, np.array([pose, goal]), np.asarray(self.model.meta['home']),
                    dict(row, kind='grasp', planted_only=True, base_clearance_m=self.clearance_m,
                         error_allowance_m=error, target_revision=target.revision, map_revision=self.grid.revision,
                         target_reach_m=float(np.linalg.norm(target.origin[:2]-goal[:2]))))
        return None

    def rejected(self, target, pose):
        last = self.rejected_goal
        return (last is not None and last[:2] == (target.revision, self.grid.revision)
                and np.linalg.norm(pose[:2]-last[2][:2]) <= self.s.arrival_error_m
                and abs(angle(pose[2]-last[2][2])) < self.s.base_yaw_tolerance_rad)

    def grasp(self,target,current_pose,*,cancelled=lambda:False,restart_margin=0.):
        self.last_grasp_report=dict(stage='checking_start',blocked_goals=0,unknown_goals=0,
            observed_goals=0,route_rejections=0)
        d = policy_diameter(target.diameter*1000)
        if d is None:raise ValueError('Diameter outside supported cylinder layers')
        self._require_current_clearance(current_pose)
        error=target.error_m+self.s.arrival_error_m+self.s.hug_drift_error_m
        table = self._table(target)
        if table is not None:
            # A stopped body does not need an additional parking error reserve.
            allowance = target.error_m+self.s.hug_drift_error_m
            row = self.robust_solution(target, current_pose, allowance)
            if row is not None:
                self.last_grasp_report.update(stage='already_covered', capture_point=row['point'])
                return BaseGoal(current_pose.copy(), np.array([current_pose, current_pose]),
                                np.asarray(self.model.meta['home']),
                                dict(row, kind='grasp', stationary_capture=True,
                                     map_revision=self.grid.revision, target_revision=target.revision))
            if restart_margin > self.clearance_m:
                goal = self._planted_capture(target, current_pose, error, cancelled)
                if goal is not None:
                    return goal
                # The expanded margin belongs only to this restart sweep,
                # including its start. Never mutate stationary admission.
                walking = copy(self)
                walking.clearance_m = restart_margin
                walking._require_current_clearance(current_pose)
                try:
                    return walking.grasp(target, current_pose, cancelled=cancelled)
                finally:
                    self.last_grasp_report = walking.last_grasp_report
                    if hasattr(walking, '_entry_disks'):
                        self._entry_disks = walking._entry_disks
                        self._entry_diameter = walking._entry_diameter
            # Build off the feedback thread. The live brake only reads NumPy arrays.
            if getattr(self,'_entry_diameter',None) != d:
                self._entry_disks = (self.model.entry_clearance_samples() if d == 100
                                     else self.model.entry_clearance_samples(d))
                self._entry_diameter = d
            interior = table.centers_for(error*1000)
            if not interior:
                raise ValueError(f'D{d}: no capture policy covers the required uncertainty ({error*1000:.2f} mm)')
            self.last_grasp_report.update(stage='checking_goals', interior_targets=len(interior))
            yaws = current_pose[2]+np.arange(-12, 12)*np.pi/12
            # When walking is required, prefer an interior anchor blend. Edges
            # remain eligible on arrival and when no interior route is clear.
            preferred = [r for r in interior if min(r["weights"]) > 1e-8]
            if preferred:
                options, _ = self._grasp_candidates(target, current_pose, preferred, yaws, cancelled)
                goal = self._route_grasp(target, current_pose, options, direct=True, cancelled=cancelled)
                if goal is not None:
                    return goal
            return self._search_routes(target, current_pose, interior, yaws, cancelled)
        # Reject narrow/boundary targets once in a single solver batch, before
        # expanding each target into many possible body yaws.
        for resolution in (20, 60):
            interior = self._interior(error, resolution, cancelled)
            self.last_grasp_report['triangle_resolution'] = resolution
            if not interior:
                continue
            try:
                return self._search_interior(target, current_pose, interior, error, cancelled)
            except NoFlatFloorRoute:
                if resolution == 60:
                    raise
        raise ValueError('no supported C-band interior at measured-error allowance')

    def _search_interior(self, target, current_pose, interior, error, cancelled):
        self.last_grasp_report.update(stage='checking_goals',interior_targets=len(interior))
        coarse_yaws=current_pose[2]+np.arange(-12,12)*np.pi/12
        # Rank already admitted centers by same-branch coverage one arrival-error radius farther out.
        # If that subset has no direct route, retain the ordinary search and its full budget.
        reserve = error + self.s.arrival_error_m
        counts = self._supported_probe_counts(interior, inflated_errors(reserve*1000), cancelled)
        best = max(counts)
        preferred = [row for row, count in zip(interior, counts) if count == best]
        self.last_grasp_report.update(preferred_targets=len(preferred), preferred_radius_m=reserve, best_probe_count=best)
        if best < len(inflated_errors(0.)) and self.last_grasp_report.get('triangle_resolution') == 20:
            # A coarsely sampled interior may contain no point with a full
            # parking reserve. Check finer centers before committing the walk.
            deeper = self._interior(reserve, 60, cancelled)
            if deeper:
                options, _ = self._grasp_candidates(target,current_pose,deeper,coarse_yaws,cancelled)
                goal = self._route_grasp(target,current_pose,options,direct=True,cancelled=cancelled)
                if goal is not None:
                    self.last_grasp_report.update(triangle_resolution=60, preferred_targets=len(deeper),
                                                  best_probe_count=len(inflated_errors(0.)))
                    return goal
        if 0 < len(preferred) < len(interior):
            options, _ = self._grasp_candidates(target,current_pose,preferred,coarse_yaws,cancelled)
            goal = self._route_grasp(target,current_pose,options,direct=True,cancelled=cancelled)
            if goal is not None:
                return goal
        return self._search_routes(target, current_pose, interior, coarse_yaws, cancelled)

    def _search_routes(self, target, current_pose, interior, coarse_yaws, cancelled):
        possible,unobserved=self._grasp_candidates(target,current_pose,interior,coarse_yaws,cancelled)
        goal=self._route_grasp(target,current_pose,possible,direct=True,cancelled=cancelled)
        if goal is not None:return goal
        # Try the gaps in the angular grid before launching detour searches.
        # A few degrees can change which occupied cells overlap the footprint.
        refined,missing=self._grasp_candidates(target,current_pose,interior,coarse_yaws+np.pi/24,cancelled)
        goal=self._route_grasp(target,current_pose,refined,direct=True,cancelled=cancelled)
        if goal is not None:return goal
        possible.extend(refined)
        unobserved.extend(missing)
        ranked=sorted(possible,key=lambda row:row[0])[:48]
        goal=self._route_grasp(target,current_pose,ranked,direct=False,cancelled=cancelled)
        if goal is not None:return goal
        if self.grid.assume_flat_floor:
            self.last_grasp_report['stage']='no_flat_floor_route'
            raise NoFlatFloorRoute('no collision-free route to a supported C-band goal inside the flat-floor map')
        for cost,pose in ranked:
            if cancelled():raise InterruptedError('grasp planning cancelled')
            gap=self.grid.first_unsafe_pose(current_pose,pose,self.footprint,margin_m=self.clearance_m)
            if gap is None:continue
            status=self.grid.footprint_status(gap,self.footprint,margin_m=self.clearance_m)
            if status['unknown_cells'] and not status['blocked_cells']:
                unobserved.append((cost,gap))
        if unobserved:
            self.last_grasp_report['stage']='needs_actual_floor'
            closest=min(unobserved,key=lambda row:row[0])[1]
            raise FloorObservationRequired(closest)
        if possible:
            self.last_grasp_report['stage']='no_clear_route'
            raise ValueError('no observed-free local path to a supported C-band goal')
        self.last_grasp_report['stage']='no_unblocked_goal'
        raise ValueError('no reachable C-band goal with measured-error allowance')

    def _forward_heading(self, target, current_pose, row):
        # Solve the lateral offset exactly instead of rounding to a 15° yaw.
        # At fixed roll/pitch the contact height is independent of yaw.
        x, y = row['xy_mm']
        relative = self._heading_frame(0.) @ np.array([(y-self.offset)/1000, -x/1000, 0., 1.])
        to_target = target.at_height(relative[2])[:2]-current_pose[:2]
        length = np.linalg.norm(to_target)
        if length <= abs(relative[1]) or length**2-relative[1]**2 <= relative[0]**2:
            return None
        return float(angle(np.arctan2(to_target[1], to_target[0])-np.arcsin(relative[1]/length)))

    def _heading_frame(self, yaw):
        key = (float(yaw), float(self.body_z), *self.roll_pitch, self.node_in_body.tobytes())
        if key not in self._frame_cache:
            if len(self._frame_cache) >= 512:
                self._frame_cache.clear()
            self._frame_cache[key] = self.frame(np.array([0.,0.,yaw]))
        return self._frame_cache[key]

    def _grasp_candidates(self,target,current_pose,interior,yaws,cancelled):
        check = (self.grid.placement_checker(self.footprint, self.clearance_m)
                 if hasattr(self.grid, 'placement_checker') else
                 lambda pose: placement_rejection(self.grid.footprint_status(
                     pose, self.footprint, margin_m=self.clearance_m)))
        possible=[];unobserved=[]
        frames = [(yaw, self._heading_frame(yaw))
                  for yaw in yaws]
        for index,row in enumerate(interior):
            if index%8==0:time.sleep(.001)
            if cancelled():raise InterruptedError('grasp planning cancelled')
            headings = frames
            if getattr(self.model, 'capture', None) is not None:
                aligned = self._forward_heading(target, current_pose, row)
                if aligned is not None:
                    headings = [*frames, (aligned, self._heading_frame(aligned))]
            for yaw, frame in headings:
                pose=self._placement(target,row,yaw,frame)
                if self.rejected(target, pose):
                    continue
                distance=np.linalg.norm(pose[:2]-current_pose[:2]);turn=abs(angle(yaw-current_pose[2]))
                rejected_by = check(pose)
                if rejected_by:
                    if rejected_by == 'blocked':
                        self.last_grasp_report['blocked_goals']+=1
                    else:
                        self.last_grasp_report['unknown_goals']+=1
                        unobserved.append((distance+.2*turn,pose))
                    continue
                # Geometric neighbourhood must have room in XY, not just q.
                possible.append((distance+.2*turn,pose))
        self.last_grasp_report['observed_goals']+=len(possible)
        return possible,unobserved

    def _ranked_grasp_solutions(self, target, candidates, error, cancelled):
        if getattr(self.model, 'capture', None) is not None:
            for pose, revision in candidates:
                yield pose, revision, self.robust_solution(target, pose, error)
            return
        first = next(candidates, None)
        if first is None:
            return
        # A single first query preserves the fast path. When that route fails,
        # amortize the solver process startup over the remaining ranked goals.
        pose, revision = first
        yield pose, revision, self.robust_solution(target, pose, error)
        probes = inflated_errors(error * 1000)
        while chunk := list(islice(candidates, 8)):
            if cancelled():
                raise InterruptedError('grasp planning cancelled')
            points = np.concatenate([solver_xy(target, self.frame(pose), self.offset) + probes
                                     for pose, _ in chunk])
            try:
                rows = self.model.solve_many(points)
            except TimeoutExpired:
                if len(chunk) == 1:
                    raise
                # A combined query can miss the Node deadline even if individual
                # 17-probe solves fit. Retain rank and each checked map revision.
                for pose, revision in chain(chunk, candidates):
                    if cancelled():
                        raise InterruptedError('grasp planning cancelled')
                    yield pose, revision, self.robust_solution(target, pose, error)
                return
            if len(rows) != len(points):
                raise RuntimeError('grasp solver changed the sample count')
            for i, (pose, revision) in enumerate(chunk):
                yield pose, revision, self._robust_branch(rows[i * len(probes):(i + 1) * len(probes)])

    def _deployment_margin(self, xy):
        probes, clearance = self._entry_disks
        return float(np.max(clearance - np.linalg.norm(probes-xy, axis=1)))

    def _entry_depth(self, target, start, goal, allowance_mm):
        """Walk backwards along the final heading's approach line in solver XY.

        Each selected fan covers a disk of its remaining margin. Advance by
        at most that radius so that a notch or gap terminates this interval.
        This only ranks routes. Actual yaw and stopping drift are checked live.
        """
        delta = start[:2]-goal[:2]
        length = np.linalg.norm(delta)
        if length < 1e-6:
            return 0.
        xy = solver_xy(target, self.frame(goal), self.offset)
        origin = solver_xy(target, self.frame(np.r_[start[:2],goal[2]]), self.offset)
        rate = (origin-xy)/(length*1000)
        scale = max(np.linalg.norm(rate), 1e-9)
        # Cover the full planted correction range plus one tracking reserve.
        limit = min(length, PLANTED_TRIM_DISTANCE+self.s.base_position_tolerance_m)*1000
        depth = 0.
        while depth < limit:
            row = self._table(target).select(xy+rate*depth, allowance_mm)
            if row is None:
                break
            slack = row['capture_margin_mm']
            if hasattr(self, '_entry_disks'):
                slack = min(slack, self._deployment_margin(xy+rate*depth)-allowance_mm
                            - self.s.base_position_tolerance_m*1000)
            if slack/scale < .5:
                break
            depth = min(limit, depth+slack/scale)
        return float(depth)

    def capture_brake(self, target, pose, coast, yaw_delta, allowance_m):
        """Preview only. The stopped RGB-D fit and full admission remain mandatory."""
        stop = coast.copy()
        stop[2] += yaw_delta
        xy = solver_xy(target, self.frame(pose), self.offset)
        end = solver_xy(target, self.frame(stop), self.offset)
        # Certify short overlapping sections independently. Different policies
        # may cover the two ends, but a hole between them is not admissible.
        radius = np.linalg.norm(end-xy)
        count = max(1, int(np.ceil(radius/5.)))
        margin = None
        if count <= 24:
            for i in range(count):
                mid = xy + (end-xy)*((i+.5)/count)
                row = self._table(target).select(mid, allowance_m*1000+radius/(2*count))
                if row is None:
                    margin = None
                    break
                slack = row['capture_margin_mm']
                if hasattr(self, '_entry_disks'):
                    slack = min(slack, self._deployment_margin(mid)-allowance_m*1000-radius/(2*count))
                    if slack <= 0:
                        margin = None
                        break
                margin = slack if margin is None else min(margin, slack)
        return dict(entry_xy_mm=xy.tolist(), predicted_xy_mm=end.tolist(),
                    covered=margin is not None, margin_mm=margin)

    def _route_grasp(self,target,current_pose,possible,*,direct,cancelled):
        translation_edges={}
        revision=None
        error = target.error_m + self.s.arrival_error_m + self.s.hug_drift_error_m
        depths = {}
        if direct and getattr(self.model, 'capture', None) is not None:
            for _, pose in possible:
                if cancelled():raise InterruptedError('grasp planning cancelled')
                depths[tuple(pose)] = self._entry_depth(target, current_pose, pose, error*1000)
        # Prefer enough room to stop, then minimize walk/turn cost. Keep the
        # shortest-route shortlist available if the deeper routes are blocked.
        ranked = sorted(possible, key=lambda x: x[0])[:48]
        if depths:
            def entry_cost(item):
                cost, pose = item
                depth = depths[tuple(pose)]
                delta = pose[:2]-current_pose[:2]
                side = abs(delta @ np.array([-np.sin(pose[2]), np.cos(pose[2])]))
                # Once the stop window covers planted reach, avoid lateral
                # tracking demand rather than chasing a longer interval.
                return (max(0., PLANTED_TRIM_DISTANCE-depth/1000) + side, cost)
            deep = sorted(possible, key=entry_cost)[:48]
            seen = {tuple(p) for _, p in deep}
            ranked = deep + [item for item in ranked if tuple(item[1]) not in seen]
        def candidates():
            for _, pose in ranked:
                if cancelled():
                    raise InterruptedError('grasp planning cancelled')
                checked_revision = self.grid.revision
                if direct:
                    try:
                        if not self.grid.segment_free(current_pose, pose, self.footprint, margin_m=self.clearance_m):
                            continue
                    except ValueError:
                        self.last_grasp_report['route_rejections'] += 1
                        continue
                yield pose, checked_revision

        for pose, checked_revision, report in self._ranked_grasp_solutions(target, candidates(), error, cancelled):
            if cancelled():raise InterruptedError('grasp planning cancelled')
            if report is None:continue
            try:
                if direct:
                    if checked_revision != self.grid.revision and not self.grid.segment_free(
                            current_pose, pose, self.footprint, margin_m=self.clearance_m):
                        continue
                    path=np.array([current_pose,pose])
                else:
                    if self.grid.revision!=revision:
                        translation_edges.clear()
                        revision=self.grid.revision
                    path=self.grid.path(current_pose,pose,self.footprint,margin_m=self.clearance_m,
                        cancelled=cancelled,_translation_edges=translation_edges)
            except ValueError:
                self.last_grasp_report['route_rejections']+=1;continue
            # A long turn and a separate straight approach each need a swept
            # certificate. A free diagonal alone cannot authorize the turn.
            approach = {}
            delta = pose[:2]-current_pose[:2]
            distance = np.linalg.norm(delta)
            turn = abs(angle(pose[2]-current_pose[2]))
            if (direct and distance > .24
                    and turn*min(.055,self.s.base_speed_mps) > distance*min(.04,self.s.yaw_speed_radps)):
                pivot = np.r_[current_pose[:2], pose[2]]
                if (self.grid.segment_free(current_pose,pivot,self.footprint,margin_m=self.clearance_m)
                        and self.grid.segment_free(pivot,pose,self.footprint,margin_m=self.clearance_m)):
                    approach['grasp_pivot_pose'] = pivot.tolist()
            if depths:
                self.last_grasp_report.update(entry_depth_mm=depths[tuple(pose)],
                    heading_deg=float(np.degrees(np.arctan2(delta[1],delta[0]))),
                    endpoint_xy_mm=report['measured_xy_mm'])
            self.last_grasp_report['stage']='path_found'
            return BaseGoal(pose,path,np.array(self.model.meta['home']),dict(
                kind='grasp',**report,**approach,target_revision=target.revision,
                planning_height_m=float(self.body_z), planning_roll_pitch=np.asarray(self.roll_pitch).tolist(),
                error_allowance_m=error,map_revision=self.grid.revision,
                hug_drift_error_m=self.s.hug_drift_error_m,
                target_reach_m=float(np.linalg.norm(target.origin[:2]-pose[:2])),
                base_clearance_m=self.clearance_m,
                robustness=('measured capture fan with reserved XY error' if 'capture_margin_mm' in report
                            else '16 boundary probes plus centre; not a continuous certificate')))
        return None
    def local_grasp_goal(self, target, pose, body, original, allowance):
        """Hold measured yaw and attitude while inverting nearby solver centers."""
        branch = (original.report['feature'], original.report['root'])
        frame = body @ self.node_in_body
        current = solver_xy(target, frame, self.offset)
        center = np.asarray(original.report['xy_mm'])
        # Also cover offsets near the observed center when the old center is blocked.
        offsets = inflated_errors(self.s.arrival_error_m * 1000)[1:]
        centers = np.unique(np.vstack([center, current + offsets, current + 2 * offsets,
                                      center + offsets]), axis=0)
        candidates = []
        relative = frame.copy()
        relative[:2, 3] -= pose[:2]
        for xy in centers:
            goal = self._placement(target, {'xy_mm': xy}, pose[2], relative)
            distance = np.linalg.norm(goal[:2] - pose[:2])
            if self.s.arrival_error_m < distance <= PLANTED_TRIM_DISTANCE:
                candidates.append((distance, goal, xy))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        # Reserve the same arrival tolerance as the global planner.
        probes = inflated_errors(1000 * (allowance + self.s.arrival_error_m))
        rows = self.model.solve_many(np.concatenate([xy + probes for _, _, xy in candidates]))
        if len(rows) != len(candidates) * len(probes):
            raise RuntimeError('grasp solver changed the sample count')
        for index, (_, goal, xy) in enumerate(candidates):
            row = self._robust_branch(rows[index*len(probes):(index+1)*len(probes)])
            if row is None or (row['feature'], row['root']) != branch:
                continue
            if self.grid.segment_free(pose, goal, self.footprint, margin_m=self.clearance_m):
                return BaseGoal(goal, np.array([pose, goal]), original.arm_q,
                    dict(row, kind='grasp', base_clearance_m=self.clearance_m, planted_only=True,
                         target_revision=target.revision, map_revision=self.grid.revision,
                         target_reach_m=float(np.linalg.norm(target.origin[:2]-goal[:2]))))
        return None

    def observation(self,target,current_pose,camera_evaluator):
        self._require_current_clearance(current_pose)
        candidates=[np.asarray(current_pose,float)]
        center=target.origin[:2]
        bearing=np.arctan2(current_pose[1]-center[1],current_pose[0]-center[0])
        for radius in (.65,.85,1.05):
            for a in bearing+np.deg2rad([-60,-30,0,30,60]):
                p=center+radius*np.array([np.cos(a),np.sin(a)])
                candidates.append(np.r_[p,angle(a+np.pi)])
        ranked=[]
        for pose in candidates:
            if not self.grid.footprint_free(pose,self.footprint,margin_m=self.clearance_m):continue
            report=camera_evaluator(pose,target)
            if report is None or report['views']<3:continue
            cost=np.linalg.norm(pose[:2]-current_pose[:2])+.2*abs(angle(pose[2]-current_pose[2]))
            ranked.append((-report['views'],cost,pose,report))
        for _,_,pose,report in sorted(ranked,key=lambda x:x[:2]):
            try:path=self.grid.path(current_pose,pose,self.footprint,margin_m=self.clearance_m)
            except ValueError:continue
            return BaseGoal(pose,path,np.array(self.model.meta['home']),dict(kind='observation',**report))
        raise ValueError('no observed-free base pose with three distinct camera views')
