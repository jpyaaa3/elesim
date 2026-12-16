"""Mobile scan acquisition: a worker requests views; DDS ticks execute motion."""
import threading
import uuid

import numpy as np

from elesim_protocol.payloads import MAX_LINEAR_VELOCITY_M_S
from elesim_pilot.arm_trajectory import ArmBaseMoved, require_stable_arm_base, arm_base_pose_delta, arm_base_clearance_reserve
from elesim_pilot.reconstruction.contracts import Measurement
from elesim_pilot.reconstruction.pipeline import ObservationPending
from elesim_pilot.reconstruction.scan import AcquisitionLimit, ParkedOpticalMiss, ParkedReturnMiss, ViewParkingMiss
from elesim_pilot.robot.arm.approach import JointApproach, stationary_arm_fractions
from .base_executor import BaseExecutor, ParkingMiss, PLANTED_TRIM_DISTANCE, PLANTED_TRIM_YAW
from .contracts import BaseGoal, planar
from .see_planner import MobileSeePlanner, ViewMotion
from .see_optics import _align_camera, _camera_errors, _optical_residual, _planted_camera_trim


GENERAL_SCAN_RATES = np.array([.008,.065,.065,.065])


class _PlantedCameraStopped(ParkedOpticalMiss):
    """The failed planted correction finished its measured stationary hold."""


class ScanMotion:
    def __init__(self, ports, operation):
        self.p, self.op = ports, operation
        self.condition = threading.Condition()
        self.request = None
        self.idle_gap = None
        self.last_q = ports.feedback.snapshot(ports.route()[:2])['joint']['q'].copy()
        self.last_send = ports.clock()
        self.last_settled = None
        self.attempted = []
        self.error = None
        self.bounds = ports.arm.bounds.copy()
        self.rates = GENERAL_SCAN_RATES if getattr(ports,'reconstruction_only',False) else JointApproach.rates

    def _check_base(self, reference, current):
        require_stable_arm_base(reference, current,
                                reconstruction_only=getattr(self.p, 'reconstruction_only', False))

    def make_planner(self, model, **options):
        configured_bounds = options.get('operating_bounds')
        self.planner = MobileSeePlanner(model, self.p, self, **options)
        self.bounds = self.p.arm.bounds.copy() if configured_bounds is None else np.asarray(configured_bounds).copy()
        self.p.camera_q = self.planner.q
        self.p.camera_cache = self.planner.local_poses
        return self.planner

    def paired_feedback(self, source):
        return self.p.scan_feedback(source)

    def _wait(self, plan, cancelled, *, camera_alignment=False, refit=None, timing=None):
        camera_motion = plan.base.report.get("camera_motion", False)
        for attempt in range(4):
            try:
                return self._wait_certified(plan, cancelled, camera_alignment=camera_alignment)
            except ArmBaseMoved:
                if cancelled() or self.error:
                    raise InterruptedError(self.error or 'mobile scan cancelled')
                if attempt == 3:
                    raise
                replan_start = self.p.clock()
                snapshot = self.p.feedback.snapshot(self.p.route()[:2])
                self.planner.update_base(snapshot)
                destination = snapshot['pose'] if len(plan.base.path) == 1 else plan.base.pose
                goal = plan.base.arm_q
                if refit is not None:
                    goal = refit(destination, snapshot, goal)
                via = plan.certificate.get('return_via')
                planted = plan.base.report.get('planted_only', False)
                optical_room = plan.base.report.get('optical_room')
                plan = self.planner.motion(destination, goal, snapshot, cancelled=cancelled,
                    **({'return_via': via} if via is not None else {}))
                if timing is not None:
                    timing['retry_planning_s'] += self.p.clock() - replan_start
                if plan is None:
                    raise ViewParkingMiss(f'arm base moved and new path is blocked: {self.planner.last_motion_rejection}')
                if camera_motion:
                    plan.base.report["camera_motion"] = camera_motion
                if planted:
                    if len(plan.base.path) != 2:
                        raise ParkedOpticalMiss('replanned planted correction requires a walking route')
                    plan.base.report['planted_only'] = True
                    if optical_room is not None:
                        plan.base.report['optical_room'] = optical_room
                self.p._summary['scan_arm_replans'] = self.p._summary.get('scan_arm_replans', 0) + 1

    def _wait_certified(self, plan, cancelled, *, camera_alignment):
        p = self.p
        goal = np.asarray(plan.base.arm_q, float)
        if np.any(goal < self.bounds[:, 0]) or np.any(goal > self.bounds[:, 1]):
            raise ValueError('mobile scan view exceeds configured operating bounds')
        snapshot = p.feedback.snapshot(p.route()[:2])
        actual_base = p.service._go2_arm_mount.arm_base_world_transform(
            snapshot['base']['pos'], snapshot['base']['rpy'])
        self._check_base(plan.start_arm_base, actual_base)
        if np.any(abs(snapshot['joint']['q']-plan.start_q)>JointApproach.tolerance):
            raise RuntimeError('scan motion start changed during planning')
        stationary = len(plan.base.path) == 1
        executor = None
        if not stationary:
            executor = BaseExecutor(p.s, p.clock)
            def turn_path_free(start, end):
                return p.grid.segment_free(start, end, plan.footprint, margin_m=plan.certificate['swept_margin_m'])
            executor.start(plan.base, snapshot['pose'], p.grid.revision, park=True,
                           camera_alignment=camera_alignment, turn_path_free=turn_path_free)
        assisted = (stationary and getattr(p, 'return_linear_assist', False)
                    and not getattr(p, 'reconstruction_only', False))
        rates = JointApproach.return_rates if assisted else self.rates
        profile = getattr(p, '_latest', {}).get('physics_profile') or {}
        if stationary:
            rates = profile.get('command_slew_per_s', rates)
        request = dict(plan=plan, executor=executor, linear_assist=assisted,
                       approach=JointApproach(plan.start_q, plan.base.arm_q, rates=rates),
                       last_sim=snapshot['joint']['sim_time'], started=p.clock(),
                       stable=None, sample=None, samples=0, result=None)
        can_time = getattr(p, 'can_time_home', None)
        if stationary and np.array_equal(plan.start_q, goal) and np.array_equal(snapshot['joint']['q'], goal):
            # Hold the certified target and collect fresh settle samples in tick().
            request['approach'].fraction = 1.
        elif stationary and can_time and can_time(p.route()) and 'command_slew_per_s' in profile:
            # Reuse the local tracking clock on the very same certified segment.
            dt = float(profile['dt_s'])
            count = max(1, int(np.ceil(request['approach'].duration / dt)))
            from elesim_protocol.timed_arm import MAX_SAMPLES
            fractions = None
            if plan.base.report.get('camera_motion'):
                if not (plan.base.report['camera_motion'] == 'from_parked_transport'
                        and profile.get('arm_control_mode') == 'ideal'):
                    fractions = stationary_arm_fractions(count, dt)
                    count = len(fractions) - 1
                if count + 1 > MAX_SAMPLES or count * dt > 24.:
                    raise ViewParkingMiss('parked camera trajectory exceeds local duration limit')
            if count + 1 <= MAX_SAMPLES and count * dt <= 24.:
                request['timed'] = dict(id=uuid.uuid4().hex, dt=dt, count=count, fractions=fractions)
        with self.condition:
            if self.request is not None:
                raise RuntimeError('mobile scan motion already pending')
            self.request = request
            while request['result'] is None:
                if cancelled() or self.error is not None:
                    raise InterruptedError(self.error or 'mobile scan cancelled')
                if p.clock()-request['started']>180.:
                    raise TimeoutError('mobile scan view exceeded 180 seconds')
                self.condition.wait(.1)
            result = request['result']
            if isinstance(result, (AcquisitionLimit, ArmBaseMoved)):
                raise result
            return result

    def relocate(self, choice, *, cancelled):
        # Rebuild the selected certificate using fresh measured joints and the
        # current map before authorizing either actuator group.
        started = self.p.clock()
        snapshot = self.p.feedback.snapshot(self.p.route()[:2])
        self.planner.update_base(snapshot)
        base_goal = np.asarray(choice['base_pose'])
        if len(choice['motion'].base.path) == 1:
            # A stationary view means hold the body, not walk back to a stale
            # micrometre-level pose estimate. Keep the existing capture drift
            # guard, then certify the arm anew in the measured frame.
            # The new motion below certifies from this measured snapshot.
            base_goal = snapshot['pose'].copy()
        staged = choice.get('walk_then_arm',False)
        proposal = choice.get('see_proposal')
        goal_bounds = getattr(self.planner, 'operating_bounds', self.bounds)
        optical_trace = []
        if proposal is not None:
            choice['optical_trace'] = optical_trace

        def record_optics(stage, state):
            pose = self.planner.model.camera_pose(state['joint']['q'])
            ray = np.asarray(proposal['view_vector'])
            optical_trace.append(dict(stage=stage, base_pose=state['pose'].tolist(),
                camera_xyz=pose[:3, 3].tolist(), view_vector=pose[:3, 2].tolist(),
                position_error_mm=float(1000*np.linalg.norm(pose[:3, 3]-proposal['camera_xyz'])),
                aim_error_deg=float(np.degrees(np.arccos(np.clip(pose[:3, 2] @ ray/np.linalg.norm(ray), -1., 1.))))))
            if 'base' in state:
                optical_trace[-1].update(body_pos=np.asarray(state['base']['pos']).tolist(),
                    body_rpy=np.asarray(state['base']['rpy']).tolist(), measured_q=state['joint']['q'].tolist(),
                    command_q=self.last_q.tolist())

        timing = dict(motion_s=0., settle_s=0., retry_planning_s=0.)
        def certify(*args, **kwargs):
            before = self.p.clock()
            via = choice['motion'].certificate.get('return_via')
            if via is not None:
                kwargs['return_via'] = via
            plan = self.planner.motion(*args, **kwargs)
            timing['certificate_s'] = timing.get('certificate_s', 0.) + self.p.clock() - before
            return plan

        def execute(leg, phase, **kwargs):
            if phase == 'parked_arm_s' or (proposal is not None and not staged and phase == 'walk_or_coupled_s' and len(leg.base.path) == 1):
                leg.base.report['camera_motion'] = (
                    'from_parked_transport' if phase == 'parked_arm_s' and staged
                    and choice.get('transport_q') is not None else 'stationary'
                )
            before = self.p.clock()
            previous = timing['retry_planning_s']
            try:
                outcome = self._wait(leg, cancelled, timing=timing, **kwargs)
            except _PlantedCameraStopped:
                if proposal is not None:
                    choice['parked_rejection']='planted_workspace_used'
                    stopped=self.p.feedback.snapshot(self.p.route()[:2])
                    self.planner.update_base(stopped)
                    record_optics('planted_trim_stopped',stopped)
                raise
            elapsed = self.p.clock() - before - (timing['retry_planning_s'] - previous)
            settle = outcome.get('settle_s', 0.)
            timing[phase] = timing.get(phase, 0.) + elapsed
            timing['motion_s'] += elapsed - settle
            timing['settle_s'] += settle
            return outcome

        def refit(destination, state, seed):
            camera = self.planner.model.camera_pose
            if not np.array_equal(destination, state['pose']):
                camera = lambda q: self.planner.camera_at(destination, q, state)
            residual = _optical_residual(proposal, camera, cancelled)
            q = _align_camera(self.planner, residual, seed, goal_bounds)
            if max(_camera_errors(residual(q))) > 1.:
                raise ViewParkingMiss('SEE world pose unreachable after base movement')
            return q

        if choice.get('transport_q') is not None:
            prepare = certify(snapshot['pose'], choice['transport_q'], snapshot,
                                          cancelled=cancelled)
            if prepare is None:
                raise ViewParkingMiss('transport posture approach lost motion admission')
            execute(prepare, 'prepare_s')
            snapshot = self.p.feedback.snapshot(self.p.route()[:2])
            self.planner.update_base(snapshot)
        walk_q = snapshot['joint']['q'] if staged else np.asarray(choice['q'])
        if proposal is not None and not staged:
            walk_q = refit(base_goal, snapshot, walk_q)
        plan = certify(base_goal, walk_q,
                                   snapshot, cancelled=cancelled)
        if plan is None:
            raise RuntimeError('selected mobile view lost motion admission')
        planted = choice.get('planted_only', False)
        if planted:
            if len(plan.base.path) != 2:
                raise ParkedOpticalMiss('planted camera correction lost direct path')
            plan.base.report['planted_only'] = True
            # Reserve the remaining optical tolerance for the measured stance.
            # The parked arm is refitted against the actual camera transform.
            target_camera = self.planner.camera_at(base_goal, choice['q'], snapshot)
            error = _camera_errors(_optical_residual(proposal, lambda _: target_camera, cancelled)(choice['q']))
            aim_error = 2*np.arcsin(np.clip(error[1]*np.sin(np.deg2rad(2)), 0., 1.))
            plan.base.report['optical_room'] = (max(.002, .01*(1.-error[0])),
                max(np.deg2rad(.25), np.deg2rad(4.)-aim_error),
                np.linalg.norm(target_camera[:2, 3]-base_goal[:2]))
        retrying_nominal = choice.get('recovery') == 'nominal_see_reposition'
        walked_forecast = (getattr(self.planner, 'walk_stance', None) is not None
                           and staged and not planted and len(plan.base.path) > 1)
        if (retrying_nominal or walked_forecast) and not self.planner.nominal_parking_space(plan, snapshot):
            raise ParkedOpticalMiss('nominal correction lost its stopping space')
        execute(plan, 'walk_or_coupled_s', camera_alignment=staged and not planted and not retrying_nominal,
                         refit=refit if proposal is not None and not staged else None)
        parked = self.p.feedback.snapshot(self.p.route()[:2])
        self.planner.update_base(parked)
        if walked_forecast:
            self.planner.remember_walk_stance(parked)
        missed = proposal is not None and max(_camera_errors(
            _optical_residual(proposal, self.planner.model.camera_pose, cancelled)(parked['joint']['q']))) > 1.
        stance_origin = None
        if staged or missed:
            record_optics('parked', parked)
            residual = _optical_residual(proposal, self.planner.model.camera_pose, cancelled)
            seed = choice['q']
            nominal_retry_available = not retrying_nominal and not planted
            optical_trim_available = not planted
            # A planted move changes the measured height, roll and pitch too.
            # Allow one residual correction inside the original stance workspace.
            stance_origin = snapshot['pose'].copy() if planted else None
            stance_refit_used = False
            while True:
                q = _align_camera(self.planner, residual, seed, goal_bounds)
                distance, aim = _camera_errors(residual(q))
                if optical_trace:
                    optical_trace[-1].update(fitted_q=q.tolist(), fitted_position_error_mm=float(10*distance),
                        fitted_aim_error_deg=float(np.degrees(2*np.arcsin(np.clip(aim*np.sin(np.deg2rad(2)),0.,1.)))))
                admitted = max(distance, aim) <= 1.
                # At a walked endpoint, leave room for the allowed 2 mm of
                # base drift. Keep the original arm fit if no better checked
                # planted correction exists.
                seek_margin = (admitted and staged and optical_trim_available
                               and len(choice['motion'].base.path) > 1 and max(distance, aim) > .8)
                if admitted and not seek_margin:
                    break
                miss = (f'parked SEE fit missed by {10*distance:.3f} mm, '
                        f'{np.degrees(2*np.arcsin(np.clip(aim*np.sin(np.deg2rad(2)), 0., 1.))):.3f} deg')
                if not optical_trim_available and stance_origin is not None and not stance_refit_used:
                    stance_refit_used = True
                    dest, joints, errors = _planted_camera_trim(
                        self.planner, proposal, parked, q, goal_bounds, cancelled)
                    delta = dest - stance_origin
                    yaw = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
                    if (max(_camera_errors(errors)) <= 1.
                            and np.linalg.norm(delta[:2]) <= PLANTED_TRIM_DISTANCE - .002
                            and abs(yaw) <= PLANTED_TRIM_YAW - np.deg2rad(.25)):
                        stages = self.planner._walk_then_arm(dest, joints, parked, cancelled)
                        if stages is not None and len(stages[0].base.path) == 2:
                            leg = stages[0]
                            reach = np.linalg.norm(np.asarray(proposal['camera_xyz'])[:2]-dest[:2])
                            leg.base.report.update(planted_only=True, optical_room=(.002, np.deg2rad(.25), reach))
                            execute(leg, 'parking_correction_s')
                            parked = self.p.feedback.snapshot(self.p.route()[:2])
                            self.planner.update_base(parked)
                            record_optics('settled_stance_refit', parked)
                            seed = joints
                            continue
                if len(choice['motion'].base.path) == 1 or not optical_trim_available:
                    if not optical_trim_available:
                        choice['parked_rejection'] = 'planted_workspace_used'
                    raise ParkedOpticalMiss(miss)
                # At the attained yaw, a horizontal base translation directly
                # cancels horizontal optical error. Solve height and aim with
                # the arm, then prefer a small planted correction if available.
                def with_translation(joints):
                    error = residual(joints)
                    error[:2] *= .12
                    return error
                shifted_q = self.planner._bounded_fit(with_translation, q, *goal_bounds.T)
                error = residual(shifted_q)
                shift = -.01*error[:2]
                shifted_base = parked['pose'].copy()
                shifted_base[:2] += shift
                correction = None
                check = dict(shift_mm=float(1000*np.linalg.norm(shift)),
                             projected_position_error_mm=float(10*abs(error[2])),
                             aim_error_deg=float(np.degrees(2*np.arcsin(np.clip(
                                 np.linalg.norm(error[3:])*np.sin(np.deg2rad(2)), 0., 1.)))),
                             path_checked=False)
                choice.setdefault('trim_checks', []).append(check)
                fit_limit = .8 if seek_margin else 1.
                if (abs(error[2]) <= fit_limit and np.linalg.norm(error[3:]) <= fit_limit
                        and 0. < np.linalg.norm(shift) <= PLANTED_TRIM_DISTANCE - .002):
                    # Admit the optical trim only if the projected parked arm
                    # path is also free. Arrival is remeasured before arm motion.
                    before = self.p.clock()
                    stages = self.planner._walk_then_arm(shifted_base, shifted_q, parked, cancelled)
                    timing['certificate_s'] += self.p.clock() - before
                    direct = stages is not None and len(stages[0].base.path) == 2
                    check.update(path_checked=True, admitted=direct,
                                 rejection=getattr(self.planner, 'last_motion_rejection', None))
                    if direct:
                        correction, _ = stages
                        correction.base.report['planted_only'] = True
                        optical_trim_available = False
                        seed = shifted_q
                if correction is None:
                    dest, joints, error = _planted_camera_trim(
                        self.planner, proposal, parked, shifted_q, goal_bounds, cancelled)
                    residual_norm = _camera_errors(error)
                    check['planted_trim'] = dict(shift_mm=float(1000*np.linalg.norm(dest[:2]-parked['pose'][:2])),
                        yaw_deg=float(np.degrees(dest[2]-parked['pose'][2])),
                        position_error_mm=float(10*residual_norm[0]),
                        aim_error_deg=float(np.degrees(2*np.arcsin(np.clip(
                            residual_norm[1]*np.sin(np.deg2rad(2)),0.,1.)))), path_checked=False)
                    if max(residual_norm) <= fit_limit:
                        before = self.p.clock()
                        stages = self.planner._walk_then_arm(dest, joints, parked, cancelled)
                        timing['certificate_s'] += self.p.clock() - before
                        direct = stages is not None and len(stages[0].base.path) == 2
                        check['planted_trim'].update(path_checked=True, admitted=direct,
                            rejection=getattr(self.planner, 'last_motion_rejection', None))
                        if direct:
                            correction, _ = stages
                            correction.base.report['planted_only'] = True
                            optical_trim_available = False
                            seed = joints
                if correction is None and seek_margin:
                    break
                if correction is not None:
                    reach = np.linalg.norm(np.asarray(proposal['camera_xyz'])[:2]-correction.base.pose[:2])
                    # A cm-scale optical trim must not complete immediately
                    # just because ordinary base parking accepts that range.
                    correction.base.report['optical_room'] = (.002, np.deg2rad(.25), reach)
                if correction is None and nominal_retry_available:
                    # A coarse stop can require the original walk first. That
                    # walk does not consume the one optical trim from its endpoint.
                    nominal_retry_available = False
                    correction = certify(base_goal, parked['joint']['q'], parked,
                                         cancelled=cancelled)
                    if correction is not None and not self.planner.nominal_parking_space(correction, parked):
                        choice['parked_rejection'] = 'nominal_parking_space'
                        check['nominal_parking_space'] = correction.certificate['parking_space']
                        correction = None
                    if correction is not None and choice.get('consider_parked_view'):
                        # A fresh gait can move farther than the residual. Ask
                        # SEE for an attainable view before leaving this stand.
                        choice['parked_rejection'] = 'no_planted_optical_fit'
                        choice['nominal_motion'] = correction
                        raise ParkedOpticalMiss(miss + '; nominal correction requires another walk')
                if correction is None or len(correction.base.path) < 2:
                    raise ParkedOpticalMiss(miss + '; no admitted parking correction')
                optical_stage = 'nominal_reposition' if optical_trim_available else 'optical_trim'
                if optical_stage == 'optical_trim':
                    stance_origin = parked['pose'].copy()
                execute(correction, 'parking_correction_s')
                parked = self.p.feedback.snapshot(self.p.route()[:2])
                self.planner.update_base(parked)
                record_optics(optical_stage, parked)
            arm = certify(parked['pose'],q,parked,cancelled=cancelled)
            if arm is None:
                reason = self.planner.last_motion_rejection
                if reason == 'return_segment':
                    choice['parked_rejection'] = reason
                    raise ParkedReturnMiss('parked SEE arm path not admitted: return_segment')
                raise ViewParkingMiss(f'parked SEE arm path not admitted: {reason}')
            execute(arm, 'parked_arm_s', refit=refit)
        measured = self.p.feedback.snapshot(self.p.route()[:2])
        self.planner.update_base(measured)
        camera = self.planner.model.camera_pose
        q = measured['joint']['q']
        if proposal is not None:
            record_optics('arm_settled', measured)
            if max(_camera_errors(_optical_residual(proposal, camera, cancelled)(q))) > 1.:
                # Account once for the measured static joint tracking error.
                # Fit the physical posture, then certify the compensated
                # command and its return from this actual parked base.
                residual = _optical_residual(proposal, camera, cancelled)
                bias = np.clip(self.last_q-q, -JointApproach.tolerance, JointApproach.tolerance)
                # Fit in physical joint coordinates so FK stays inside its model
                # limits, and the compensated command stays in operating bounds.
                model = self.planner.model
                physical_bounds = np.column_stack((np.maximum(model.lower, goal_bounds[:, 0]-bias),
                                                   np.minimum(model.upper, goal_bounds[:, 1]-bias)))
                corrected = np.clip(_align_camera(self.planner, residual, q, physical_bounds) + bias,
                                    *goal_bounds.T)
                if max(_camera_errors(residual(corrected-bias))) <= 1.:
                    correction = certify(measured['pose'], corrected, measured, cancelled=cancelled)
                    if correction is not None:
                        execute(correction, 'parked_arm_s')
                        measured = self.p.feedback.snapshot(self.p.route()[:2])
                        self.planner.update_base(measured)
                        q = measured['joint']['q']
                        record_optics('arm_corrected', measured)
                if max(_camera_errors(residual(q))) > 1.:
                    choice['parked_rejection'] = 'planted_workspace_used' if planted or stance_origin is not None else 'no_planted_optical_fit'
                    raise ParkedOpticalMiss('measured camera missed SEE world pose')
        timing['total_s'] = self.p.clock() - started
        timing['recertification_s'] = timing['certificate_s'] + timing['retry_planning_s']
        timing['alignment_and_feedback_s'] = (timing['total_s'] - timing['recertification_s']
                                              - timing['motion_s'] - timing['settle_s'])
        choice['relocation_timing'] = timing
        self.attempted.append(camera(q))
        # History in another base frame cannot be used for an arm-only return.
        self.p.scan_return_via = choice['motion'].certificate.get('return_via')
        self.p.history = [q.copy()]
        return q

    def settle(self, goal, *, cancelled):
        snapshot = self.p.feedback.snapshot(self.p.route()[:2])
        if (self.last_settled is not None and
                np.all(abs(snapshot['joint']['q']-goal)<=JointApproach.tolerance)):
            base = self.p.service._go2_arm_mount.arm_base_world_transform(
                snapshot['base']['pos'], snapshot['base']['rpy'])
            try:
                self._check_base(self.last_settled['base'], base)
            except ArmBaseMoved:
                self.last_settled = None
            else:
                return self.last_settled['wall']
        self.planner.update_base(snapshot)
        certificate = self.p.collision.certify_segment(snapshot['joint']['q'], goal)
        if not certificate['accepted']:
            raise RuntimeError('initial scan posture is not admitted')
        # This initial measurement holds the already reached pose. The extra
        # arrival reserve applies when choosing a new view, while this hold
        # retains the ordinary uncertainty-aware segment certificate.
        base_goal = BaseGoal(snapshot['pose'], snapshot['pose'][None], goal, dict(kind='observation'))
        plan = ViewMotion(base_goal, snapshot['joint']['q'], self.p.footprint, certificate,
                          self.p.collision.base.copy(), 0.)
        return self._wait(plan, cancelled)['wall']

    def measurement(self, frame):
        from elesim_pilot.vision.partial_cloud import SensorObservation
        p = self.p
        try:
            body = p.feedback.associate(frame, p.route()[:2])
        except RuntimeError as exc:
            raise ObservationPending('capture-time base feedback unavailable') from exc
        base = p.service._go2_arm_mount.arm_base_world_transform(body['pos'], body['rpy'])
        self._check_base(self.last_settled['base'], base)
        sensor = SensorObservation(frame.color_bgr, frame.depth_raw, frame.depth_scale,
            frame.intrinsics, frame.seq, frame.ts, frame.source_id, frame.source_boot_id,
            frame.calibration_id, tuple(frame.arm_q))
        return Measurement(sensor, base_world_transform=base).validated()

    def observe_scene(self, measurement, pose):
        # Reuse the mobile robot-body exclusion. The standalone scan observer
        # removes arm spheres only, so sharing it here would insert Go2's own
        # visible body into the persistent obstacle map.
        # This transform was constructed from the source-matched body sample
        # at acquisition. Inference may outlive the feedback history window.
        body = self.p._captured_body(measurement.base_world_transform)
        self.p._map_scene(measurement, pose, measurement.base_world_transform, body)

    def observe_floor(self, request, *, cancelled):
        p = self.p
        index = p.reserve_floor_view()
        p.mapping_goal_pose = request.pose.copy()
        p.mapping_goal_xy = request.pose[:2].copy()
        p.mapping_goal_footprint = request.footprint
        p.mapping_margin_m = request.margin_m
        points = p._map_search_prepare(index)
        for q in points[1:]:
            snapshot = p.feedback.snapshot(p.route()[:2])
            self.planner.update_base(snapshot)
            drift = (arm_base_clearance_reserve(reconstruction_only=True)
                     if getattr(p, 'reconstruction_only', False) else None)
            certificate = p.collision.certify_segment(snapshot['joint']['q'], q, base_drift=drift)
            if not certificate['accepted']:
                raise RuntimeError('floor observation route lost admission')
            base_goal = BaseGoal(snapshot['pose'], snapshot['pose'][None], q, dict(kind='observation'))
            plan = ViewMotion(base_goal, snapshot['joint']['q'], p.footprint, certificate,
                              p.collision.base.copy(), float(np.max(abs(q-snapshot['joint']['q'])/JointApproach.rates)))
            self._wait(plan, cancelled)
        measurement, pose, base = p._capture()
        if cancelled():
            raise InterruptedError('mobile floor capture cancelled')
        p._map_scene(measurement, pose, base, p.feedback.associate(measurement.sensor, p.route()[:2]))
        p.history.extend(np.asarray(q).copy() for q in points[1:])
        p._summary['active_scan_floor_views'] = len(p.mapping_views)

    def _advance_parked(self, request, joint, body, settled, now):
        timed = request['timed']
        approach = request['approach']
        ident = timed['id']
        # The last position tick can precede the terminal contact evaluation.
        if approach.fraction == 1. and not self.op.get('timed_id'):
            return approach.goal
        if not settled:
            return approach.start
        def send(operation, **extra):
            self.p._send(self.op['grant'], self.op['ownership'],
                         timed_arm=dict(id=ident, operation=operation, **extra))
        if 'sent' not in timed:
            if np.any(abs(joint['q'] - approach.start) > JointApproach.tolerance):
                raise RuntimeError('parked camera trajectory start moved')
            fractions = timed.get('fractions')
            if fractions is None:
                path = np.linspace(approach.start, approach.goal, timed['count'] + 1)
            else:
                path = approach.start + fractions[:, None] * approach.delta
                path[-1] = approach.goal
            send('start_home', dt_s=timed['dt'], q=path.tolist())
            self.op['timed_id'] = ident
            timed.update(sent=now, heartbeat=now)
        else:
            report = self.p._latest.get('timed_arm', {})
            if report.get('id') != ident:
                if now - timed['sent'] > 1.:
                    raise RuntimeError('parked camera trajectory was not acknowledged')
            else:
                if report['state'] == 'cancelled':
                    raise RuntimeError('parked camera trajectory: ' + report.get('reason', 'cancelled'))
                tick = min(report['tick'], timed['count'])
                fractions = timed.get('fractions')
                approach.fraction = tick/timed['count'] if fractions is None else float(fractions[tick])
                if report['state'] == 'completed':
                    if report['tick'] != timed['count']:
                        raise RuntimeError('incomplete parked camera trajectory')
                    self.op.pop('timed_id', None)
                    print(f'[scan-motion] arm_completed id={ident} monotonic={now:.6f}', flush=True)
                elif now - timed['heartbeat'] >= .1:
                    send('keepalive')
                    timed['heartbeat'] = now
        return approach.start + approach.fraction * approach.delta

    def _hold_for_replan(self, request, joint, base, stopped, now):
        """Stop the old local clock before commanding a fixed measured hold."""
        p = self.p
        ident = self.op.get('timed_id')
        self.last_send = p.last_send = now
        if ident:
            report = p._latest.get('timed_arm', {})
            if report.get('id') != ident or report.get('state') not in ('completed', 'cancelled'):
                started = request.setdefault('stop_started', now)
                if now - started > 1.:
                    raise TimeoutError('parked camera trajectory stop was not confirmed')
                if report.get('id') == ident and 'cancel_sent' not in request:
                    p._send(self.op['grant'], self.op['ownership'],
                            timed_arm=dict(id=ident, operation='cancel'))
                    request['cancel_sent'] = True
                return
            if report['state'] == 'cancelled' and not (
                    request.get('cancel_sent') and report.get('reason') == 'operator_cancelled'):
                raise RuntimeError('parked camera trajectory stopped: ' + str(report.get('reason')))
            self.op.pop('timed_id')
        if 'hold_q' not in request:
            request['hold_q'] = joint['q'].copy()
            self.last_settled = None
        self.last_q = request['hold_q']
        p._send(self.op['grant'], self.op['ownership'],
                q=self.last_q.tolist(), go2_vel=[0., 0., 0.])
        if not stopped:
            request.pop('hold_base', None)
            return
        if 'hold_base' in request:
            try:
                self._check_base(request['hold_base'], base)
            except ArmBaseMoved:
                request.pop('hold_base')
        if 'hold_base' not in request:
            request.update(hold_base=base.copy(), hold_since=now, hold_samples=0, hold_sample=None)
        if request['hold_sample'] != joint['mono']:
            request['hold_sample'] = joint['mono']
            request['hold_samples'] += 1
        if now - request['hold_since'] >= p.s.settle_s and request['hold_samples'] >= 3:
            request['result'] = request['replan_reason']
            self.request = None
            self.condition.notify_all()

    def stop_for_feedback(self):
        """Both DDS tick owners can observe the same gap. Cancel only once."""
        p = self.p
        now = p.clock()
        with self.condition:
            request = self.request
            if self.error or now - self.last_send > .5:
                return False
            if request is None:
                if self.op.get('timed_id'):
                    return False
                if self.idle_gap is None:
                    p._send(self.op['grant'], self.op['ownership'],
                            q=self.last_q.tolist(), go2_vel=[0., 0., 0.])
                    self.idle_gap = self.last_send = p.last_send = now
                    self.last_settled = None
                    p._summary['scan_feedback_stops'] = p._summary.get('scan_feedback_stops', 0) + 1
                return now-self.idle_gap < .5
            if 'gap_since' not in request:
                if 'replan_reason' in request:
                    return False
                ident = self.op.get('timed_id')
                if ident:
                    p._send(self.op['grant'], self.op['ownership'],
                            timed_arm=dict(id=ident, operation='cancel'))
                    request.update(cancel_sent=True, stop_started=now)
                else:
                    p._send(self.op['grant'], self.op['ownership'],
                            q=self.last_q.tolist(), go2_vel=[0., 0., 0.])
                request.update(gap_since=now, replan_reason=ArmBaseMoved('scan feedback interrupted'))
                self.last_settled = None
                self.last_send = p.last_send = now
                p._summary['scan_feedback_stops'] = p._summary.get('scan_feedback_stops', 0) + 1
            # Do not refresh a deadman with unobserved motion.
            return now - request['gap_since'] < .5

    def tick(self):
        p = self.p
        now = p.clock()
        if self.error is not None:
            raise InterruptedError(self.error)
        if now-self.last_send>.5:
            raise TimeoutError('mobile scan control tick stalled')
        if now-self.last_send<.04:
            return
        snapshot = p.feedback.snapshot(p.route()[:2])
        joint, body = snapshot['joint'], snapshot['base']
        if not self.op.get('timed_id') and np.any(abs(joint['q']-self.last_q)>JointApproach.tolerance):
            p._summary['scan_tracking_failure'] = dict(sim_time_s=joint['sim_time'],
                command_q=self.last_q.tolist(), measured_q=joint['q'].tolist(),
                tolerance=JointApproach.tolerance.tolist(), base_rpy=body['rpy'].tolist(),
                locomotion_stage=body['locomotion_stage'])
            raise RuntimeError('mobile scan arm left its certified tracking tube')
        velocity = np.zeros(3)
        linear_reference = 0.
        q = self.last_q.copy()
        with self.condition:
            request = self.request
            if self.idle_gap is not None:
                if request is not None:
                    request.update(gap_since=self.idle_gap, replan_reason=ArmBaseMoved('feedback gap during planning'))
                self.idle_gap = None
            if request is not None:
                if joint['sim_time'] is None or joint['sim_time']<request['last_sim']:
                    raise RuntimeError('mobile scan Sim clock missing or reset')
                dt = min(.1, joint['sim_time']-request['last_sim'])
                request['last_sim'] = joint['sim_time']
                if 'gap_since' in request:
                    # No continuation of the old trajectory, even if the base
                    # happens to match again. _wait must certify a new path.
                    base = p.service._go2_arm_mount.arm_base_world_transform(body['pos'],body['rpy'])
                    stopped = (np.linalg.norm(body['velocity']) < .01 and
                               np.linalg.norm(body['angular']) < .05 and body['locomotion_stage'] == 'stand')
                    self._hold_for_replan(request, joint, base, stopped, now)
                    return
                if 'timed' not in request:
                    q = request['approach'].step(joint['q'], dt)
                plan = request['plan']
                moving = len(plan.base.path)>1
                if (request.get('linear_assist') and body['locomotion_stage'] == 'stand'
                        and np.linalg.norm(body['velocity']) < .01 and np.linalg.norm(body['angular']) < .05):
                    linear_reference = float(np.clip(request['approach'].linear_velocity_reference(),
                        -MAX_LINEAR_VELOCITY_M_S, MAX_LINEAR_VELOCITY_M_S))
                if moving:
                    expected=(planar(snapshot['pose']) @ np.linalg.inv(planar(plan.base.path[0]))
                              @ plan.start_arm_base)
                    actual=p.service._go2_arm_mount.arm_base_world_transform(body['pos'],body['rpy'])
                    translation,rotation=arm_base_pose_delta(expected,actual)
                    # Account for the measured walking attitude geometrically;
                    # walking sway itself is not a task-failure threshold.
                    sway_margin=translation+2*plan.reach_m*np.sin(rotation/2)
                    sweep_free = p.grid.sweep_checker(plan.footprint, margin_m=sway_margin)
                    if not sweep_free(snapshot['pose'],snapshot['pose']):
                        p._summary['scan_sweep_failure'] = dict(
                            pose=snapshot['pose'].tolist(), rpy=body['rpy'].tolist(),
                            measured_margin_m=sway_margin,
                            planned_margin_m=plan.certificate.get('swept_margin_m'),
                            **p.grid.footprint_status(snapshot['pose'],plan.footprint,margin_m=sway_margin))
                        if not getattr(p, 'reconstruction_only', False):
                            raise RuntimeError('mobile scan sweep left observed free floor')
                        # Brake and hold the last admitted joint command before
                        # letting reconstruction use its previous captures.
                        p._send(self.op['grant'], self.op['ownership'],
                                q=self.last_q.tolist(), go2_vel=velocity.tolist())
                        self.last_send = p.last_send = now
                        request['result'] = AcquisitionLimit('mobile_sweep_blocked')
                        self.request = None
                        self.condition.notify_all()
                        return
                    try:
                        velocity, base_done = request['executor'].step(snapshot['pose'],
                            np.linalg.norm(body['velocity']), np.linalg.norm(body['angular']),
                            sweep_free,
                            posture_ready=(body['locomotion_stage']=='stand' and
                                           np.max(abs(body['rpy'][:2]))<=p.s.standing_tilt_tolerance_rad),
                            body_velocity=body['velocity'],measurement_time=joint['sim_time'])
                        brake = request['executor'].brake_event
                        if brake is not None and request.get('reported_brake') is not brake:
                            event = dict(brake, goal=plan.base.pose.tolist(),
                                         sim_time_s=joint['sim_time'])
                            p._summary.setdefault('view_base_brakes', []).append(event)
                            request.update(reported_brake=brake, brake_record=event)
                        if base_done and 'brake_record' in request:
                            request['brake_record'].setdefault('stopped_pose', snapshot['pose'].tolist())
                    except ParkingMiss as exc:
                        planted = plan.base.report.get('planted_only', False)
                        if not planted and not getattr(p, 'reconstruction_only', False):
                            raise
                        p._send(self.op['grant'], self.op['ownership'],
                                q=self.last_q.tolist(), go2_vel=[0., 0., 0.])
                        self.last_send = p.last_send = now
                        request['result'] = _PlantedCameraStopped(str(exc)) if planted else ViewParkingMiss(str(exc))
                        self.request = None
                        self.condition.notify_all()
                        return
                else:
                    actual_base = p.service._go2_arm_mount.arm_base_world_transform(body['pos'], body['rpy'])
                    base_done = (np.linalg.norm(body['velocity']) < .01 and
                                 np.linalg.norm(body['angular']) < .05 and body['locomotion_stage'] == 'stand')
                    if 'replan_reason' not in request:
                        try:
                            self._check_base(plan.start_arm_base, actual_base)
                            if getattr(p, 'reconstruction_only', False):
                                from elesim_pilot.reconstruction.scan_collision import refresh_camera_clearance
                                if not refresh_camera_clearance(request, p.collision, actual_base,
                                                                joint['q'], plan.base.arm_q):
                                    raise ArmBaseMoved('camera path lost observed surface clearance')
                            if self.op.get('timed_id') and not base_done:
                                raise ArmBaseMoved('body lost stationary hold during local camera motion')
                        except ArmBaseMoved as exc:
                            request['replan_reason'] = exc
                    if 'replan_reason' in request:
                        self._hold_for_replan(request, joint, actual_base, base_done, now)
                        return
                if 'timed' in request:
                    q = self._advance_parked(request, joint, body, base_done, now)
                close = np.all(abs(joint['q']-plan.base.arm_q)<=JointApproach.tolerance)
                if base_done and request['approach'].fraction==1. and close and not self.op.get('timed_id'):
                    if request['stable'] is None:
                        request['stable'] = now
                    if request['sample']!=joint['mono']:
                        request['sample'] = joint['mono']
                        request['samples'] += 1
                    if now-request['stable']>=p.s.settle_s and request['samples']>=3:
                        base = p.service._go2_arm_mount.arm_base_world_transform(body['pos'],body['rpy'])
                        # Keep holding the certified target under load. The settled
                        # measurement is also needed to estimate static tracking bias.
                        result = dict(q=joint['q'].copy(),wall=joint['stamp'],base=base.copy(),
                            motion_s=request['stable']-request['started'],settle_s=now-request['stable'])
                        self.last_settled = result
                        request['result'] = result
                        self.request = None
                        self.condition.notify_all()
                else:
                    request['stable'] = None
                    request['samples'] = 0
                p._summary['active_view'] = dict(base_goal=plan.base.pose.tolist(),
                    arm_goal=plan.base.arm_q.tolist(),arm_fraction=request['approach'].fraction,
                    command_q=q.tolist(), measured_q=joint['q'].tolist(), sim_time_s=joint['sim_time'],
                    linear_velocity_m_s=linear_reference,
                    base_stage=request['executor'].stage if moving else 'stationary',
                    map_revision=p.grid.revision)
            # Velocity assistance is an arm-only endpoint capability. A parked
            # leg starts after the base executor's measured, zero-command settle.
            body_command = (dict(linear_velocity_m_s=linear_reference) if linear_reference
                            else dict(go2_vel=velocity.tolist()))
            if not self.op.get('timed_id'):
                p._send(self.op['grant'], self.op['ownership'], q=q.tolist(), **body_command)
                if request is not None and velocity[2] and not request.get('reported_yaw_command'):
                    request['reported_yaw_command'] = True
                    print(f'[scan-motion] first_yaw_sent rate_rad_s={velocity[2]:.6f} monotonic={p.clock():.6f}', flush=True)
            self.last_q, self.last_send = q.copy(), now
            p.last_send = now

    def cancel(self, reason):
        with self.condition:
            self.error = str(reason)
            self.condition.notify_all()
        # Parent cancellation also stops its child. Route/grant checks remain
        # authoritative when a failure originated in LiveScan instead.
        if not self.p.stopped and self.op.get('timed_id'):
            self.p._send(self.op['grant'], self.op['ownership'],
                         timed_arm=dict(id=self.op.pop('timed_id'), operation='cancel'))
        elif not self.p.stopped:
            self.p._send(self.op['grant'], self.op['ownership'], go2_vel=[0.,0.,0.])
