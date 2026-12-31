#!/usr/bin/env python3
"""Laptop-side owner of IK, perception and Pick/Gaze workflows."""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

# Pilot fits tall, narrow Jacobians while the control thread services DDS.
# Avoid a host-wide BLAS team per small solve. Respect operator overrides.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from elesim_protocol import (
    CAPABILITY_SIM_MOCK_HUG,
    DdsRuntimeSettings,
    MEDIA_KIND_RGBD,
    MEDIA_TRANSPORT_DDS,
    MediaStreamDescriptor,
    SimQ,
)

from elesim_pilot.connection import PilotConnection
from elesim_pilot.arm_trajectory import ArmTrajectory, StaleArmMeasurement, measured_planning_start, q_values
from elesim_pilot.robot.arm import return_path
from elesim_pilot.robot.arm.predicted_manual import (
    BUDGET_S, LIBRARY as MANUAL_LIBRARY, ManualBudgetExceeded, PredictedManualCollision, ServoProfile,
)
from elesim_pilot.robot.arm.manual_collision import ArmClearanceViolation, HomePreflightCollision, ManualArmCollision
from elesim_pilot.robot.arm.iklib.kinematics import base_world_transform_from_context
from elesim_pilot.imu_models import ImuModelCatalog
from elesim_pilot.operator import OperatorDispatcher
from elesim_pilot.runtime import build_control_runtime
from elesim_pilot.config import load_app_config, load_runtime_role_config
from elesim_pilot.pick import ControlClient
from elesim_protocol.tracing import configure_tracing, shutdown_tracing, span
from elesim_pilot.simulation_sync import SimulationWorkflowSync
from elesim_pilot.shutdown import graceful_sigterm
from elesim_pilot.vision.rgbd import DdsRgbdRelay
from elesim_pilot.reconstruction.live_scan import LiveScan
from elesim_pilot.reconstruction.artifacts import default_scene_output_root


if TYPE_CHECKING:
    from elesim_pilot.pick.mock_hug import MockHugCoordinator


def _default_config_root() -> Path:
    for root in Path(__file__).resolve().parents:
        candidate = root / "payload/config/pilot"
        if candidate.is_dir():
            return candidate
    return Path("/opt/elesim/config")


_CONFIG_ROOT = _default_config_root()


@dataclass
class _HomeReturn:
    route: tuple
    search: Iterator[list[np.ndarray] | None]
    deadline: float
    steps: list[np.ndarray] | None = None
    target: np.ndarray | None = None
    world_boxes: list | None = None
    pending: deque[int] | None = None
    last_sent: int = -1
    timed: bool = False
    waiting_for_planner: bool = False
    retry_end: int = -1
    sent_at: float = 0.
    measurement_stamp: float | None = None
    prepared: return_path.PreparedHomeStep | None = None


class _ControlFacade:
    def __init__(
        self,
        service,
        connection: PilotConnection,
        *,
        dds_settings: DdsRuntimeSettings,
        imu_model_directory: Path | None = None,
        rgbd_broker_topic: str = "",
        rgbd_right_broker_topic: str = "",
        rgbd_left_preview_topic: str = "",
    ) -> None:
        self._service = service
        self._connection = connection
        self._dds_settings = dds_settings
        self._imu_models = ImuModelCatalog(imu_model_directory or (_CONFIG_ROOT / "imu_models"))
        self._rgbd_broker_topic = str(rgbd_broker_topic).strip()
        self._rgbd_right_broker_topic = str(rgbd_right_broker_topic).strip()
        self._rgbd_left_preview_topic = str(rgbd_left_preview_topic).strip()
        self._rgbd_relay: DdsRgbdRelay | None = None
        self._rgbd_right_relay: DdsRgbdRelay | None = None
        self._rgbd_left_preview_relay: DdsRgbdRelay | None = None
        self._mock_hug: MockHugCoordinator | None = None
        self._arm_trajectory: ArmTrajectory | None = None
        self._object_scan: LiveScan | None = None
        self._slam = None
        self._mobile = None
        self._home_return = None
        self._home_payload = None
        self._predicted_manual = None
        self._manual_failure = "Robot manual collision checker unavailable"
        self._manual_report = None

    @property
    def mobile_manipulation(self):
        return {} if self._mobile is None else self._mobile.status()

    def plan_mobile_manipulation(self, target_id='target', task_profile='cylinder'):
        if self._mobile is None or self._arm_trajectory.active:
            raise RuntimeError('Mobile workflow unavailable or arm trajectory busy')
        return self._mobile.plan(target_id, task_profile)

    def start_mobile_manipulation(self, plan_id):
        return self._mobile.start(plan_id)

    def cancel_mobile_manipulation(self):
        return self._mobile.cancel()

    @property
    def slam_status(self):
        return self._slam.status() if self._slam else {}

    def start_slam(self, mode, min_scans=1, icp_points=None):
        if not self._slam:
            raise RuntimeError("SLAM requires a configured Go2 arm and ZED Mini")
        return self._slam.start(mode, min_scans=min_scans, icp_points=icp_points)

    def pause_slam(self):
        return self._slam.pause()

    def resume_slam(self):
        return self._slam.resume()

    def finish_slam(self):
        return self._slam.finish()

    def cancel_slam(self):
        return self._slam.cancel()

    def export_slam(self, x, y, z, yaw_deg, retry_revision=None):
        return self._slam.export(x, y, z, yaw_deg, retry_revision)

    @property
    def object_scan(self):
        return {} if self._object_scan is None else self._object_scan.status()

    def start_object_scan(self, target_id='target', max_views=12):
        if self._object_scan is None:
            raise RuntimeError('object scan is not initialized')
        if self._mobile is not None and getattr(self._service,'_go2_arm_mount',None) is not None:
            return self._mobile.start_reconstruction(target_id,max_views)
        return self._object_scan.start(target_id,max_views,view_policy='see',general_object=True)

    def cancel_object_scan(self):
        if self._mobile is not None and self._mobile.active and self._mobile.reconstruction_only:
            self._mobile.cancel()
            return self._object_scan.status()
        return self._object_scan.cancel()

    def plan_reconstructed_hug(self, target_id='target'):
        from elesim_pilot.reconstruction.hug import extract_target, prepare_stationary_hug
        scan, executor = self._object_scan, self._arm_trajectory
        if scan is None or executor is None:
            raise RuntimeError('Reconstruction / trajectory service unavailable')
        status = scan.status()
        if status.get('phase') != 'completed' or not status.get('scene_manifest'):
            raise RuntimeError('Complete reconstruction first')
        route = scan.route()
        if (status.get('sim_id'), status.get('sim_boot_id')) != route[:2]:
            raise RuntimeError('Reconstruction belongs to another Sim boot')
        _, base, sim = scan._checked_feedback()
        from elesim_pilot.arm_trajectory import require_stable_arm_base
        require_stable_arm_base(scan._base, base)
        if sim.epoch != scan._epoch:
            raise RuntimeError('Scene changed since reconstruction; scan again')
        fit = extract_target(status['scene_manifest'], target_id, status['scene_revision'])
        key = (status['job_id'], status['scene_revision'], route, sim.epoch)

        def unchanged():
            current = scan.status()
            live = scan.simulation_status()
            if (live is None or live.paused or current.get('phase') != 'completed'
                    or (current.get('job_id'), current.get('scene_revision'), scan.route(), live.epoch) != key):
                raise RuntimeError('Reconstruction / Sim context changed; prepare again')
        return prepare_stationary_hug(executor, self._hug_model_root, base, fit, unchanged)

    def start_manual_hug(self, target_xyz, diameter_mm, robot_plan=False, preset=None):
        from elesim_pilot.reconstruction.hug import start_manual_hug
        return start_manual_hug(self._arm_trajectory, self._object_scan, self._hug_model_root,
                                target_xyz, diameter_mm, robot_plan=robot_plan, preset=preset)

    @property
    def arm_trajectory(self):
        status = {} if self._arm_trajectory is None else self._arm_trajectory.status()
        telemetry = getattr(self._connection, "trajectory_telemetry", {})
        if "go2_pose_source" in telemetry:
            status["go2_pose_source"] = telemetry["go2_pose_source"]
            status["go2_pose_reason"] = telemetry.get("go2_pose_reason", "")
        if hasattr(self._connection, "arm_command_status"):
            status["arm_command"] = self._connection.arm_command_status()
        report = self._manual_report
        if report and report[0] == self._connection.motion_route():
            status['manual_clearance'] = report[1]
        monitor = getattr(self._connection, "residual_monitor", None)
        if monitor is not None:
            status["arm_residual"] = monitor.snapshot()
        return status

    def apply_partial_control_u(self, partial_u, *, source="slider"):
        if source != "slider" or not isinstance(partial_u, dict) or not partial_u:
            raise ValueError("operator arm slider requires a partial axis command")
        self._send_manual_controls(partial_u)

    def home_controls(self):
        route = self._connection.motion_route()
        if self._robot_route(route):
            return self._send_robot_preset(route, self._service.home_control_goal)
        self._send_manual_controls(None)

    def extend_arm_controls(self):
        route = self._connection.motion_route()
        if self._robot_route(route):
            return self._send_robot_preset(route, self._service.extend_control_goal)
        return self._service.extend_arm_controls()

    def _send_robot_preset(self, route, goal):
        service = self._service
        with service._sim_reset_lock:
            if service.sim_reset_in_progress or service.state.controls_locked:
                raise RuntimeError('manual arm controls are locked')
            self._send_robot_manual(route, preset=goal)
            service.state.clear_ik_status()

    def _configure_manual_checker(self, library, hardware=None):
        self._predicted_manual = None
        try:
            mapping = self._service.control_mapping()
            profile = (ServoProfile(mapping) if hardware is None else
                       ServoProfile(mapping, hardware.arm_velocity, hardware.arm_acceleration))
            self._predicted_manual = PredictedManualCollision(self._manual_collision, profile, library)
        except (AttributeError, OSError, KeyError, TypeError, ValueError) as exc:
            # A missing Robot model or native ABI must not disable Sim.
            self._manual_failure = f'Robot manual collision checker unavailable ({str(exc)[:160]})'
            print(f'[pilot] {self._manual_failure}', flush=True)

    def _send_robot_manual(self, route, *, preset=None, partial_u=None):
        guard = self._predicted_manual
        started = time.monotonic()
        action = "button" if preset is not None else "slider"
        if guard is None:
            self._manual_report = route, dict(state='UNRESOLVED', action=action, cause='CHECKER',
                                              reason=self._manual_failure, elapsed_ms=0.)
            raise RuntimeError(self._manual_failure)
        guard.diagnostic = None
        try:
            if not self._connection.measured_arm_matches_route(route):
                raise StaleArmMeasurement('wait for measured arm feedback on the current Robot control route')
            if self._service._go2_arm_mount is None:
                raise StaleArmMeasurement('manual arm check needs the Go2 arm mount')
            target = self._checked_manual_target(guard, preset, partial_u, started+BUDGET_S)
        except Exception as exc:
            detail = guard.diagnostic if isinstance(exc, ArmClearanceViolation) else None
            if not detail:
                cause = 'TIMEOUT' if isinstance(exc, ManualBudgetExceeded) else 'INPUT'
                detail = dict(state='UNRESOLVED', cause=cause, reason=str(exc)[:160])
            self._manual_report = route, dict(detail, action=action,
                                              elapsed_ms=(time.monotonic()-started)*1000)
            raise
        result = dict(guard.diagnostic, action=action, elapsed_ms=(time.monotonic()-started)*1000)
        try:
            self._publish_manual(target, route, False, deadline=started+BUDGET_S)
        except ManualBudgetExceeded as exc:
            self._manual_report = route, dict(state='UNRESOLVED', action=action, cause='TIMEOUT',
                                              reason=str(exc), elapsed_ms=(time.monotonic()-started)*1000)
            raise
        except Exception as exc:
            # A transport error can occur after dispatch. Do not infer that the goal was dropped.
            self._manual_report = route, dict(result, cause='DISPATCH', reason=str(exc)[:160])
            raise
        self._manual_report = route, result

    def _checked_manual_target(self, guard, preset, partial_u, deadline):
        service = self._service
        raw = self._connection.trajectory_telemetry
        if (raw.get('q_source') != 'measured' or raw.get('go2_pose_source') != 'measured'
                or raw.get('go2_fallback') or raw.get('hardware_read_failures') or raw.get('read_error')):
            raise StaleArmMeasurement('manual arm check needs measured arm and Go2 pose')
        host, start, world, body = self._manual_feedback()
        for value in (host.go2_vel, host.go2_base_lin_vel_body, host.go2_base_ang_vel):
            if np.shape(value) != (3,) or not np.isfinite(value).all():
                raise StaleArmMeasurement('invalid Go2 velocity feedback')
        # Preserve untouched axes during a drag. Only the measured pose and
        # the resulting target define the predicted path.
        goal = preset() if preset else service.partial_control_goal(
            partial_u, reference_q=service.client.last_commanded_q or host.q)
        target = q_values(goal)
        velocity = self._connection.measured_arm_velocity
        if preset is not None:
            guard.require_path(start, target, world, body, velocity=velocity, deadline=deadline)
        else:
            keys = {str(key).strip().lower() for key in partial_u}
            edited = [key in keys for key in ('linear', 'roll', 's1', 's2')]
            target = guard.slider_target(start, target, world, body, edited,
                                         velocity=velocity, deadline=deadline)
        if time.monotonic() >= deadline:
            raise ManualBudgetExceeded('manual arm check timed out')
        return target

    def _robot_route(self, route):
        return self._connection.manual_target_role(route) == "robot"

    def send_claw_command(self, *, closed: bool) -> None:
        route = self._connection.motion_route()
        if not self._robot_route(route):
            return self._service.send_claw_command(closed=closed)
        # Just like a slider edit, never replay a manual click after reconnect.
        with self._service._sim_reset_lock:
            if self._service.sim_reset_in_progress or self._service.state.controls_locked:
                raise RuntimeError('manual arm controls are locked')
            sample = self._arm_trajectory._measured_state()
            if sample.safety_fault:
                raise RuntimeError(sample.safety_fault)
            self._connection.send_manual_arm(
                dict(command='target', source='target', claw_closed=bool(closed)), route)

    def _supports_timed_home(self,route):
        from elesim_protocol.timed_arm import HOME_CAPABILITY
        return any(d.get('endpoint_id')==route[0] and d.get('role')=='sim' and
                   HOME_CAPABILITY in d.get('capabilities',()) for d in self._connection.endpoints)

    def _prepare_mobile_home(self, pool, snapshot, goal, observed):
        from .robot.arm.timed_home import prepare_home_proofs
        measured = self._manual_feedback(snapshot)
        profile = dict(self._connection.trajectory_telemetry['physics_profile'])
        return pool.submit(prepare_home_proofs, self._arm_trajectory, self._manual_collision,
                           measured, goal, profile, observed)

    def _timed_home(self, goal, send, observed=None, previous=None, pool=None, return_via=None, mobile_snapshot=None,
                    proofs=None):
        from elesim_pilot.robot.arm.timed_home import run_home
        telemetry=self._connection.trajectory_telemetry
        feedback = self._manual_feedback if mobile_snapshot is None else lambda: self._manual_feedback(mobile_snapshot())
        return run_home(self._arm_trajectory,self._manual_collision,feedback,
                        goal,telemetry['physics_profile'],send,
                        lambda:self._connection.trajectory_telemetry.get('timed_arm',{}),
                        observed=observed,previous=previous,pool=pool,return_via=return_via,proofs=proofs)

    def _send_manual_controls(self, partial_u):
        home = partial_u is None
        service = self._service
        with service._sim_reset_lock:
            if service.sim_reset_in_progress or service.state.controls_locked:
                raise RuntimeError('manual arm controls are locked')
            route = self._connection.motion_route()
            if not home and self._robot_route(route):
                return self._send_robot_manual(route, partial_u=partial_u)
            prior = service.client.last_commanded_q
            previous = None if prior is None else q_values(prior)
            if home and self._supports_timed_home(route):
                try:
                    self._manual_feedback()
                except StaleArmMeasurement:
                    # Connected Sim still owes a matching arm/base sample.
                    # The timed executor performs this check before dispatch.
                    pass
                target = q_values(service.home_control_goal())
                def send(command):
                    payload = dict(command='target', source='slider', timed_arm=command)
                    self._home_payload = payload
                    try:
                        self._connection.send_manual_arm(payload, route)
                    finally:
                        self._home_payload = None
                pool = self._mobile.ports.pool if self._mobile is not None else None
                search=self._timed_home(target,send,previous=previous,pool=pool)
                self._home_return=_HomeReturn(route,search,time.monotonic()+180.,timed=True)
                service.state.set_ik_status(True,False,False,0.,'Preparing continuous Home')
                return
            host, start, world, body = self._manual_feedback()
            goal = service.home_control_goal() if home else service.partial_control_goal(
                partial_u, reference_q=prior or host.q)
            target = q_values(goal)
            guard = self._manual_collision
            try:
                guard.require_path(start, target, world, body, previous=previous)
            except ValueError:
                if not home:
                    raise
                # A detour cannot repair a colliding start or finish.
                for endpoint in (start, target):
                    guard.require_path(endpoint, endpoint, world, body)
                from elesim_pilot.robot.arm.return_path import compact_home_path, home_world_boxes, plan_home_detour
                search = plan_home_detour(guard, start, target, world, body, previous)
                run = _HomeReturn(route, search, time.monotonic()+30.)
                if self._arm_trajectory.resident_available:
                    def certified_home():
                        run.waiting_for_planner = True
                        points = yield from self._arm_trajectory.resident_home_path(start, target)
                        run.waiting_for_planner = False
                        steps = return_path.home_waypoints(start, points[1:], target)
                        before = len(steps)
                        run.world_boxes = home_world_boxes(self._arm_trajectory.world_path)
                        preflight = HomePreflightCollision(guard, world, body)
                        indices = yield from compact_home_path(
                            preflight, start, steps, world, body, previous, run.world_boxes)
                        preflight.record_ranges = False
                        left = start
                        for index, right in enumerate(steps):
                            preflight.require_path(left, right, world, body, previous=previous if index == 0 else None)
                            left = right
                            yield None
                        del preflight
                        run.pending = deque(indices)
                        print(f"[pilot] cuRobo Home admitted {len(indices)} of {before} waypoints", flush=True)
                        yield steps
                    run.search = certified_home()
                    run.deadline = time.monotonic()+180.
                self._home_return = run
                service.state.set_ik_status(True, False, False, 0., 'Searching for a Home route')
                return
            self._publish_manual(target, route, home)
            if home:
                service.state.clear_ik_status()
                print('[pilot] Home preset sent once; arrival unconfirmed', flush=True)

    def _manual_feedback(self, paired=None):
        service = self._service
        host = self._arm_trajectory._measured_state()
        if host.safety_fault:
            raise RuntimeError(host.safety_fault)
        stamp = self._connection.trajectory_telemetry.get('measurement_time_s')
        if paired is not None and (paired['joint']['stamp'] != stamp
                                   or paired['base']['stamp'] != host.go2_base_timestamp_s):
            # The motion certificate can only use the same latest measured
            # pair admitted by the mobile source, age and coherence checks.
            raise StaleArmMeasurement('Home arm/base feedback changed during pairing')
        mount = service._go2_arm_mount
        body_from_arm = None
        if mount is not None:
            if (host.go2_base_pos is None or host.go2_base_rpy is None or stamp is None
                    or not abs(host.go2_base_timestamp_s - stamp) <= .35):
                raise StaleArmMeasurement('manual arm check needs fresh Go2 body pose')
            commanded = max(map(abs, host.go2_vel))
            linear = None if host.go2_base_lin_vel_body is None else float(np.linalg.norm(host.go2_base_lin_vel_body))
            angular = None if host.go2_base_ang_vel is None else float(np.linalg.norm(host.go2_base_ang_vel))
            if linear is None or angular is None or commanded > 1e-4 or linear > .01 or angular > .05:
                from .robot.arm.timed_home import HomeBodyMoving
                raise HomeBodyMoving(f'stop Go2 before a manual arm move (command={host.go2_vel}, '
                                   f'linear_m_s={linear}, angular_rad_s={angular}, '
                                   f'body_timestamp_s={host.go2_base_timestamp_s})')
            body_from_arm = mount.arm_base_world_transform((0.,)*3, (0.,)*3)
        world_from_arm = base_world_transform_from_context(service._ik_context_for_host(host))
        start = measured_planning_start(q_values(host.q), self._manual_collision.bounds)
        return host, start, world_from_arm, body_from_arm

    def _publish_manual(self, target, route, home, *, deadline=None):
        measured = self._arm_trajectory._measured_state()
        state = self._service.state
        # Automated aim/grasp routines also use "slider". Only operator
        # actions on a physical route may request one servo-profile move.
        robot = self._robot_route(route)
        if robot and measured.safety_fault:
            raise RuntimeError(measured.safety_fault)
        payload = dict(command='target', source='manual_arm' if robot else 'slider', q=target.tolist())
        if home and not robot:
            payload.update(target=[state.target_x, state.target_y, state.target_z],
                           target_dir=[state.target_vx, state.target_vy, state.target_vz])
        self._home_payload = payload
        try:
            self._connection.send_manual_arm(payload, route, deadline=deadline)
        finally:
            self._home_payload = None
        state.set_q(*target)

    def _cancel_home(self, reason, *, release=True):
        run, self._home_return = self._home_return, None
        if run is not None:
            try:
                run.search.close()
            except RuntimeError:
                # The route may already be gone or a torque-off may be pending.
                # The local executor also stops on lease/keepalive expiry.
                pass
            self._service.state.set_ik_status(False, False, True, 0., str(reason))
            if release and (run.timed or run.target is not None):
                self._connection.release_trajectory_route(run.route)

    def _home_allows_motion(self, payload):
        if payload.get('command') in {'estop', 'torque_off'}:
            self._cancel_home(payload['command'], release=False)
            return True
        return self._home_return is None or payload is self._home_payload

    def tick_home(self):
        run = self._home_return
        if run is None:
            return
        try:
            if (self._connection.motion_route() != run.route
                    or self._connection.desired_target != run.route[0]
                    or self._service.sim_reset_in_progress or self._service.state.controls_locked):
                raise RuntimeError('Home return lost its control route')
            if time.monotonic() > run.deadline:
                raise RuntimeError('Home return timed out')
            if run.timed:
                try:next(run.search)
                except StopIteration:
                    self._home_return=None
                    self._service.state.clear_ik_status()
                    goal = q_values(self._service.home_control_goal())
                    self._service.client.remember_trajectory_q(goal.tolist())
                    self._service.state.set_q(*goal)
                return
            if run.steps is None:
                try:
                    # Share one short time slice across cheap certificates.
                    budget_end = time.monotonic() + .008
                    while True:
                        run.steps = next(run.search)
                        if run.waiting_for_planner or run.steps is not None or time.monotonic() >= budget_end:
                            break
                except StopIteration:
                    raise RuntimeError('No certified Home detour found') from None
                if run.steps is None:
                    return
            received = self._connection.telemetry_received_at
            if run.target is None and (received is None or time.monotonic()-received > .35):
                # Planning may span telemetry bursts. No setpoint has been sent.
                return
            host, start, world, body = self._manual_feedback()
            if not host.reply_ok:
                raise RuntimeError(host.reply_reason or 'Home command rejected')
            if run.target is not None:
                stamp = self._connection.trajectory_telemetry.get('measurement_time_s')
                if (received <= run.sent_at or stamp is None or not np.isfinite(stamp)
                        or (run.measurement_stamp is not None and stamp <= run.measurement_stamp)):
                    return
                if np.any(abs(q_values(host.q) - run.target) > self._manual_collision.geometry.arm.uncertainty):
                    return
            if run.pending is None:
                run.pending = deque(range(len(run.steps)))
            if not run.pending:
                self._home_return = None
                self._service.state.clear_ik_status()
                return
            index = run.pending[0]
            target = run.steps[index]
            previous = self._service.client.last_commanded_q
            previous = None if previous is None else q_values(previous)
            prepared = run.prepared
            run.prepared = None
            reuse = prepared is not None and prepared.covers(index, start, previous, world, body)
            if not reuse and (index > run.last_sent + 1 or index <= run.retry_end):
                try:
                    return_path.require_home_shortcut(self._manual_collision, start, target, world, body, previous, run.world_boxes)
                except ValueError:
                    if index == run.last_sent + 1:
                        raise
                    middle = (run.last_sent + index) // 2
                    run.pending.appendleft(middle)
                    run.retry_end = max(run.retry_end, index)
                    print(f"[pilot] Home retry original waypoint {middle + 1} before {index + 1}", flush=True)
                    return
            elif not reuse:
                self._manual_collision.require_path(start, target, world, body, previous=previous)
            self._publish_manual(target, run.route, True)
            run.last_sent = run.pending.popleft()
            run.target = target
            run.measurement_stamp = self._connection.trajectory_telemetry.get('measurement_time_s')
            run.sent_at = time.monotonic()
            run.deadline = run.sent_at + 120.
            self._service.state.set_ik_status(True, False, False, 0., 'Returning to Home')
            if run.pending and run.world_boxes is not None:
                next_index = run.pending[0]
                try:
                    run.prepared = return_path.PreparedHomeStep.check(
                        self._manual_collision, next_index, target, run.steps[next_index],
                        world, body, run.world_boxes)
                except ValueError:
                    # A smaller sweep from the eventual measured arrival may still be safe.
                    pass
        except (RuntimeError, ValueError) as exc:
            print(f"[pilot] Home return stopped: {exc}", flush=True)
            self._cancel_home(exc)

    def require_sim_route(self, expected):
        link = self._connection
        route = link.motion_route()
        if (not link.sim_only_target or not link.sim_only_boot or not link.motion_targets
                or expected != [link.sim_only_target, link.sim_only_boot]
                or tuple(expected) != route[:2] or not route[2]):
            raise RuntimeError("requires --sim-only Pilot with the exact active Sim boot and lease")

    def guard_operator_intent(self, operation, name):
        if self._home_return is not None and operation != 'view_snapshot':
            if operation == 'service_call' and name in {'torque_off', 'reset_simulation', 'cancel_arm_trajectory'}:
                self._cancel_home(name, release=name != "torque_off")
            else:
                raise RuntimeError('Home return in progress')
        if self._mobile is not None:
            owned = self._mobile.active
            self._mobile.guard_operator(operation, name)
            if owned:
                return
        if self._object_scan is not None:
            self._object_scan.guard_operator(operation, name)
        if self._arm_trajectory is not None:
            self._arm_trajectory.guard_operator(operation, name)

    def plan_arm_to_target(self):
        return self._arm_trajectory.plan_arm_to_target()

    def start_ik_solve(self):
        # Legacy operator intent may prepare a path, never execute it.
        return self.plan_arm_to_target()

    def execute_arm_trajectory(self, plan_id, robot_hug_diameter=None):
        if robot_hug_diameter is None:
            return self._arm_trajectory.execute_arm_trajectory(plan_id)
        return self._arm_trajectory.execute_arm_trajectory(plan_id, robot_hug_diameter)

    def save_arm_trajectory(self, name, completion_id):
        return self._arm_trajectory.save_arm_trajectory(name, completion_id)

    def load_arm_trajectory(self, identifier):
        return self._arm_trajectory.load_arm_trajectory(identifier)

    def cancel_arm_trajectory(self):
        return self._arm_trajectory.cancel_arm_trajectory()

    def attach_mock_hug(self, coordinator: MockHugCoordinator) -> None:
        self._mock_hug = coordinator

    def compute_mock_hug(self) -> dict[str, object]:
        if self._mock_hug is None:
            raise RuntimeError("mock hug coordinator is not initialized")
        self._require_sim_target()
        return self._mock_hug.compute()

    def execute_mock_hug(self, solution_id: str) -> dict[str, object]:
        if self._mock_hug is None:
            raise RuntimeError("mock hug coordinator is not initialized")
        self._require_sim_target()
        return self._mock_hug.execute(solution_id)

    def _require_sim_target(self) -> None:
        self.mock_hug_execution_context()

    def mock_hug_execution_context(self) -> tuple[str, str, str]:
        target = str(self._connection.active_target)
        descriptor = next(
            (
                value
                for value in self._connection.endpoints
                if str(value.get("endpoint_id", "")) == target
            ),
            None,
        )
        capabilities = () if descriptor is None else tuple(descriptor.get("capabilities", ()))
        boot_id = "" if descriptor is None else str(descriptor.get("instance_id", ""))
        lease_id = str(self._connection.lease_id)
        if (
            not target
            or descriptor is None
            or str(descriptor.get("role", "")) != "sim"
            or CAPABILITY_SIM_MOCK_HUG not in capabilities
            or not boot_id
            or not lease_id
        ):
            raise RuntimeError("mock hug requires a capable exact Sim boot and motion lease")
        return target, boot_id, lease_id

    def __getattr__(self, name):
        return getattr(self._service, name)

    def select_endpoint(self, target_id: str) -> None:
        self._connection.select_target(target_id)

    @property
    def imu_models(self) -> list[dict[str, object]]:
        return self._imu_models.list_models()

    def imu_model_status(self) -> dict[str, object]:
        return self._connection.imu_model_status()

    def select_imu_model(self, model_id: str) -> dict[str, object]:
        model = self._imu_models.get(model_id)
        return self._connection.select_imu_model(model.command_payload())

    def configure_target_stream(self, descriptor: dict) -> None:
        if self._slam:
            self._slam.bind(None)
        self._close_rgbd_relays()
        streams = descriptor.get("streams", {})
        raw_stream = streams.get("rgbd") if isinstance(streams, dict) else None
        if not isinstance(raw_stream, dict):
            if self._slam:
                self._bind_mapping_source(descriptor, "", "")
            return
        stream = MediaStreamDescriptor.from_dict(raw_stream)
        if stream.transport != MEDIA_TRANSPORT_DDS or stream.media_kind != MEDIA_KIND_RGBD:
            raise ValueError("target rgbd stream must be a DDS RGB-D topic")
        source_topic = str(stream.endpoint)
        broker_topic = self._rgbd_broker_topic or source_topic
        source_format = str(stream.format or "raw-rgbd-v1")
        consumer_format = source_format
        if source_topic != broker_topic:
            self._rgbd_relay = DdsRgbdRelay(
                source_topic,
                broker_topic,
                source_format=source_format,
                endpoint_id=self._connection.pilot_id,
                settings=self._dds_settings,
                expected_source_id=str(descriptor.get("endpoint_id", "")),
                expected_boot_id=str(descriptor.get("instance_id", "")),
            )
            self._rgbd_relay.start()
            consumer_format = "encoded-rgbd-v1"
            print(
                f"[pilot_agent] RGBD relay source={source_topic} broker={broker_topic} "
                f"format={source_format}"
            )
        if self._rgbd_left_preview_topic and source_topic != self._rgbd_left_preview_topic:
            self._rgbd_left_preview_relay = DdsRgbdRelay(
                source_topic,
                self._rgbd_left_preview_topic,
                source_format=source_format,
                endpoint_id=f"{self._connection.pilot_id}-rgbd-left-preview",
                settings=self._dds_settings,
                expected_source_id=str(descriptor.get("endpoint_id", "")),
                expected_boot_id=str(descriptor.get("instance_id", "")),
                strip_depth=True,
            )
            self._rgbd_left_preview_relay.start()
            print(
                f"[pilot_agent] RGB-D left preview source={source_topic} "
                f"broker={self._rgbd_left_preview_topic} depth=omitted"
            )
        right_broker_topic = ""
        raw_right_stream = streams.get("rgbd_right")
        if isinstance(raw_right_stream, dict):
            right_stream = MediaStreamDescriptor.from_dict(raw_right_stream)
            if (
                right_stream.transport != MEDIA_TRANSPORT_DDS
                or right_stream.media_kind != MEDIA_KIND_RGBD
            ):
                raise ValueError("target rgbd_right stream must be a DDS RGB-D topic")
            right_source_topic = str(right_stream.endpoint)
            right_broker_topic = self._rgbd_right_broker_topic or right_source_topic
            right_format = str(right_stream.format or "raw-rgbd-v1")
            if right_source_topic != right_broker_topic:
                self._rgbd_right_relay = DdsRgbdRelay(
                    right_source_topic,
                    right_broker_topic,
                    source_format=right_format,
                    endpoint_id=f"{self._connection.pilot_id}-rgbd-right",
                    settings=self._dds_settings,
                    expected_source_id=str(descriptor.get("endpoint_id", "")),
                    expected_boot_id=str(descriptor.get("instance_id", "")),
                )
                self._rgbd_right_relay.start()
                print(
                    f"[pilot_agent] RGB-D right relay source={right_source_topic} "
                    f"broker={right_broker_topic} format={right_format}"
                )
        current = self._service._perception_cfg
        updated = replace(
            current,
            mode="sim",
            provider="local",
            run_local=True,
            sim_camera_topic=broker_topic,
            sim_camera_dds_settings=self._dds_settings,
            sim_camera_source_id=str(descriptor.get("endpoint_id", "")),
            sim_camera_source_boot_id=str(descriptor.get("instance_id", "")),
            sim_camera_wire_format=consumer_format,
        )
        self._service.update_perception_config(updated)
        if self._slam:
            self._bind_mapping_source(descriptor, broker_topic, right_broker_topic)
        print(
            f"[pilot_agent] RGBD source={stream.endpoint} "
            f"target={descriptor.get('endpoint_id', '')} transport=DDS"
        )

    def _bind_mapping_source(self, descriptor, broker_topic, right_broker_topic):
        from .slam.laser import LidarSource
        from .slam.session import Route
        from .slam.source import BrokerSource, available_modes

        modes = available_modes(descriptor)
        if not modes:
            return
        if "lidar" in modes and "rgbd" in modes and broker_topic:
            modes += ("lidar_inspection",)
        identity = (descriptor['endpoint_id'], descriptor['instance_id'], descriptor['role'])

        def open_source(mode):
            args = dict(role=identity[2], wrist_digest=self._slam.wrist.digest)
            left = self._rgbd_left_preview_topic or broker_topic
            if mode == "lidar_inspection":
                return LidarSource(broker_topic, self._dds_settings, *identity[:2], inspection=True, **args)
            if mode == "lidar":
                return LidarSource(left if "rgbd" in modes else "", self._dds_settings,
                                   *identity[:2], **args)
            return BrokerSource(left if mode == "stereo" else broker_topic, self._dds_settings,
                                *identity[:2], right_topic=right_broker_topic if mode == "stereo" else "",
                                **args)

        self._slam.bind(Route(*identity, modes, open_source))

    def close(self) -> None:
        if self._slam:
            self._slam.close()
        self._close_rgbd_relays()

    def target_lost(self) -> None:
        self._manual_report = None
        if self._slam:
            self._slam.bind(None)
        self._close_rgbd_relays()

    def _close_rgbd_relays(self) -> None:
        if self._rgbd_relay is not None:
            self._rgbd_relay.close()
            self._rgbd_relay = None
        if self._rgbd_right_relay is not None:
            self._rgbd_right_relay.close()
            self._rgbd_right_relay = None
        if self._rgbd_left_preview_relay is not None:
            self._rgbd_left_preview_relay.close()
            self._rgbd_left_preview_relay = None

    @property
    def available_endpoints(self):
        candidates = {d['endpoint_id']: d for d in self._connection.motion_targets}
        peers = {d['endpoint_id']: d for d in self._connection.endpoints}
        for endpoint_id, descriptor in candidates.items():
            peers.setdefault(endpoint_id, descriptor)
        return [{**d, 'control_selectable': endpoint_id in candidates}
                for endpoint_id, d in peers.items()]

    @property
    def active_endpoint(self) -> str:
        return str(self._connection.active_target)


def _run() -> None:
    from elesim_pilot.pick.mock_hug import MockHugCoordinator

    parser = argparse.ArgumentParser(description="EleSim control computation agent")
    parser.add_argument("--config", default=str(_CONFIG_ROOT / "config.yaml"))
    parser.add_argument("--mode", default=None, help="select a profile from the application YAML")
    parser.add_argument("--runtime-config", default=str(_CONFIG_ROOT / "runtime.yaml"))
    parser.add_argument("--id", default="")
    parser.add_argument("--target", default="")
    parser.add_argument("--sim-only", action="store_true",
                        help="pin the configured Sim endpoint and its first boot, never select Robot")
    parser.add_argument("--scan-models", default="", help="Pilot-local scan model API 1 YAML")
    parser.add_argument("--scan-output-root", default="", help="immutable scene exchange root; defaults to XDG cache/scene-imports")
    parser.add_argument("--trajectory-dir", default=os.environ.get("ELESIM_TRAJECTORY_DIR", ""))
    parser.add_argument("--residual-calibration", default=os.environ.get("ELESIM_RESIDUAL_CALIBRATION", ""))
    parser.add_argument("--residual-log", default="")
    args = parser.parse_args()
    bundle = load_app_config(args.config, mode=args.mode)
    role = load_runtime_role_config(args.runtime_config)
    if role.role != "pilot":
        raise ValueError(f"runtime role must be pilot, got {role.role!r}")
    pilot_id = str(args.id).strip() or role.endpoint_id
    target_id = str(args.target).strip() or role.active_target
    link = ControlClient(cfg=bundle.mapping_config)
    connection = PilotConnection(
        pilot_id=pilot_id,
        mapping=bundle.mapping_config,
        initial_target=target_id,
        sim_only=args.sim_only,
        state_sink=link,
        dds_settings=role.dds,
        rgbd_topic=str(
            ((role.rgbd or {}).get("wire") or {}).get("topic", "")
        ),
        rgbd_right_topic=str(
            ((role.rgbd or {}).get("wire") or {}).get("right_topic", "")
        ),
    )
    link.attach_sender(connection.submit)
    runtime = build_control_runtime(args.config, link, mode=args.mode)
    facade = _ControlFacade(
        runtime.service,
        connection,
        dds_settings=role.dds,
        imu_model_directory=Path(args.config).resolve().parent / "imu_models",
        rgbd_broker_topic=str(
            ((role.rgbd or {}).get("wire") or {}).get("topic", "")
        ),
        rgbd_right_broker_topic=str(
            ((role.rgbd or {}).get("wire") or {}).get("right_topic", "")
        ),
        rgbd_left_preview_topic=str(
            ((role.rgbd or {}).get("wire") or {}).get("left_preview_topic", "")
        ),
    )
    simulation_sync = SimulationWorkflowSync(runtime.service)
    directory = Path(args.config).resolve().parent
    storage = Path(os.environ.get("XDG_STATE_HOME", Path.home()/".local/state"))
    trajectory = ArmTrajectory(connection, runtime.service, runtime.state,
        store_dir=args.trajectory_dir or storage/"elesim"/role.dds.system_id/pilot_id/"trajectories",
        model_dir=directory / bundle.ik_config.curobo_model,
        world_path=(directory / bundle.ik_config.curobo_world) if bundle.ik_config.curobo_world else None)
    facade._manual_collision = ManualArmCollision(trajectory.model_dir)
    facade._configure_manual_checker(MANUAL_LIBRARY, bundle.hardware_config)
    facade._arm_trajectory = trajectory
    mock_hug = MockHugCoordinator(
        link,
        lambda: simulation_sync.latest,
        lambda: SimQ(
            float(runtime.state.linear),
            float(runtime.state.roll),
            float(runtime.state.theta1),
            float(runtime.state.theta2),
        ),
        mapping=bundle.mapping_config,
        execution_context=facade.mock_hug_execution_context,
    )
    facade.attach_mock_hug(mock_hug)
    object_scan = LiveScan(connection, runtime.service, runtime.state,
        simulation_status=lambda: simulation_sync.latest,
        models_path=(Path(args.scan_models).expanduser().absolute() if args.scan_models
                     else directory/'scan.integrated.yaml'),
        model_dir=(directory/bundle.ik_config.curobo_model).resolve(),
        hand_eye=bundle.sim_config.hand_eye_config,
        output_root=(Path(args.scan_output_root).expanduser().absolute() if args.scan_output_root
                     else default_scene_output_root()),
        other_busy=lambda: trajectory.active or mock_hug.running or
            (facade._mobile is not None and facade._mobile.active and facade._mobile.phase != 'scan'))
    facade._object_scan = object_scan
    mount = runtime.service._go2_arm_mount
    if mount is not None and bundle.sim_config.camera_profile == 'zed_mini':
        from .slam.geometry import Wrist
        from .slam.session import SlamSession
        plate = mount.arm_base_world_transform((0., 0., 0.), (0., 0., 0.))
        wrist = Wrist(trajectory.model_dir.parents[1]/'arm/default.json', object_scan.hand_eye, plate)
        facade._slam = SlamSession(object_scan.output_root, wrist)
        simulation_sync.add_cancel_callback(facade._slam.cancel)
    facade._hug_model_root = trajectory.model_dir.parents[2] / 'policies/hug-d100'
    from elesim_pilot.mobile_manipulation.runtime import SimPorts
    from elesim_pilot.mobile_manipulation.coordinator import Coordinator
    from elesim_pilot.mobile_manipulation.contracts import Settings
    import yaml
    mobile_config = directory/'mobile_manipulation.yaml'
    mobile_settings = Settings(**(yaml.safe_load(mobile_config.read_text()) if mobile_config.is_file() else {}))
    mobile_ports = SimPorts(connection, runtime.service, runtime.state, object_scan,
        simulation_status=lambda: simulation_sync.latest, model_root=facade._hug_model_root,
        settings=mobile_settings)
    mobile_ports.see_segments = trajectory.see_segments
    mobile_ports.home_executor = facade._timed_home
    mobile_ports.prepare_home = facade._prepare_mobile_home
    mobile_ports.can_time_home = facade._supports_timed_home
    mobile = Coordinator(mobile_ports, settings=mobile_settings, clock=time.monotonic)
    facade._mobile = mobile

    def _telemetry(payload, **source):
        if facade._slam:
            facade._slam.accept_telemetry(payload, **source)
        runtime.service.accept_floor_telemetry(payload, **source)
        object_scan.accept_telemetry(payload, **source)
        mobile_ports.accept_telemetry(payload, **source)

    def _control_tick():
        facade.tick_home()
        trajectory.tick()
        object_scan.tick()
        mobile.tick()

    def _closing():
        if facade._slam:
            facade._slam.cancel("Pilot stopping")
        facade._cancel_home("Pilot stopping")
        if mobile.active:
            mobile.cancel('Pilot stopping')
        trajectory.cancel_arm_trajectory()
        object_scan.request_cancel('Pilot stopping')
        object_scan.tick()

    connection.telemetry_observer = _telemetry
    connection.control_tick = _control_tick
    connection.motion_guard = lambda payload: facade._home_allows_motion(payload) and mobile.allow_motion(payload) and trajectory.allow_motion(payload) and object_scan.allow_motion(payload)
    connection.on_closing = _closing
    simulation_sync.add_cancel_callback(object_scan.request_cancel)
    simulation_sync.add_cancel_callback(mock_hug.cancel)
    simulation_sync.add_cancel_callback(lambda reason: mobile.request_cancel(reason) if mobile.active else None)
    def _target_changed(target: str) -> None:
        simulation_sync.clear("simulation target changed")
        if not str(target).strip():
            facade.target_lost()

    connection.on_target_changed = _target_changed
    recorder = None
    if args.residual_calibration or args.residual_log:
        from elesim_pilot.residual_monitor import Calibration, ResidualRecorder, attach_residual_monitor
        calibration = Calibration.load(Path(args.residual_calibration).expanduser()) if args.residual_calibration else None
        recorder = ResidualRecorder(args.residual_log) if args.residual_log else None
        attach_residual_monitor(connection, runtime.service, calibration=calibration, recorder=recorder)
    dispatcher = OperatorDispatcher(runtime.state, facade)
    connection.on_target_selected = facade.configure_target_stream
    connection.operator_handler = dispatcher.handle
    connection.simulation_status_handler = simulation_sync.accept
    trajectory.start_resident_planner()
    connection.start()
    print(
        f"[pilot_agent] DDS system={role.dds.system_id} "
        f"domain={role.dds.domain_id} target={target_id}"
    )
    try:
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        mobile.request_cancel('Pilot stopping')
        object_scan.close()
        trajectory.request_cancel()
        mock_hug.close()
        simulation_sync.close()
        runtime.service.close()
        connection.close()
        if recorder is not None:
            recorder.close()
        mobile_ports.close()
        # Target callbacks also own these relays. Join their caller before
        # releasing media endpoints from the main thread.
        facade.close()


def main() -> None:
    with graceful_sigterm():
        configure_tracing("elesim-pilot-agent", local_log=True)
        try:
            with span(
                "elesim_pilot.main.main",
                attributes={
                    "code.function.name": "elesim_pilot.main.main",
                    "elesim.flow.id": "pilot.lifecycle",
                },
            ):
                _run()
        finally:
            shutdown_tracing()


if __name__ == "__main__":
    main()
