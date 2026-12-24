"""One operator and one pinned motion target per exhibition graph."""
from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, replace

from elesim_protocol import (
    CAPABILITY_GO2_SIT, CAPABILITY_MOTION_GO2, ControlU, OperatorViewSnapshot, control_u_to_sim_q,
    linear_motor_u_limit, sim_q_to_control_u,
)
from elesim_protocol.demo import (
    AXES, DEMO_CONTROL, MEASURED_ARM, SIM_CAPABILITY, SIM_SYSTEM, STOP_ACTIONS,
    SPORT_CAPABILITY, TICKET_TTL_S, DemoCommand, require_arm_profile,
)
from elesim_protocol.payloads import OperatorIntentRequest

from .connection import PilotConnection
from .demo_cycle import require_currents
from .main import _ControlFacade
from .operator import current_request_id
from .pick import PanelState
from .robot.arm.iklib.kinematics import with_base_world_transform
from .robot.arm.manual_collision import ManualArmCollision
from .robot.arm.mounts.go2_mount import Go2ArmMount
from .robot.arm.predicted_manual import BUDGET_S, LIBRARY
from .robot_hug import require_measurements


class DemoConnection(PilotConnection):
    """There is no automatic fallback between the Robot and Sim-only graphs."""

    def __init__(self, *, ui_id, **kwargs):
        super().__init__(**kwargs)
        if not self.desired_target or not ui_id:
            raise ValueError("Demo requires explicit Robot and UI endpoints")
        self.motion_id = self.desired_target
        self.sim_only = getattr(self.dds_settings, "system_id", "") == SIM_SYSTEM
        self.ui_id = ui_id
        self.operator_boot = ""
        self._sample_boot = ""
        self._sample_high_water = -1.
        self._robot_fault = ""

    def robot_fault(self, route):
        # The demo has no fault-clear command. A lease change on the same
        # Robot boot must not turn a latched stop into a generic timeout.
        if not self.sim_only and route[:2] == (self.motion_id, self._sample_boot):
            return self._robot_fault
        return ""

    @property
    def motion_targets(self):
        if self.sim_only:
            return [peer for peer in self.endpoints if peer.get("role") == "sim"
                    and peer.get("endpoint_id") == self.motion_id == "sim-default"
                    and {SIM_CAPABILITY, "simulation.timed_arm.v1"} <= set(peer.get("capabilities", ()))]
        return [peer for peer in self.endpoints if peer.get("role") == "robot"
                and peer.get("endpoint_id") == self.motion_id
                and MEASURED_ARM in peer.get("capabilities", ())
                and ("demo.fixture.v1" in peer.get("capabilities", ()))
                == (getattr(self.dds_settings, "system_id", "") == "elesim_demo_trial")]

    def feedback_matches(self, route):
        if not self.sim_only:
            return self.measured_arm_matches_route(route)
        return (all(route) and self._arm_frame_route == route and self._measurement_stamp is not None
                and self.telemetry_received_at is not None
                and self.trajectory_telemetry.get("q_source") == "simulated")

    def _motion_payload(self, payload):
        if payload.get("command") in {"estop", "torque_off"}:
            return payload
        if fault := self.robot_fault(self.motion_route()):
            raise RuntimeError(fault)
        if (len(self.motion_targets) != 1 or self._measurement_stamp is None
                or self.trajectory_telemetry.get("measurement_monotonic_s") != self._measurement_stamp
                or not self.feedback_matches(self.motion_route())):
            raise RuntimeError("Missing current demo target measurement")
        return payload if self.sim_only else dict(payload, demo_sample_s=self._measurement_stamp)

    def _request_desired_target(self, endpoint, *, now=None):
        if len(self.motion_targets) == 1 and self.desired_target == self.motion_id:
            super()._request_desired_target(endpoint, now=now)

    def emergency_stop(self):
        # Robot accepts an emergency stop without an active motion lease.
        if (threading.get_ident() != self._connection_thread_ident or not self._active_endpoint
                or self.active_target != self.motion_id or len(self.motion_targets) != 1
                or not self.motion_route()[1]
                or not self._send_motion(self._active_endpoint, {"command": "estop"},
                                         allow_without_lease=True)):
            raise RuntimeError("Emergency stop not sent. Use the local stop")

    def _handle_envelope(self, endpoint, message):
        # PeerClient has already checked source role, boot and sequence.
        if message.message_type == "operator_intent":
            if message.source_id != self.ui_id or not message.source_boot_id:
                return
            self.operator_boot = message.source_boot_id
        if message.message_type in {"target_selected", "telemetry"}:
            if message.source_id != self.motion_id:
                return
        if message.message_type == "telemetry":
            route = (message.source_id, message.source_boot_id, message.lease_id)
            if not all(route) or route != self.motion_route():
                return
            if message.source_boot_id != self._sample_boot:
                self._sample_boot, self._sample_high_water = message.source_boot_id, -1.
                self._robot_fault = ""
            raw = message.payload or {}
            # A hardware trip stops sampling. Its reason can arrive with a
            # repeated stamp, even on a new lease. Never admit that pose as
            # fresh feedback in order to display the stop.
            fault = raw.get("safety_fault")
            if not self.sim_only and isinstance(fault, str) and fault and len(self.motion_targets) == 1:
                self._robot_fault = fault[:512]
            if self.sim_only and raw.get("q_source") != "simulated":
                self.telemetry_received_at = None
                return
            stamp = raw.get("measurement_monotonic_s")
            # Lease changes reset the velocity estimator. Never count a frame
            # already seen on this Robot boot as a first sample of the new lease.
            if (type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0
                    or stamp < self._sample_high_water
                    or (stamp == self._sample_high_water
                        and (self._arm_frame_route != route or
                             (self.sim_only and raw.get("q") != self.trajectory_telemetry.get("q")) or
                             (not self.sim_only and (self._measured_arm_q is None
                                                     or raw.get("q") != list(self._measured_arm_q)))))):
                self.telemetry_received_at = None
                self._measured_arm_q = self.measured_arm_velocity = None
                return
            self._sample_high_water = stamp
        super()._handle_envelope(endpoint, message)


class DemoArm:
    """Measured mount and motor mapping for the mounted manual checker."""

    sim_reset_in_progress = False

    def __init__(self, bundle, context, client):
        self.client = client
        self.state = PanelState()
        self._sim_reset_lock = threading.RLock()
        self._context = context
        self._mapping = bundle.mapping_config
        self._offsets = tuple(getattr(bundle.hardware_config, "u_offset_" + key) for key in AXES)
        spawn = bundle.spawn_config
        require_arm_profile(bundle.hardware_config, self._mapping)
        if any(self._offsets) or tuple(spawn.go2_mount_offset_m) != (.315, 0., .087):
            raise ValueError("Demo requires zero motor offsets and the fixed Go2 mount")
        self._go2_arm_mount = Go2ArmMount.from_context(
            use_go2=bundle.sim_config.use_go2, spawn_xyz=spawn.spawn_xyz,
            go2_spawn_height=spawn.go2_spawn_height, go2_spawn_euler_deg=spawn.go2_spawn_euler_deg,
            mount_offset_body_m=spawn.go2_mount_offset_m, ik_context=context)
        if self._go2_arm_mount is None:
            raise ValueError("Demo requires the measured Go2 arm mount")

    def _ik_context_for_host(self, host):
        if host.go2_base_pos is None or host.go2_base_rpy is None:
            raise RuntimeError("Missing measured Go2 pose")
        base = self._go2_arm_mount.arm_base_world_transform(host.go2_base_pos, host.go2_base_rpy)
        return with_base_world_transform(self._context, base)

    def control_mapping(self):
        return self._mapping

    def display(self, q):
        u = sim_q_to_control_u(q, self._mapping)
        return ControlU(*(getattr(u, "u_" + axis) - offset
                          for axis, offset in zip(AXES, self._offsets)))

    def _goal(self, values):
        u = ControlU(*(value + offset for value, offset in zip(values, self._offsets)))
        return control_u_to_sim_q(u, self._mapping)

    def home_control_goal(self):
        return replace(self._goal((240., 180., 10., 10.)), roll_rad=0.)

    def partial_control_goal(self, partial_u, *, reference_q):
        (axis, value), = partial_u.items()
        cfg = self._mapping
        limits = [(cfg.linear_u_min, linear_motor_u_limit(cfg)), (cfg.roll_u_min, cfg.roll_u_max),
                  (cfg.seg_u_min, cfg.seg_u_max), (cfg.seg_u_min, cfg.seg_u_max)]
        i = AXES.index(axis)
        if not limits[i][0] <= value <= limits[i][1]:
            raise ValueError("Motor angle outside configured travel")
        # Only convert the edited axis. Never feed measured sag into other goals.
        angles = [0.] * 4
        angles[i] = value
        goal = self._goal(angles)
        field = ("linear_m", "roll_rad", "theta1_rad", "theta2_rad")[i]
        return replace(reference_q, **{field: getattr(goal, field)})


@dataclass(frozen=True)
class _View:
    ticket: str
    created: float
    boot: str
    route: tuple[str, str, str]


class DemoControl(_ControlFacade):
    """One DDS thread owns all operations and observations of the active route."""

    def __init__(self, arm, connection, trajectory, hardware, *, wire, clock=time.monotonic,
                 library=LIBRARY, imu_models=None):
        super().__init__(arm, connection, dds_settings=connection.dds_settings,
                         imu_model_directory=imu_models,
                         rgbd_broker_topic=wire.get("topic", ""),
                         rgbd_right_broker_topic=wire.get("right_topic", ""),
                         rgbd_left_preview_topic=wire.get("left_preview_topic", ""))
        self._arm_trajectory = trajectory
        self._manual_collision = ManualArmCollision(trajectory.model_dir)
        self._configure_manual_checker(library, hardware)
        if self._predicted_manual is None:
            raise RuntimeError(self._manual_failure)
        # Manual intents are locked throughout preparation and execution.
        trajectory.mounted_guard = self._predicted_manual
        self._views = deque(maxlen=12)
        self._pending_reset = None
        self._sport_until = None
        self._clock = clock
        self._last_ui = None
        self._displayed_at = None
        self._owner = ""
        self._stopped_route = None
        self._view_route = None
        self._generation = ""
        connection.operator_handler = self.dispatch
        connection.control_tick = self.tick
        connection.motion_guard = trajectory.allow_motion
        connection.on_target_selected = self.configure_target_stream
        connection.on_target_changed = self.route_changed
        connection.on_closing = self.stopping

    def route_changed(self, target):
        self._pending_reset = None
        self._sport_until = None
        self._views.clear()
        self._view_route = None
        self._displayed_at = None
        if self._arm_trajectory.active or self._arm_trajectory.phase == "ready":
            self._arm_trajectory._cancel("Robot boot or lease changed")
        if not target:
            self.target_lost()

    def _measured(self, route):
        c = self._connection
        if fault := c.robot_fault(route):
            raise RuntimeError(fault)
        if (route == self._stopped_route or len(c.motion_targets) != 1
                or c.manual_target_role(route) != ("sim" if c.sim_only else "robot")
                or not c.feedback_matches(route)):
            if c.sim_only:
                raise RuntimeError("Waiting for independent Sim and fresh joint feedback")
            raise RuntimeError("Waiting for the selected Robot and new measurements")
        host = self._arm_trajectory._measured_state()
        if c.sim_only:
            self._arm_trajectory.require_sim_frame(host)
            if self._pending_reset is not None:
                if self._pending_reset != (route, c.trajectory_telemetry.get("demo_reset_id")):
                    raise RuntimeError("Waiting for Sim reset confirmation")
                self._arm_trajectory.confirm_sim_reset()
                self._pending_reset = None
            return host
        require_measurements(host, c.trajectory_telemetry)
        require_currents(c.trajectory_telemetry, manual=True)
        if host.safety_fault or c.trajectory_telemetry.get("read_error"):
            raise RuntimeError(host.safety_fault or "Hardware read failure")
        return host

    def _view_expired(self, now):
        return (self._displayed_at is not None and now - self._displayed_at > TICKET_TTL_S)

    def _sport_capabilities(self):
        c = self._connection
        targets = c.motion_targets
        if c.sim_only or len(targets) != 1:
            return ()
        known = (SPORT_CAPABILITY, CAPABILITY_MOTION_GO2, CAPABILITY_GO2_SIT)
        caps = targets[0].get("capabilities", ())
        return tuple(cap for cap in known if cap in caps) if all(cap in caps for cap in known[:2]) else ()

    def snapshot(self, boot, displayed_ticket=""):
        now = self._clock()
        if ((self._owner and boot != self._owner)
                or (self._last_ui is not None and now - self._last_ui > TICKET_TTL_S)
                or self._view_expired(now)):
            self._stop("stop", "UI restarted or stopped refreshing")
        self._owner, self._last_ui = boot, now
        c, arm = self._connection, self._service
        route = c.motion_route()
        if displayed_ticket and self._displayed_at is not None:
            for view in reversed(self._views):
                if (view.ticket == displayed_ticket and view.boot == boot and view.route == route
                        and self._displayed_at < view.created <= now):
                    # Use the Pilot issue time. Repeating an old UI receipt or
                    # delivering it late must never extend the safety window.
                    self._displayed_at = view.created
                    break
        host = arm.client.get_state()
        ticket = ""
        try:
            host = self._measured(route)
        except (ValueError, RuntimeError) as exc:
            status = self.arm_trajectory
            status["blocked"] = str(exc)
            if fault := c.robot_fault(route):
                host = replace(host, safety_fault=fault)
                status["arm_command"] = {"fresh": False}
            self._view_route = None
            self._views.clear()
        else:
            status = self.arm_trajectory
            if (boot, route) != self._view_route:
                self._view_route = (boot, route)
                self._generation = uuid.uuid4().hex
                self._views.clear()
            # UI discards a held slider across any break in measurement or
            # authority. This identifier confers no lease or command authority.
            status["demo_generation"] = self._generation
            ticket = uuid.uuid4().hex
            self._views.append(_View(ticket, now, boot, route))
            if c.sim_only:
                status["arm_command"] = dict(fresh=True, measured=c.trajectory_telemetry["q"])
        if c.sim_only:
            status["reset_required"] = c.trajectory_telemetry.get("demo_reset_required", False)
            status["sim_reset_id"] = c.trajectory_telemetry.get("demo_reset_id")
            if not ticket:
                status["arm_command"] = {"fresh": False}
        caps = self._sport_capabilities()
        status["sport_available"] = bool(caps)
        status["sport_moving"] = self._sport_until is not None
        q = arm.client.last_commanded_q or host.q
        return OperatorViewSnapshot({}, dict(
            demo_ticket=ticket, current_host_state=host, active_endpoint=c.active_target,
            available_endpoints=[dict(endpoint_id=c.active_target, capabilities=list(caps))] if caps else [],
            current_control_u=arm.display(q) if q is not None else None,
            control_mapping=arm.control_mapping(), arm_trajectory=status,
        )).to_payload()

    def dispatch(self, payload):
        c = self._connection
        request_id = str(payload.get("request_id", ""))
        token = current_request_id.set(request_id)
        try:
            request = OperatorIntentRequest.from_payload(payload)
            boot = c.operator_boot
            if not boot:
                raise RuntimeError("Unknown UI boot")
            if (request.operation == "view_snapshot" and not (request.args or request.name)
                    and set(request.kwargs) <= {"displayed_ticket"}):
                result = self.snapshot(boot, **request.kwargs)
            elif request.operation == "service_call" and request.name == DEMO_CONTROL:
                command = DemoCommand.from_kwargs(request.kwargs)
                self.apply(command, boot)
                result = {"accepted": command.action}
            else:
                raise ValueError("Only demo controls are enabled")
            return dict(request_id=request_id, ok=True, result=result)
        except Exception as exc:
            print(f"[demo] refused {request_id}: {exc}", flush=True)
            return dict(request_id=request_id, ok=False, error=str(exc)[:512])
        finally:
            current_request_id.reset(token)

    def apply(self, command, boot):
        action = command.action
        if action == "sport_stop":
            return self._stop_sport()
        if action in STOP_ACTIONS:
            return self._stop(action)
        c, path = self._connection, self._arm_trajectory
        route = c.motion_route()
        if self._view_expired(self._clock()):
            self._stop("stop", "UI stopped refreshing")
            raise RuntimeError("UI display confirmation expired")
        view = next((v for v in self._views if v.ticket == command.ticket), None)
        if (not view or view.boot != boot or view.route != route
                or not 0 <= self._clock() - view.created <= TICKET_TTL_S):
            raise RuntimeError("Stale control view. Check the live Robot and try again")
        self._views.clear()
        host = self._measured(route)
        self._displayed_at = view.created
        if action == "execute":
            return path.execute_arm_trajectory(command.plan_id, 100)
        if path.active or path.phase == "ready":
            raise RuntimeError("Stop the prepared or active cycle first")
        if action in ("sport_move", "sport_pose"):
            caps = self._sport_capabilities()
            if not caps or (command.pose == "sit_down" and CAPABILITY_GO2_SIT not in caps):
                raise RuntimeError("Sport Mode not supported by the selected target")
            fields = (dict(go2_vel=list(command.velocity)) if command.velocity
                      else dict(go2_sport_pose=command.pose))
            c.send_manual_arm(dict(command="target", source="demo_sport", **fields), route)
            self._sport_until = self._clock() + .35 if command.velocity else None
            return
        if self._sport_until is not None:
            raise RuntimeError("Release the Go2 movement controls first")
        if action == "reset_sim":
            if not c.sim_only or host.torque_enabled:
                raise RuntimeError("Reset is only available with Sim torque off")
            next_reset = c.trajectory_telemetry["demo_reset_id"] + 1
            self._view_route = None
            c.send_manual_arm(dict(command="sim_reset"), route)
            self._pending_reset = route, next_reset
            return
        if c.sim_only and c.trajectory_telemetry.get("demo_reset_required"):
            raise RuntimeError("Turn off Sim torque and reset the scene")
        if action == "torque_on":
            if host.torque_enabled:
                raise RuntimeError("Torque is already on")
            return c.send_manual_arm(dict(command="torque_on", resume=False), route)
        if not host.torque_enabled:
            raise RuntimeError("Enable torque explicitly before moving")
        if c.sim_only and action in {"slider", "home"}:
            # Use the same mounted checker. There is no generic planner or
            # unverified direct Home fallback in the exhibition preset.
            guard = self._predicted_manual
            deadline = time.monotonic() + BUDGET_S
            preset = self._service.home_control_goal if action == "home" else None
            partial = {command.axis: command.value} if action == "slider" else None
            target = self._project_manual_target(guard, preset, partial, deadline)
            self._manual_report = route, dict(guard.diagnostic, action=action)
            return self._publish_manual(target, route, False, deadline=deadline)
        if c.sim_only and action in {"open", "close"}:
            return c.send_manual_arm(dict(command="target", source="target", claw_closed=action == "close"), route)
        if action == "slider":
            return self.apply_partial_control_u({command.axis: command.value})
        if action == "home":
            return self.home_controls()
        if action in {"open", "close"}:
            return self.send_claw_command(closed=action == "close")
        if action == "prepare":
            return path.prepare_cycle()
        raise ValueError("Unimplemented demo action")

    def _stop_sport(self):
        c, path = self._connection, self._arm_trajectory
        if c.sim_only or path.active or path.phase == "ready":
            return
        self._views.clear()
        route = c.motion_route()
        try:
            self._measured(route)
            if not self._sport_capabilities():
                raise RuntimeError("Go2 unavailable")
            c.send_manual_arm(dict(command="target", source="demo_sport", go2_vel=[0., 0., 0.]), route)
        except RuntimeError:
            self._stop("stop", "Go2 stop could not be delivered on this route")
            raise
        self._sport_until = None

    def _stop(self, action, reason="operator cancelled"):
        c, path = self._connection, self._arm_trajectory
        if reason.startswith("UI") and self._displayed_at is not None:
            now = self._clock()
            last_read = None if self._last_ui is None else round(now - self._last_ui, 3)
            print(f"[demo] stop phase={path.phase} last_read_s={last_read} "
                  f"display_age_s={now-self._displayed_at:.3f} reason={reason}", flush=True)
        self._views.clear()
        self._view_route = None
        self._displayed_at = None
        route = c.motion_route()
        sport_moving = self._sport_until is not None
        self._sport_until = None
        if action == "stop":
            self._stopped_route = route
            moving = path.phase in {"executing", "settling"}
            if reason == "operator cancelled" or path.active or path.phase == "ready":
                path._cancel(reason)
            if all(route) and not moving:
                c.release_trajectory_route(route)
            return
        if path.active or path.phase == "ready":
            path._cancel(action, release=False)
        else:
            c.clear_pending_motion()
        if action == "estop":
            return c.emergency_stop()
        try:
            c.send_manual_arm(dict(command=action), route)
        finally:
            if sport_moving:
                self._stop_sport()

    def tick(self):
        now = self._clock()
        if self._sport_until is not None and now >= self._sport_until:
            self._stop("stop", "Go2 input expired")
        if self._view_expired(now) or (self._last_ui is not None and now - self._last_ui > TICKET_TTL_S):
            self._stop("stop", "UI stopped refreshing")
            self._last_ui = None
        self._arm_trajectory.tick()

    def stopping(self):
        self._views.clear()
        self._arm_trajectory.cancel_arm_trajectory()
