"""The authoritative registry for the bounded DDS ``PeerEnvelope`` surface.

The transport intentionally carries one bounded envelope rather than exposing
application objects to sibling processes.  This registry keeps the remaining
wire contract reviewable: every message type has an owner, a direction, a QoS
class and a payload policy.  The values are documentation data as well as a
small runtime guard used by :mod:`elesim_protocol.payloads`.

The registry is deliberately kept independent of the payload DTO module to
avoid an import cycle. Incompatible changes to existing messages require a
major bump. The optional v6 presentation_target addition is capability-gated:
only Sims advertising presentation.target.v1 receive it, so older v6 parsers
never receive the new message type.
The optional load_scene/clear_scene commands retain wire major 6 and simulation
schema 1. They are sent only to simulation.scene-rebuild.v1 Sims. Their bounded
manifest reference is relative to a Sim-owned import root; mesh bytes and OBJ
paths remain outside DDS. Existing status/result field shapes are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .messages import CAPABILITY_LIDAR, MESSAGE_TYPES, ProtocolError


# Dedicated sensor topics never enter PeerEnvelope routing or motion QoS.
@dataclass(frozen=True)
class SensorContract:
    interface: str
    sender_roles: tuple[str, ...]
    receiver_roles: tuple[str, ...]
    topic_suffix: str
    qos: str = "best_effort/volatile/keep_last_1/lifespan_1s"


SENSOR_CONTRACTS = {
    CAPABILITY_LIDAR: SensorContract("elesim_interfaces/msg/LidarScan", ("robot", "sim"),
                                     ("pilot",), "lidar"),
}


@dataclass(frozen=True)
class DdsContract:
    message_type: str
    sender_roles: tuple[str, ...]
    receiver_roles: tuple[str, ...]
    carrier: str
    qos: str
    authority: str
    payload_fields: tuple[str, ...] | None = None
    strict_fields: bool = False
    notes: str = ""

    def validate(self) -> "DdsContract":
        if self.message_type not in MESSAGE_TYPES:
            raise ProtocolError(f"contract is not a declared message type: {self.message_type}")
        if not self.sender_roles or not self.receiver_roles:
            raise ProtocolError(f"contract {self.message_type} must name both endpoints")
        if self.payload_fields is not None and len(set(self.payload_fields)) != len(self.payload_fields):
            raise ProtocolError(f"contract {self.message_type} repeats a payload field")
        return self


def _contract(
    message_type: str,
    sender_roles: tuple[str, ...],
    receiver_roles: tuple[str, ...],
    *,
    qos: str = "reliable-control",
    authority: str = "none",
    payload_fields: tuple[str, ...] | None = None,
    strict_fields: bool = False,
    notes: str = "",
) -> DdsContract:
    return DdsContract(
        message_type=message_type,
        sender_roles=sender_roles,
        receiver_roles=receiver_roles,
        carrier="PeerEnvelope DDS /elesim/<system>/v6/control",
        qos=qos,
        authority=authority,
        payload_fields=payload_fields,
        strict_fields=strict_fields,
        notes=notes,
    ).validate()


_ALL = ("pilot", "robot", "sim", "ui")
_CONTROL = ("reliable-control",)


# Keep this table explicit rather than deriving it from source imports.  A
# review can therefore compare the complete protocol surface without opening
# each application package.  ``None`` means a domain-specific DTO owns the
# fields (or a deliberately open telemetry/operator result object is used).
DDS_CONTRACTS: Mapping[str, DdsContract] = {
    "discover": _contract(
        "discover", ("pilot", "ui"), _ALL,
        payload_fields=("role", "capability"), strict_fields=True,
    ),
    "endpoint_list": _contract(
        "endpoint_list", _ALL, ("pilot", "ui"),
        payload_fields=("endpoints",), strict_fields=True,
    ),
    "operator_intent": _contract(
        "operator_intent", ("ui",), ("pilot",),
        authority="pilot workflow",
        notes=("view_snapshot reads; allowlisted service_call/state_call/state_set writes; "
               "optional service_call kwarg expected_sim=[endpoint_id, boot_id] requires a pinned Sim-only Pilot; "
               "set_arm_profile selects a Robot arm preset through Pilot; "
               "additive v6 arm trajectory prepare/execute/cancel and Pilot floor reference confirm/reset/export; "
               "floor status is an optional service snapshot value; no Robot motion is issued by calibration; "
               "additive Sim-only start_object_scan/cancel_object_scan with optional object_scan status; "
               "optional slam_status and start_slam, pause_slam, resume_slam, finish_slam, cancel_slam, "
               "export_slam are passive Pilot mapping operations with no motion authority; "
               "start_slam(mode) accepts optional min_scans=3 only when advertised in slam_status.support_options; "
               "optional third start_slam argument icp_points is restricted to auto/lidar/lidar_inspection and "
               "advertised slam_status.icp_point_options, with slam_status.icp_points for selected lidar; "
               "auto requires slam_status.modes advertisement and chooses once before recording; "
               "lidar_inspection requires explicit advertisement and records optional matched depth for visual "
               "export only, with inspection_frames, inspection_faces and inspection_reason in slam_status; "
               "optional requested_mode and selection_reason describe the choice of mode; "
               "optional recoveries and path_breaks mark verified restarts and unobserved path intervals; "
               "optional scan_points, pair_skew_ms, tracking_hz, recorded_bytes and accepted_loops "
               "report input size, photo offset, pose rate, sensor file bytes and graph decisions; "
               "optional collision_patches, collision_limit, omitted_patch_area_m2, export_placement and "
               "patch_retry advertise a second export_slam request bound to that placement and scene revision; "
               "start_manual_hug(target_xyz, diameter_mm) starts a Sim-only stationary cylinder policy; "
               "third argument true plans Robot Hug; optional oct27-wrap-100 preset with null XYZ "
               "and diameter 100 plans only for either role, execute_arm_trajectory(plan_id, 100) confirms; "
               "plan_reconstructed_hug(target_id) prepares a Sim-only path from the completed local scan; "
               "save_arm_trajectory(name, completion_id) and load_arm_trajectory(id) use Pilot-local files. "
               "Loading only prepares replay or a separate return. Optional arm_residual, manual_clearance, arm_command and planner_startup are diagnostic. Optional arm_command.lease_reply is a boolean grant receipt only. "
               "Optional arm_command.claw_load_permille is estimated gripper load (0..1000 or null). "
               "Optional arm_trajectory.failure_origin links a failed action to request_id and failed_utc. "
               "Optional arm_trajectory.sim_hold reports success and hold_s for a matching final Sim sample. "
               "execution uses execute_arm_trajectory(plan_id); no mesh bytes or model paths in the intent; "
               "additive plan/start/cancel_mobile_manipulation orchestrates Sim-only observation and placement; "
               "mobile_manipulation status distinguishes motion completion from verified hold; "
               "object_scan may include separate predicted_points and bounded model_execution diagnostics; "
               "optional geometry_preview carries bounded per-instance display points or indexed triangles; "
               "completed scans may advertise a relative scene_reference, SHA-256 scene_revision and exact source sim_id/sim_boot_id; "
               "bundle bytes remain outside DDS and applying the result still requires a Sim-owned UI session"),
    ),
    "operator_result": _contract(
        "operator_result", ("pilot",), ("ui",),
        payload_fields=("request_id", "ok", "result", "error"), strict_fields=True,
    ),
    "select_target": _contract(
        "select_target", ("pilot",), ("robot", "sim"),
        authority="target owner motion lease", payload_fields=("target_id",), strict_fields=True,
    ),
    "target_selected": _contract(
        "target_selected", ("robot", "sim"), ("pilot",),
        authority="target owner motion lease", payload_fields=("target_id", "lease_id"), strict_fields=True,
    ),
    "renew_target": _contract(
        "renew_target", ("pilot",), ("robot", "sim"),
        authority="target owner motion lease", payload_fields=(), strict_fields=True,
        notes="correlated rejection invalidates the matching remote lease; Pilot reselects",
    ),
    "release_target": _contract(
        "release_target", ("pilot",), ("robot", "sim"),
        authority="target owner motion lease", payload_fields=(), strict_fields=True,
    ),
    "target_released": _contract(
        "target_released", ("robot", "sim"), ("pilot",),
        authority="target owner motion lease", payload_fields=("target_id", "reason"), strict_fields=True,
    ),
    "target_lost": _contract(
        "target_lost", ("robot", "sim"), ("pilot",),
        authority="target owner motion lease", payload_fields=("target_id", "reason"), strict_fields=True,
    ),
    "lease_granted": _contract(
        "lease_granted", ("robot", "sim"), ("robot", "sim", "pilot"),
        authority="target owner motion lease", payload_fields=("pilot_id",), strict_fields=True,
    ),
    "lease_revoked": _contract(
        "lease_revoked", ("robot", "sim"), ("robot", "sim", "pilot"),
        authority="target owner motion lease", payload_fields=("reason",), strict_fields=True,
    ),
    "motion_command": _contract(
        "motion_command", ("pilot",), ("robot", "sim"),
        qos="best-effort-motion-depth-1 or reliable-control", authority="target owner motion lease",
        notes=(
            "estop, torque_on, torque_off, ports, set_motor_tuning, set_arm_profile, Robot arm_stream (robot.arm_stream.v1), "
            "Robot arm_path (robot.arm_path.v1) and standalone Robot manual_arm q, legacy slider, Home and gripper goals use reliable-control; "
            "Sim timed_arm start, start_home, start_hug and cancel use reliable-control. "
            "Sim timed_arm keepalive and other continuous targets use best-effort-motion-depth-1. "
            "arm_path uses exclusive source=curobo target operations: chunk (1..128 q4 points, 1..100000 total, 10000..100000 us), start with start_q and keepalive, fenced by id and lease; "
            "validated MotionCommandRequest; estop remains local-safe; "
            "simulation.home_gait.diagonal.v1 permits four signed diagonal primitives; simulation.home_gait.local_brake.v1 permits a fixed world XY brake circle for one translation; optional home_gait_segment identifies one authorized direction; optional home_gait requires simulation.home_gait.v1 on a mobile Sim base and arm hold; "
            "optional linear_velocity_m_s on an arm-only q target requires Sim capability "
            "arm.linear-velocity.v1 and is bounded to +/-0.005 m/s; "
            "start_hug requires simulation.timed_hug.v1; start_home requires simulation.timed_home.v1; additive timed_arm on target commands is Sim-only behind simulation.timed_arm.v1; "
            "<=2401 q4 samples, <=24s, start/keepalive/cancel fenced by id and existing lease; "
            "optional mock_hug final-target identity is stale-fenced by Sim; "
            "set_imu_model uses schema-v1 model descriptor and Robot telemetry confirmation; "
            "set_arm_profile requires Robot torque-on and normal or compliant profile, confirmed by arm_profile telemetry; "
            "set_motor_tuning requires Robot torque-on, motor_id 1..4 and position PID and/or goal_current_ma; "
            "clear_fault is an explicit lease-bound request that verifies Robot torque-off, "
            "fresh telemetry and cleared local fault before allowing a separate torque-on; "
            "reboot_faulted_motor is an explicit lease-bound recovery command requiring "
            "Robot torque-off and a latched DYNAMIXEL Hardware Error"
        ),
    ),
    "presentation_target": _contract(
        "presentation_target", ("pilot",), ("sim",),
        payload_fields=("robot_id", "robot_boot_id"), strict_fields=True,
        notes="Read-only selected Robot presentation route; explicit Sim Robot pin takes precedence; grants no motion authority",
    ),
    "telemetry": _contract(
        "telemetry", ("robot", "sim"), ("pilot", "ui", "sim"),
        qos="reliable-control", notes=(
            "Optional Robot arm_profile is normal, compliant, custom or unknown; "
            "Optional motor_current_limits_ma maps IDs 1-4 to positive integer mA; "
            "bounded state map; fields are additive by design; Robot measured state "
            "may feed opt-in Sim presentation.robot-state.v1 without motion authority; "
            "Sim torque_enabled/claw_closed report its applied virtual actuator state; "
            "optional Sim physics_profile describes hashed model/actuator/integration/material identity; "
            "timed_arm execution and independent manipulation_evaluation never grant authority or expose object XYZ; "
            "optional timed_arm.stand_rms_50ms is the locally checked Sim body speed pair in m/s and rad/s; "
            "imu_reader schema 1 carries two uncalibrated sensor diagnostics, not correction authority; "
            "optional Robot slam_gravity associates stationary optical up with one exact camera frame; "
            "optional Robot slam_arm_samples requires q_source=measured and contains 1..16 strictly ordered "
            "[wall_s, monotonic_s, linear_m, roll_rad, bend1_rad, bend2_rad] samples spanning at most "
            "0.5 s with less than 2 ms of clock offset variation for LiDAR self-filtering; "
            "optional Robot measurement_time_s is the arm sample time in the source wall clock "
            "for RGB-D pairing; measurement_monotonic_s retains its existing freshness meaning; "
            "optional go2_base_sim_time_s records the nonnegative physics time of this measured Sim base pose; "
            "optional go2_leg_q carries twelve measured leg angles in radians with the base sample; "
            "Robot go2_pose_source is measured, unavailable, last_valid or configured_default. "
            "Optional Robot arm_stream reports id, received and consumed counts. Optional Robot arm_path reports id, received, consumed and state (loading/ready/running/completed/aborted). "
            "Only measured supplies go2. Optional go2_fallback and go2_pose_reason are diagnostic only. "
            "Sim go2_controller_fault is an additive 0..512 character locomotion fault string; "
            "empty clears it after explicit controller reset and grants no motion authority; "
            "optional Sim home_gait_status reports phase/segment/actual motor outputs/reason; optional Sim go2_locomotion_stage is unknown/stand/to_ready/ready_hold/walk/to_stand/fault; "
            "stand reports completion of leg-reference leveling, not measured grasp readiness"
        ),
    ),
    "ack": _contract(
        "ack", _ALL, _ALL,
        payload_fields=("reply_to", "ok", "reason"), strict_fields=True,
    ),
    "open_simulation_session": _contract(
        "open_simulation_session", ("ui",), ("sim",),
        authority="sim UI-session lease", notes="validated OpenSimulationSessionRequest",
    ),
    "simulation_session_opened": _contract(
        "simulation_session_opened", ("sim",), ("ui",),
        authority="sim UI-session lease", notes="validated SimulationSessionOpenedPayload",
    ),
    "simulation_session_granted": _contract(
        "simulation_session_granted", ("sim",), ("sim",),
        authority="sim UI-session lease", notes="local sim notification",
    ),
    "simulation_session_revoked": _contract(
        "simulation_session_revoked", ("sim",), ("ui", "sim"),
        authority="sim UI-session lease", notes="validated SimulationSessionRevokedPayload",
    ),
    "renew_simulation_session": _contract(
        "renew_simulation_session", ("ui",), ("sim",),
        authority="sim UI-session lease", payload_fields=(), strict_fields=True,
    ),
    "close_simulation_session": _contract(
        "close_simulation_session", ("ui",), ("sim",),
        authority="sim UI-session lease", notes="validated CloseSimulationSessionRequest",
    ),
    "simulation_command": _contract(
        "simulation_command", ("ui",), ("sim",),
        authority="sim UI-session lease",
        notes=("validated SimulationCommandRequest; additive v6 reset_mirror_origin (exact Robot boot, <=2 s), set_ik_target and set_arm_ghost are display-only; ghost has <=96 timed q4 samples and a rigid base; "
               "mock object commands carry asset id/pose, never OBJ bytes; "
               "load_scene/clear_scene require simulation.scene-rebuild.v1; "
               "load_scene carries a bounded relative manifest reference and optional expected SHA-256, not OBJ data"),
    ),
    "simulation_result": _contract(
        "simulation_result", ("sim",), ("ui",),
        authority="sim UI-session lease", notes="validated SimulationResultPayload",
    ),
    "simulation_status": _contract(
        "simulation_status", ("sim",), ("ui", "pilot"),
        qos="reliable-control", authority="sim UI-session lease",
        notes="validated SimulationStatusPayload with optional bounded mock planning projection",
    ),
    "webrtc_signal": _contract(
        "webrtc_signal", ("ui", "sim"), ("sim", "ui"),
        authority="sim UI-session lease", notes="validated WebRtcSignalPayload; pixels stay DTLS/SRTP",
    ),
    "error": _contract(
        "error", _ALL, _ALL,
        payload_fields=("reply_to", "reason"), strict_fields=True,
    ),
}


def contract_for(message_type: str) -> DdsContract:
    try:
        return DDS_CONTRACTS[str(message_type)]
    except KeyError as exc:
        raise ProtocolError(f"no DDS contract is registered for {message_type!r}") from exc


def validate_registry() -> None:
    missing = sorted(set(MESSAGE_TYPES) - set(DDS_CONTRACTS))
    extra = sorted(set(DDS_CONTRACTS) - set(MESSAGE_TYPES))
    if missing or extra:
        details = []
        if missing:
            details.append("missing: " + ", ".join(missing))
        if extra:
            details.append("extra: " + ", ".join(extra))
        raise ProtocolError("DDS contract registry mismatch (" + "; ".join(details) + ")")
    for value in DDS_CONTRACTS.values():
        value.validate()


validate_registry()

__all__ = ["DDS_CONTRACTS", "DdsContract", "SENSOR_CONTRACTS", "SensorContract",
           "contract_for", "validate_registry"]
