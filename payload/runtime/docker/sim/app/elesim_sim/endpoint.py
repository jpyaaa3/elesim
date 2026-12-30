"""Protocol-v6 direct DDS endpoint owned by the sim deployment."""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Optional

from elesim_protocol.exhibition import SIM_CAPABILITY, motion_target, coherent_mount
from elesim_protocol import (
    CAPABILITY_MOTION_ARM,
    CAPABILITY_MOTION_GO2,
    CAPABILITY_ROBOT_STATE_MIRROR,
    CAPABILITY_PRESENTATION_TARGET,
    CAPABILITY_SIM_MOCK_HUG,
    CAPABILITY_SIM_SCENE_REBUILD,
    CAPABILITY_STREAM_HAND_EYE_PREVIEW,
    CAPABILITY_STREAM_OBSERVER,
    CAPABILITY_STREAM_RGBD,
    DdsRuntimeSettings,
    DdsTransportError,
    EndpointDescriptor,
    Envelope,
    MediaStreamDescriptor,
    MotionCommandRequest,
    PeerAmbiguityError,
    PeerClient,
    PeerIdentity,
    ProtocolError,
    SimulationCommandRequest,
    SimulationResultPayload,
    SimulationSessionGrantedPayload,
    SimulationSessionRevokedPayload,
    SimulationStatusPayload,
    TurnCredentials,
    WebRtcSignalPayload,
)

from .control_state import MirrorOrigin, SimulationStateSource
from .dds_process import SimDdsNode, SimDdsUnavailable
from elesim_protocol.payloads import LINEAR_VELOCITY_CAPABILITY
from elesim_protocol.tracing import current_trace_context, message_span
from .simulation.operator_control import (
    SimulationOperatorCommand,
    SimulationOperatorMailbox,
)


_MAX_WEBRTC_INFLIGHT = 8
_MAX_WEBRTC_ANSWER_RETRIES = 8
_MAX_SIMULATION_RESULTS_PER_CYCLE = 32
_CAMERA_COMMANDS = frozenset({"orbit", "pan", "zoom"})


@dataclass(frozen=True)
class _PendingWebRtcAnswer:
    """One latest-only answer waiting for its DDS destination to return."""

    source_id: str
    session_id: str
    stream: str
    generation: int
    payload: Mapping[str, object]
    trace_context: Optional[Mapping[str, str]]


def _simulation_command_diagnostic_key(
    command: str,
    request_id: str,
) -> tuple[str, float]:
    """Return a bounded log key/rate for high-frequency camera gestures.

    Camera deltas are intentionally latest-only.  Logging every request with
    ``flush=True`` makes the container logging driver part of the input path
    and can stall the DDS thread under a drag.  Keep discrete commands
    individually traceable, while sampling camera diagnostics once per second.
    """

    name = str(command).strip()
    if name in _CAMERA_COMMANDS:
        return f"command:{name}", 1.0
    return f"command:{name}:{request_id}", 5.0


class SimEndpoint:
    """Own the Sim DDS peer while Genesis communicates through memory."""

    def __init__(
        self,
        *,
        endpoint_id: str,
        state: SimulationStateSource,
        streams: Mapping[str, MediaStreamDescriptor],
        settings: Optional[DdsRuntimeSettings] = None,
        mirror_robot_id: str = "",
        operator_mailbox: Optional[SimulationOperatorMailbox] = None,
        webrtc_offer_handler: Optional[
            Callable[[str, str, str, Optional[TurnCredentials], str], Mapping[str, Any]]
        ] = None,
        webrtc_session_close_handler: Optional[Callable[[str], None]] = None,
        simulation_session_ready_provider: Optional[Callable[[], tuple[bool, str]]] = None,
        turn_credential_provider: Optional[Callable[[str, str, float], Any]] = None,
        endpoint_factory: Callable[..., Any] = PeerClient,
        scene_rebuild_enabled: bool = False,
        demo: bool = False,
    ) -> None:
        self.sim_only = demo and settings is not None and motion_target(settings.system_id) == "sim-default"
        if demo and not self.sim_only and not mirror_robot_id.strip():
            raise ValueError("Demo Sim needs a configured Robot endpoint")
        if self.sim_only and (mirror_robot_id or not getattr(state, "sim_only", False)):
            raise ValueError("Sim-only never mirrors Robot")
        self.demo = demo
        self._demo_sample = None
        self.endpoint_id = str(endpoint_id)
        self.state = state
        self.streams = dict(streams)
        self.settings = settings
        self.mirror_robot_id = str(mirror_robot_id).strip()
        self._configured_mirror_robot_id = self.mirror_robot_id
        self._mirror_boot_id = ""
        self._mirror_seq = -1
        self._mirror_expected_boot = ""
        self._mirror_origin = MirrorOrigin(("", ""))
        self._mirror_pilot = None
        self._mirror_route_seq = -1
        self.operator_mailbox = operator_mailbox or SimulationOperatorMailbox()
        self.operator_mailbox.set_session()
        self.webrtc_offer_handler = webrtc_offer_handler
        self.webrtc_session_close_handler = webrtc_session_close_handler
        self.simulation_session_ready_provider = simulation_session_ready_provider
        self.turn_credential_provider = turn_credential_provider
        self.endpoint_factory = endpoint_factory
        self.scene_rebuild_enabled = bool(scene_rebuild_enabled)

        self.pilot_id = ""
        self.active_lease = ""
        self.last_control_seq = -1
        self.simulation_ui_id = ""
        self.simulation_session_id = ""
        self.simulation_streams: tuple[str, ...] = ()
        self.turn_credentials: Optional[TurnCredentials] = None
        self.last_simulation_seq = -1

        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.peer_identity: Optional[PeerIdentity] = None
        self._telemetry_lock = threading.Lock()
        self._telemetry: dict[str, Any] = {}
        self._telemetry_dirty = False
        self._telemetry_revision = 0
        self._status_lock = threading.Lock()
        self._status: Optional[SimulationStatusPayload] = None
        self._status_dirty = False
        self._status_revision = 0
        self._diagnostic_seen: dict[str, float] = {}
        self._webrtc_executor: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="sim-webrtc-signaling",
            )
            if self.webrtc_offer_handler is not None
            else None
        )
        self._webrtc_futures: list[
            tuple[
                concurrent.futures.Future[Any],
                str,
                str,
                str,
                Optional[Mapping[str, str]],
                int,
            ]
        ] = []
        self._webrtc_answer_retries: dict[
            tuple[str, str, str], _PendingWebRtcAnswer
        ] = {}
        self._webrtc_generations: dict[tuple[str, str, str], int] = {}
        self._next_webrtc_generation = 0

    def start(self) -> None:
        self.stop_event.clear()
        self.ready.clear()
        self.thread = threading.Thread(target=self._run, name="sim-dds", daemon=True)
        self.thread.start()
        if not self.ready.wait(timeout=3.0):
            raise RuntimeError("sim protocol endpoint failed to start")

    def close(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)
        self._webrtc_futures.clear()
        self._webrtc_answer_retries.clear()
        self._webrtc_generations.clear()
        if self._webrtc_executor is not None:
            self._webrtc_executor.shutdown(wait=False, cancel_futures=True)

    def grant_lease(self, pilot_id: str, lease_id: str) -> None:
        self.state.revoke_control()
        self.pilot_id = str(pilot_id)
        self.active_lease = str(lease_id)
        self.last_control_seq = -1

    def revoke_lease(self) -> None:
        self.state.revoke_control()
        self.pilot_id = ""
        self.active_lease = ""
        self.last_control_seq = -1

    def grant_simulation_session(self, granted: SimulationSessionGrantedPayload) -> None:
        changed = granted.session_id != self.simulation_session_id
        self.simulation_ui_id = granted.ui_id
        self.simulation_session_id = granted.session_id
        self.operator_mailbox.set_session(granted.ui_id, granted.session_id)
        self.simulation_streams = tuple(granted.streams)
        self.turn_credentials = granted.turn
        if changed:
            self._mirror_origin.deadline = None
            self.last_simulation_seq = -1
            self._webrtc_answer_retries.clear()
            self._webrtc_generations.clear()

    def revoke_simulation_session(self) -> None:
        self._mirror_origin.deadline = None
        self.operator_mailbox.set_session()
        session_id = self.simulation_session_id
        self.simulation_ui_id = ""
        self.simulation_session_id = ""
        self.simulation_streams = ()
        self.turn_credentials = None
        self.last_simulation_seq = -1
        self._webrtc_answer_retries.clear()
        self._webrtc_generations.clear()
        if session_id and self.webrtc_session_close_handler is not None:
            self._close_webrtc_session_async(session_id)

    def publish_telemetry(self, payload: Mapping[str, Any]) -> None:
        packet = dict(payload)
        if self.sim_only and self.active_lease and "measurement_monotonic_s" in packet:
            self.state.observe_stamp(packet["measurement_monotonic_s"])
        packet['timed_arm'], packet['manipulation_evaluation'] = self.state.timed_feedback()
        with self._telemetry_lock:
            if 'sim_step_count' in packet:
                self._telemetry = packet
            else:
                self._telemetry.update(packet)
            self._telemetry_dirty = True
            self._telemetry_revision += 1

    def publish_simulation_status(self, status: SimulationStatusPayload) -> None:
        # This callback already runs on the physics thread, including while
        # paused. Unwind the runtime if its control boot has died, so camera
        # workers cannot keep publishing indefinitely under the old identity.
        if self.thread is not None and not self.ready.is_set():
            raise SimDdsUnavailable("Sim DDS endpoint is no longer running")
        if not isinstance(status, SimulationStatusPayload):
            raise TypeError("simulation status publisher requires SimulationStatusPayload")
        with self._status_lock:
            self._status = status
            self._status_dirty = True
            self._status_revision += 1

    def flush_telemetry(self, client: Any) -> None:
        if not self.pilot_id or not self.active_lease:
            return
        with self._telemetry_lock:
            if not self._telemetry_dirty:
                return
            payload = dict(self._telemetry)
            revision = self._telemetry_revision
            pilot_id = self.pilot_id
            lease_id = self.active_lease
        payload.update(self.state.control_feedback())
        payload['physics_profile'] = self.state.physics_profile_status()
        if not self._send_best_effort(
            client,
            "telemetry",
            target_id=pilot_id,
            payload=payload,
            lease_id=lease_id,
        ):
            return
        with self._telemetry_lock:
            if (
                self._telemetry_revision == revision
                and self.pilot_id == pilot_id
                and self.active_lease == lease_id
            ):
                self._telemetry_dirty = False

    def flush_simulation_status(self, client: Any) -> None:
        with self._status_lock:
            if not self._status_dirty or self._status is None:
                return
            status = self._status
            revision = self._status_revision
        if self.demo:
            status = replace(status, demo_mirror=self._mirror_status(status.paused))
        if not self._send_best_effort(
            client,
            "simulation_status",
            payload=status.to_payload(),
        ):
            return
        with self._status_lock:
            if self._status_revision == revision:
                self._status_dirty = False

    def flush_simulation_results(self, client: Any) -> None:
        results = [
            result
            for result in self.operator_mailbox.take_results(
                max_items=_MAX_SIMULATION_RESULTS_PER_CYCLE
            )
            if (
                result.target_id == self.simulation_ui_id
                and result.payload.session_id == self.simulation_session_id
            )
        ]
        for index, result in enumerate(results):
            if not self._send_best_effort(
                client,
                "simulation_result",
                target_id=result.target_id,
                payload=result.payload.to_payload(),
                lease_id=self.simulation_session_id,
            ):
                self.operator_mailbox.requeue_results(results[index:])
                return

    def handle_envelope(self, client: Any, message: Envelope) -> None:
        trace_message: dict[str, Any] = {
            "t": message.message_type,
            "seq": message.seq,
            "source": message.source_id,
            "_trace": dict(message.trace_context or {}),
        }
        with message_span(
            "elesim_sim.endpoint.SimEndpoint.handle_envelope",
            trace_message,
            endpoint=self.endpoint_id,
            direction="consume",
        ):
            self._handle_envelope(client, message)

    def _handle_envelope(self, client: Any, message: Envelope) -> None:
        message_type = message.message_type
        if self.sim_only and message_type in {"presentation_target", "telemetry"}:
            return
        if message_type == 'presentation_target':
            pilot = client.node.resolve(message.source_id)
            payload = message.payload or {}
            robot_id = str(payload.get('robot_id', ''))
            robot = client.node.resolve(robot_id) if robot_id else None
            if (message.target_id != self.endpoint_id
                    or (self._configured_mirror_robot_id and robot_id != self._configured_mirror_robot_id)
                    or pilot is None or pilot.descriptor.role != 'pilot'
                    or pilot.identity.boot_id != message.source_boot_id
                    or robot is None or robot.descriptor.role != 'robot'
                    or robot.identity.boot_id != payload.get('robot_boot_id')):
                return
            if self._mirror_pilot == pilot.identity and message.seq <= self._mirror_route_seq:
                return
            changed = (self.mirror_robot_id, self._mirror_expected_boot) != (robot_id, robot.identity.boot_id)
            self._mirror_pilot = pilot.identity
            self._mirror_route_seq = message.seq
            self.mirror_robot_id = robot_id
            self._mirror_expected_boot = robot.identity.boot_id
            if changed:
                self._origin_for(robot_id, robot.identity.boot_id)
                self._mirror_boot_id = ''
                self._mirror_seq = -1
            return
        if message_type == "telemetry":
            self._mirror_robot_state(client, message)
            return
        if message_type in {
            "lease_granted",
            "lease_revoked",
            "simulation_session_granted",
            "simulation_session_revoked",
            "motion_command",
            "simulation_command",
            "webrtc_signal",
        }:
            self._diagnostic(
                "receive",
                dedupe=f"{message_type}:{message.source_id}",
                source=message.source_id,
                target=self.endpoint_id,
                type=message_type,
            )
        if message_type == "lease_granted":
            self.grant_lease(
                str((message.payload or {}).get("pilot_id", "")),
                message.lease_id,
            )
            return
        if message_type == "lease_revoked":
            self.revoke_lease()
            return
        if message_type == "simulation_session_granted":
            try:
                granted = SimulationSessionGrantedPayload.from_payload(message.payload or {})
            except ProtocolError:
                return
            if granted.sim_id == self.endpoint_id and message.lease_id == granted.session_id:
                self.grant_simulation_session(granted)
            return
        if message_type == "simulation_session_revoked":
            try:
                revoked = SimulationSessionRevokedPayload.from_payload(message.payload or {})
            except ProtocolError:
                return
            if revoked.session_id == self.simulation_session_id:
                self.revoke_simulation_session()
            return
        if message_type == "motion_command":
            self._select_discovered_robot(client)
            ok, reason = self._apply_motion(message)
            self._diagnostic(
                "motion",
                dedupe=f"motion:{message.source_id}:{reason}",
                source=message.source_id,
                target=self.endpoint_id,
                ok=ok,
                reason=reason,
            )
            self._send_best_effort(
                client,
                "ack",
                target_id=message.source_id,
                payload={"reply_to": message.message_id, "ok": ok, "reason": reason},
                lease_id=message.lease_id,
                trace_context=message.trace_context,
            )
            return
        if message_type == "simulation_command":
            self._queue_simulation_command(client, message)
            return
        if message_type == "webrtc_signal":
            self._handle_webrtc_offer(client, message)

    def _select_discovered_robot(self, client: Any) -> None:
        if self.sim_only:
            return
        if not self.mirror_robot_id:
            robots = sorted(client.node.discover(role='robot'), key=lambda p: p.identity.endpoint_id)
            if robots:
                self.mirror_robot_id = robots[0].identity.endpoint_id

    def _origin_for(self, robot_id: str, boot_id: str) -> MirrorOrigin:
        identity = robot_id, boot_id
        if self._mirror_origin.identity != identity:
            self._mirror_origin = MirrorOrigin(identity)
        return self._mirror_origin

    def _request_mirror_origin(self, client: Any, args: Mapping[str, Any]) -> tuple[bool, str]:
        robot_id, boot_id = args["robot_id"], args["robot_boot_id"]
        self._select_discovered_robot(client)
        try:
            peer = client.node.resolve(robot_id)
        except PeerAmbiguityError:
            return False, "mirror_robot_ambiguous"
        if (robot_id != self.mirror_robot_id or peer is None or peer.descriptor.role != "robot"
                or peer.identity.boot_id != boot_id
                or (self._mirror_expected_boot and self._mirror_expected_boot != boot_id)):
            return False, "mirror_robot_mismatch"
        self._origin_for(robot_id, boot_id).deadline = self.state.clock() + args["ttl_s"]
        return True, "awaiting_measured_pose"

    def _mirror_status(self, paused):
        if self._demo_sample is None:
            return "independent"
        boot, _, received = self._demo_sample
        if (paused or boot != self._mirror_boot_id or not self.state.robot_mirror_active
                or time.monotonic() - received > .35):
            return "held"
        return "measured"

    def _mirror_robot_state(self, client: Any, message: Envelope) -> None:
        self._select_discovered_robot(client)
        if (
            not self.mirror_robot_id
            or message.source_id != self.mirror_robot_id
            or message.target_id != self.endpoint_id
        ):
            return
        try:
            peer = client.node.resolve(self.mirror_robot_id)
        except PeerAmbiguityError:
            return
        if (
            peer is None
            or peer.descriptor.role != "robot"
            or not message.source_boot_id
            or message.source_boot_id != peer.identity.boot_id
            or (self._mirror_expected_boot and message.source_boot_id != self._mirror_expected_boot)
        ):
            return
        if message.source_boot_id == self._mirror_boot_id and message.seq <= self._mirror_seq:
            return
        payload = message.payload or {}
        if payload.get("q_source") != "measured":
            return
        if self.demo:
            body = payload.get("go2")
            stamp = payload.get("measurement_monotonic_s")
            previous = self._demo_sample
            if (payload.get("go2_pose_source") != "measured" or payload.get("go2_fallback")
                    or payload.get("read_error") or payload.get("hardware_read_failures") != 0
                    or not coherent_mount(payload)
                    or any(body.get(key) is None for key in ("position", "rpy", "leg_q"))
                    or type(stamp) not in (float, int) or not math.isfinite(stamp)
                    or (previous and previous[0] == message.source_boot_id and stamp <= previous[1])):
                return
        try:
            origin = self._origin_for(message.source_id, message.source_boot_id)
            self.state.apply_robot_telemetry(payload, origin=origin)
        except ValueError:
            return
        self._mirror_boot_id = message.source_boot_id
        self._mirror_seq = message.seq
        if self.demo:
            self._demo_sample = message.source_boot_id, stamp, time.monotonic()
        self._diagnostic(
            "mirror", dedupe="robot-state", source=self.mirror_robot_id,
            target=self.endpoint_id, state="measured-pose", interval=5.0,
        )

    def _close_webrtc_session_async(self, session_id: str) -> None:
        handler = self.webrtc_session_close_handler
        if handler is None:
            return
        submitted = False
        if self._webrtc_executor is not None:
            try:
                self._webrtc_executor.submit(
                    self._run_webrtc_close,
                    handler,
                    str(session_id),
                )
                submitted = True
            except RuntimeError:
                # ``close()`` may race with session revocation.  A closed
                # executor is not a callback failure; use the thread fallback.
                submitted = False
        if submitted:
            return
        threading.Thread(
            target=self._run_webrtc_close,
            args=(handler, str(session_id)),
            name="sim-webrtc-close",
            daemon=True,
        ).start()

    def _run_webrtc_close(
        self,
        handler: Callable[[str], None],
        session_id: str,
    ) -> None:
        try:
            handler(session_id)
        except Exception as exc:
            self._diagnostic(
                "webrtc",
                dedupe=f"close:{session_id}",
                source=self.endpoint_id,
                target=session_id,
                state="close_failed",
                reason=str(exc) or exc.__class__.__name__,
            )

    def _validate_motion(self, message: Envelope, *, allow_estop: bool = False) -> tuple[bool, str]:
        if allow_estop:
            return True, "accepted"
        if message.source_id != self.pilot_id or message.lease_id != self.active_lease:
            return False, "lease_mismatch"
        if message.seq <= self.last_control_seq:
            return False, "stale_sequence"
        self.last_control_seq = message.seq
        return True, "accepted"

    def _validate_simulation_session(self, message: Envelope, session_id: str) -> tuple[bool, str]:
        if (
            message.source_id != self.simulation_ui_id
            or message.lease_id != self.simulation_session_id
            or session_id != self.simulation_session_id
        ):
            return False, "simulation_session_mismatch"
        if message.seq <= self.last_simulation_seq:
            return False, "stale_sequence"
        self.last_simulation_seq = message.seq
        return True, "accepted"

    def _apply_motion(self, message: Envelope) -> tuple[bool, str]:
        with self.operator_mailbox.motion_lock:
            return self._apply_motion_locked(message)

    def _apply_motion_locked(self, message: Envelope) -> tuple[bool, str]:
        if self.operator_mailbox.rebuilding.is_set():
            return False, "simulation_scene_rebuilding"
        if self.mirror_robot_id:
            return False, 'robot_present_sim_is_presentation_only'
        payload = dict(message.payload or {})
        command = str(payload.get("command", ""))
        ok, reason = self._validate_motion(message, allow_estop=command == "estop")
        if not ok:
            return ok, reason
        try:
            parsed = MotionCommandRequest.from_payload(payload)
            mock_hug = parsed.mock_hug
            if mock_hug is not None and mock_hug.target_id:
                identity = self.peer_identity
                if (
                    identity is None
                    or mock_hug.target_id != self.endpoint_id
                    or mock_hug.target_boot_id != identity.boot_id
                    or mock_hug.target_lease_id != message.lease_id
                ):
                    return False, "mock_hug_route_fence_mismatch"
            return True, self.state.apply_command(payload)
        except (ProtocolError, ValueError) as exc:
            reason = str(exc)
            return False, reason if reason else "invalid_command"

    def _queue_simulation_command(self, client: Any, message: Envelope) -> None:
        try:
            request = SimulationCommandRequest.from_payload(message.payload or {})
        except ProtocolError:
            return
        ok, reason = self._validate_simulation_session(message, request.session_id)
        if ok and self.demo and request.command not in _CAMERA_COMMANDS | {"reset_view"}:
            ok, reason = False, "demo_camera_controls_only"
        if ok and request.command in {"load_scene", "clear_scene"} and not self.scene_rebuild_enabled:
            ok, reason = False, "simulation_scene_rebuild_unavailable"
        if ok and request.command == "reset_mirror_origin":
            # The DDS thread owns mirror identity and telemetry, not the Genesis command queue.
            if message.target_id != self.endpoint_id:
                ok, reason = False, "simulation_target_mismatch"
            else:
                ok, reason = self._request_mirror_origin(client, request.arguments)
        elif ok:
            queued = self.operator_mailbox.enqueue(
                SimulationOperatorCommand.from_request(request, ui_id=message.source_id)
            )
            if queued:
                dedupe, interval = _simulation_command_diagnostic_key(
                    request.command,
                    request.request_id,
                )
                self._diagnostic(
                    "simulation",
                    dedupe=dedupe,
                    source=message.source_id,
                    target=self.endpoint_id,
                    command=request.command,
                    state="queued",
                    interval=interval,
                )
                return
            ok, reason = False, "simulation command queue is full"
        result = SimulationResultPayload(
            request_id=request.request_id,
            session_id=request.session_id,
            command=request.command,
            ok=ok,
            reason=reason,
        )
        self._send_best_effort(
            client,
            "simulation_result",
            target_id=message.source_id,
            payload=result.to_payload(),
            lease_id=message.lease_id,
            trace_context=message.trace_context,
        )
        dedupe, interval = _simulation_command_diagnostic_key(
            request.command,
            request.request_id,
        )
        self._diagnostic(
            "simulation",
            dedupe=f"{reason}:{dedupe}",
            source=message.source_id,
            target=self.endpoint_id,
            command=request.command,
            state="accepted" if ok else "rejected",
            reason=reason,
            interval=interval,
        )

    def _handle_webrtc_offer(self, client: Any, message: Envelope) -> None:
        if self.webrtc_offer_handler is None:
            return
        try:
            signal = WebRtcSignalPayload.from_payload(message.payload or {})
        except ProtocolError:
            return
        ok, _reason = self._validate_simulation_session(message, signal.session_id)
        if not ok or signal.signal != "offer" or signal.stream not in self.simulation_streams:
            return
        executor = self._webrtc_executor
        if executor is None:
            return
        if len(self._webrtc_futures) >= _MAX_WEBRTC_INFLIGHT:
            self._diagnostic(
                "webrtc",
                dedupe=f"inflight:{signal.session_id}",
                source=self.endpoint_id,
                target=message.source_id,
                stream=signal.stream,
                state="busy",
                reason="bounded signaling work limit reached",
            )
            return
        retry_key = (message.source_id, signal.session_id, signal.stream)
        self._next_webrtc_generation += 1
        generation = int(self._next_webrtc_generation)
        self._webrtc_generations[retry_key] = generation
        # A renegotiation supersedes an answer which has not reached the UI.
        # Keep only the newest answer for this exact source/session/stream.
        self._webrtc_answer_retries.pop(retry_key, None)
        try:
            future = executor.submit(
                self.webrtc_offer_handler,
                signal.stream,
                signal.sdp,
                signal.type,
                self.turn_credentials,
                signal.session_id,
            )
        except RuntimeError:
            if self._webrtc_generations.get(retry_key) == generation:
                self._webrtc_generations.pop(retry_key, None)
            return
        self._webrtc_futures.append(
            (
                future,
                message.source_id,
                signal.session_id,
                signal.stream,
                message.trace_context,
                generation,
            )
        )

    def _flush_webrtc_answers(self, client: Any) -> None:
        if not self._webrtc_futures and not self._webrtc_answer_retries:
            return
        retry_items = tuple(self._webrtc_answer_retries.items())
        pending: list[
            tuple[
                concurrent.futures.Future[Any],
                str,
                str,
                str,
                Optional[Mapping[str, str]],
                int,
            ]
        ] = []
        for (
            future,
            source_id,
            session_id,
            stream,
            trace_context,
            generation,
        ) in self._webrtc_futures:
            if not future.done():
                pending.append(
                    (
                        future,
                        source_id,
                        session_id,
                        stream,
                        trace_context,
                        generation,
                    )
                )
                continue
            retry_key = (source_id, session_id, stream)
            if self._webrtc_generations.get(retry_key) != generation:
                continue
            try:
                answer = future.result()
                if not isinstance(answer, Mapping):
                    raise ValueError("media worker returned a non-mapping answer")
            except Exception as exc:
                self._diagnostic(
                    "webrtc",
                    dedupe=f"answer-error:{session_id}:{stream}",
                    source=self.endpoint_id,
                    target=source_id,
                    stream=stream,
                    state="answer-failed",
                    reason=str(exc),
                )
                continue
            if (
                session_id != self.simulation_session_id
                or self._webrtc_generations.get(retry_key) != generation
            ):
                continue
            payload = WebRtcSignalPayload(
                session_id=session_id,
                stream=stream,
                signal="answer",
                sdp=str(answer.get("sdp", "")),
                type=str(answer.get("type", "")),
            )
            pending_answer = _PendingWebRtcAnswer(
                source_id=source_id,
                session_id=session_id,
                stream=stream,
                generation=generation,
                payload=dict(payload.to_payload()),
                trace_context=trace_context,
            )
            sent = self._send_best_effort(
                client,
                "webrtc_signal",
                target_id=source_id,
                payload=pending_answer.payload,
                lease_id=self.simulation_session_id,
                trace_context=trace_context,
            )
            if not sent:
                self._queue_webrtc_answer_retry(retry_key, pending_answer)
            self._diagnostic(
                "webrtc",
                dedupe=(
                    f"answer:{session_id}:{stream}:{generation}:"
                    f"{'sent' if sent else 'retry'}"
                ),
                source=self.endpoint_id,
                target=source_id,
                stream=stream,
                state="answer-sent" if sent else "answer-retry",
            )
        self._webrtc_futures = pending

        # DDS discovery can briefly report the UI as inactive while the media
        # worker has already completed the expensive SDP answer. Retry that
        # completed answer on the next endpoint cycle instead of throwing it
        # away. The queue is one entry per source/session/stream and bounded,
        # so a disconnected UI cannot accumulate signaling backlog.
        for retry_key, answer in retry_items:
            if self._webrtc_answer_retries.get(retry_key) is not answer:
                continue
            if (
                answer.session_id != self.simulation_session_id
                or self._webrtc_generations.get(retry_key) != answer.generation
            ):
                self._webrtc_answer_retries.pop(retry_key, None)
                continue
            sent = self._send_best_effort(
                client,
                "webrtc_signal",
                target_id=answer.source_id,
                payload=answer.payload,
                lease_id=self.simulation_session_id,
                trace_context=answer.trace_context,
            )
            if sent:
                self._webrtc_answer_retries.pop(retry_key, None)
            self._diagnostic(
                "webrtc",
                dedupe=(
                    f"answer:{answer.session_id}:{answer.stream}:"
                    f"{answer.generation}:{'sent' if sent else 'retry'}"
                ),
                source=self.endpoint_id,
                target=answer.source_id,
                stream=answer.stream,
                state="answer-sent" if sent else "answer-retry",
            )

    def _queue_webrtc_answer_retry(
        self,
        key: tuple[str, str, str],
        answer: _PendingWebRtcAnswer,
    ) -> None:
        if key not in self._webrtc_answer_retries and len(
            self._webrtc_answer_retries
        ) >= _MAX_WEBRTC_ANSWER_RETRIES:
            oldest_key = next(iter(self._webrtc_answer_retries), None)
            if oldest_key is not None:
                self._webrtc_answer_retries.pop(oldest_key, None)
                self._diagnostic(
                    "webrtc",
                    dedupe="answer-retry-queue-full",
                    source=self.endpoint_id,
                    target=oldest_key[0],
                    stream=oldest_key[2],
                    state="evicted",
                    reason="bounded answer retry queue reached its limit",
                )
        self._webrtc_answer_retries[key] = answer

    def _send_best_effort(
        self,
        client: Any,
        message_type: str,
        *,
        target_id: Optional[str] = None,
        payload: Optional[Mapping[str, object]] = None,
        lease_id: str = "",
        trace_context: Optional[Mapping[str, str]] = None,
    ) -> bool:
        kwargs: dict[str, object] = {
            "payload": dict(payload or {}),
            "lease_id": lease_id,
        }
        if target_id is not None:
            kwargs["target_id"] = target_id
        if trace_context is not None:
            kwargs["trace_context"] = trace_context
        try:
            client.send(message_type, **kwargs)
        except DdsTransportError as exc:
            self._diagnostic(
                "send",
                dedupe=f"{message_type}:{target_id or 'authority'}",
                source=self.endpoint_id,
                target=target_id or "authority",
                type=message_type,
                state="retrying",
                reason=str(exc),
            )
            return False
        return True

    def _diagnostic(
        self,
        event: str,
        *,
        dedupe: str,
        interval: float = 5.0,
        **fields: object,
    ) -> None:
        now = time.monotonic()
        previous = self._diagnostic_seen.get(dedupe)
        if previous is not None and now - previous < interval:
            return
        self._diagnostic_seen[dedupe] = now
        rendered = " ".join(
            f"{key}={str(value).replace(chr(10), ' ')[:160]}"
            for key, value in fields.items()
        )
        print(f"[sim-dds] event={event} {rendered}", flush=True)

    def _run(self) -> None:
        capabilities = [
            CAPABILITY_MOTION_ARM,
            CAPABILITY_MOTION_GO2,
            CAPABILITY_SIM_MOCK_HUG,
            'simulation.timed_arm.v1', 'simulation.timed_home.v1', 'simulation.timed_hug.v1',
        ]
        if self.state.home_gait_enabled:
            from elesim_protocol.messages import HOME_GAIT_CAPABILITY, HOME_DIAGONAL_CAPABILITY, HOME_LOCAL_BRAKE_CAPABILITY
            capabilities.extend((HOME_GAIT_CAPABILITY, HOME_DIAGONAL_CAPABILITY, HOME_LOCAL_BRAKE_CAPABILITY))
        if self.state.linear_velocity_enabled:
            capabilities.append(LINEAR_VELOCITY_CAPABILITY)
        if self.demo:
            capabilities.clear()
        if self.sim_only:
            capabilities.extend((CAPABILITY_MOTION_ARM, "simulation.timed_arm.v1", SIM_CAPABILITY))
        else:
            capabilities.append(CAPABILITY_ROBOT_STATE_MIRROR)
            capabilities.append(CAPABILITY_PRESENTATION_TARGET)
        if self.scene_rebuild_enabled:
            capabilities.append(CAPABILITY_SIM_SCENE_REBUILD)
        if "rgbd" in self.streams:
            capabilities.append(CAPABILITY_STREAM_RGBD)
        if "observer" in self.streams:
            capabilities.append(CAPABILITY_STREAM_OBSERVER)
        if "hand_eye_preview" in self.streams:
            capabilities.append(CAPABILITY_STREAM_HAND_EYE_PREVIEW)
        endpoint_kwargs: dict[str, Any] = {
            "settings": self.settings,
            "trace_context_provider": current_trace_context,
            "turn_credential_provider": self.turn_credential_provider,
        }
        if self.endpoint_factory is PeerClient:
            endpoint_kwargs["node_factory"] = SimDdsNode
        if self.simulation_session_ready_provider is not None:
            endpoint_kwargs["simulation_session_ready_provider"] = (
                self.simulation_session_ready_provider
            )
        client = self.endpoint_factory(
            EndpointDescriptor(
                self.endpoint_id,
                "sim",
                tuple(capabilities),
                streams=self.streams,
            ),
            **endpoint_kwargs,
        )
        identity = getattr(getattr(client, "node", None), "identity", None)
        if not isinstance(identity, PeerIdentity):
            raise RuntimeError("sim DDS peer did not expose its boot identity")
        self.peer_identity = identity
        self.ready.set()
        was_registered = client.registered
        try:
            while not self.stop_event.is_set():
                try:
                    client.heartbeat()
                    # Keep simulation commands responsive independently of the
                    # slower discovery/diagnostic heartbeat cadence.  Camera
                    # deltas are coalesced at both ends, so a 10 ms poll does
                    # not create an unbounded queue.
                    for message in client.receive(timeout_ms=10):
                        self.handle_envelope(client, message)
                    self._flush_webrtc_answers(client)
                    if was_registered and not client.registered:
                        self.revoke_lease()
                        self.revoke_simulation_session()
                    was_registered = client.registered
                    self.flush_telemetry(client)
                    self.flush_simulation_status(client)
                    self.flush_simulation_results(client)
                except DdsTransportError as exc:
                    self._diagnostic(
                        "transport",
                        dedupe="loop",
                        source=self.endpoint_id,
                        state="retrying",
                        reason=str(exc),
                    )
                    self.stop_event.wait(0.1)
        except SimDdsUnavailable as exc:
            self._diagnostic("transport", dedupe="lost", state="stopped", reason=str(exc))
        finally:
            self.ready.clear()
            self.revoke_lease()
            self.revoke_simulation_session()
            try:
                client.close()
            except SimDdsUnavailable:
                # A lost writer cannot deliver PeerClient's final notices.
                # Existing authority has already been revoked locally.
                pass
            finally:
                if isinstance(client.node, SimDdsNode):
                    client.node.close()
                if self._webrtc_executor is not None:
                    self._webrtc_executor.shutdown(wait=False, cancel_futures=True)


__all__ = ["SimEndpoint"]
