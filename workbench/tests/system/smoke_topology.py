#!/usr/bin/env python3
"""Four-process Router-free DDS topology smoke test.

This test deliberately uses separate OS processes and the generated ROSIDL
package.  Missing ROS 2 or ``elesim_interfaces`` is a failed required gate,
not a successful skip; the generated Developer environment is the canonical
place to execute the real RMW path.
"""

from __future__ import annotations

import importlib.util
import multiprocessing as mp
import os
import queue
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any

from elesim_protocol import (
    CAPABILITY_GO2_SIT,
    CAPABILITY_MOTION_ARM,
    CAPABILITY_OPERATOR_CONTROL,
    CAPABILITY_ROBOT_STATE_MIRROR,
    CAPABILITY_PRESENTATION_TARGET,
    DdsRuntimeSettings,
    EndpointDescriptor,
    MotionCommandRequest,
    OpenSimulationSessionRequest,
    OperatorViewSnapshot,
    PeerClient,
    SimulationCommandRequest,
    SimulationResultPayload,
    SimulationStatusPayload,
    TelemetryPayload,
    WebRtcSignalPayload,
)


TIMEOUT_S = float(os.environ.get("ELESIM_TOPOLOGY_TIMEOUT_S", "20"))
SIM_REQUESTS = {
    "origin-smoke": "reset_mirror_origin",
    "command-smoke": "pause",
    "ghost-display-smoke": "set_arm_ghost",
    "ik-display-smoke": "set_ik_target",
}
EXPECTED = {
    "pilot:ack",
    "pilot:arm-feedback",
    "pilot:operator",
    "pilot:selected",
    "pilot:renewal-lost",
    "pilot:reselected",
    "pilot:imu_model",
    "robot:lease",
    "robot:motion",
    "robot:recovered-motion",
    "robot:go2-sit",
    "robot:imu_model",
    "robot:motor-tuning",
    "robot:arm-profile",
    "sim:command",
    "sim:ik-target", "sim:arm-ghost",
    "sim:robot-mirror",
    "sim:mirror-origin",
    "sim:presentation-route",
    "sim:session",
    "sim:webrtc",
    "ui:answer",
    "ui:opened",
    "ui:operator",
    "ui:imu_model",
    *(f"ui:result:{command}" for command in SIM_REQUESTS.values()),
    "ui:status",
    "ui:go2-fault",
    "ui:go2-fault-cleared",
    "ui:go2-leveling",
    "ui:go2-standing",
}


def _settings() -> DdsRuntimeSettings:
    return DdsRuntimeSettings(
        system_id=os.environ.get("ELESIM_TOPOLOGY_SYSTEM_ID", "elesim_smoke"),
        domain_id=int(os.environ.get("ELESIM_TOPOLOGY_DOMAIN_ID", "177")),
        rmw_implementation=os.environ.get(
            "ELESIM_TOPOLOGY_RMW",
            "rmw_cyclonedds_cpp",
        ),
        security_profile="trusted-network",
        heartbeat_timeout_s=4.0,
    )


def _report(results: Any, value: str) -> None:
    results.put(str(value))


def _wait_barrier(barrier: Any) -> None:
    barrier.wait(timeout=TIMEOUT_S)


def _run_child(role: str, results: Any, target: Callable[[], None]) -> None:
    try:
        target()
    except BaseException as exc:
        _report(results, f"error:{role}:{exc!r}\n{traceback.format_exc()}")


def _robot_process(barrier: Any, stop: Any, results: Any) -> None:
    def run() -> None:
        from elesim_robot.main import publish_mirror_telemetry
        peer = PeerClient(
            EndpointDescriptor(
                "robot-smoke",
                "robot",
                (CAPABILITY_MOTION_ARM, CAPABILITY_GO2_SIT),
            ),
            settings=_settings(),
        )
        _wait_barrier(barrier)
        revoked_lease = ""
        try:
            while not stop.is_set():
                peer.heartbeat()
                publish_mirror_telemetry(peer, {
                    "go2_pose_source": "measured",
                    "go2": {"position": [3., 4., .3], "rpy": [.1, .2, 1.]},
                    "q": [-0.1, 0.2, 0.3, -0.3], "q_source": "measured",
                })
                for message in peer.receive(timeout_ms=20):
                    if message.message_type == "lease_granted":
                        _report(results, "robot:lease")
                    elif message.message_type == "motion_command":
                        command = MotionCommandRequest.from_payload(message.payload or {})
                        _report(results, "robot:motion")
                        if revoked_lease and message.lease_id != revoked_lease:
                            _report(results, "robot:recovered-motion")
                        if command.command == "set_imu_model":
                            _report(results, "robot:imu_model")
                        if command.command == "set_arm_profile":
                            assert command.raw["profile"] == "compliant"
                            _report(results, "robot:arm-profile")
                        if command.command == "set_motor_tuning":
                            assert command.raw == {
                                "command": "set_motor_tuning", "motor_id": 3,
                                "position": {"p": 1200, "i": 0, "d": 4}, "goal_current_ma": 300,
                            }
                            _report(results, "robot:motor-tuning")
                        if command.raw.get("go2_sport_pose") == "sit_down":
                            _report(results, "robot:go2-sit")
                        peer.send(
                            "ack",
                            target_id=message.source_id,
                            lease_id=message.lease_id,
                            payload={
                                "reply_to": message.message_id,
                                "ok": True,
                                "reason": "smoke",
                            },
                        )
                        mono, wall = time.monotonic(), time.time()
                        peer.send(
                            "telemetry",
                            target_id=message.source_id,
                            lease_id=message.lease_id,
                            payload={
                                "q": [-0.1, 0.0, 0.0, 0.0],
                                "q_source": "measured",
                                "torque_enabled": False,
                                "lease_active": True,
                                "measurement_monotonic_s": mono,
                                "slam_arm_samples": [
                                    [wall-.01, mono-.01, -.101, 0., 0., 0.],
                                    [wall, mono, -.1, 0., 0., 0.],
                                ],
                                "motor_current_limits_ma": dict.fromkeys("1234", 2500),
                                "motor_currents_ma": {"1": 0, "2": -12},
                                **({
                                    "imu_model": {"id": "identity", "version": 1},
                                    "imu_model_selection_id": command.raw["selection_id"],
                                } if command.command == "set_imu_model" else {}),
                            },
                        )
                        if command.command == "torque_off" and not revoked_lease:
                            # Fault injection: owner lost authority, but its
                            # release notification never reached Pilot.
                            revoked_lease = message.lease_id
                            peer._motion_authority.revoke(now=peer.clock())
                            peer._owned_motion = None
        finally:
            peer.close()

    _run_child("robot", results, run)


def _controller_process(barrier: Any, stop: Any, results: Any) -> None:
    def run() -> None:
        peer = PeerClient(
            EndpointDescriptor(
                "pilot-smoke",
                "pilot",
                (CAPABILITY_OPERATOR_CONTROL,),
            ),
            settings=_settings(),
        )
        _wait_barrier(barrier)
        selected = False
        renewal_lost = False
        lease_id = ""
        last_selection_at = 0.0
        last_motion_at = 0.0
        motion_attempts = 0
        pending_motion = {}
        model_requested = False
        model_confirmed = False
        last_model_at = 0.0
        last_presentation_at = 0.0
        try:
            while not stop.is_set():
                peer.heartbeat()
                now = time.monotonic()
                robot_peer = peer.node.resolve("robot-smoke")
                sim_peer = peer.node.resolve("sim-smoke")
                if (robot_peer is not None and sim_peer is not None
                        and CAPABILITY_PRESENTATION_TARGET in sim_peer.descriptor.capabilities
                        and now - last_presentation_at >= 1.0):
                    peer.send("presentation_target", target_id="sim-smoke", payload={
                        "robot_id": "robot-smoke", "robot_boot_id": robot_peer.identity.boot_id,
                    })
                    last_presentation_at = now
                if not selected and now - last_selection_at >= 1.0:
                    discovery = peer.send(
                        "discover",
                        payload={"role": "robot"},
                    )
                    endpoints = list((discovery.payload or {}).get("endpoints", []))
                    if any(
                        endpoint.get("endpoint_id") == "robot-smoke"
                        for endpoint in endpoints
                    ):
                        peer.send(
                            "select_target",
                            payload={"target_id": "robot-smoke"},
                        )
                        last_selection_at = now
                for message in peer.receive(timeout_ms=20):
                    if message.message_type == "target_selected":
                        selected = True
                        lease_id = message.lease_id
                        _report(results, "pilot:selected")
                        if renewal_lost:
                            motion_attempts = 0
                            _report(results, "pilot:reselected")
                    elif message.message_type == "target_lost":
                        if (message.payload or {}).get("reason") == "motion_lease_renewal_rejected":
                            renewal_lost = True
                            _report(results, "pilot:renewal-lost")
                        selected = False
                        pending_motion.clear()
                        lease_id = ""
                        model_confirmed = False
                    elif message.message_type == "operator_intent":
                        request_id = str((message.payload or {}).get("request_id", ""))
                        if (message.payload or {}).get("name") == "select_imu_model":
                            model_requested = True
                        peer.send(
                            "operator_result",
                            target_id=message.source_id,
                            payload={
                                "request_id": request_id,
                                "ok": True,
                                "result": (OperatorViewSnapshot(state={}, service={"arm_trajectory": {
                                    "arm_command": {"lease_reply": bool(selected and lease_id)},
                                    "phase": "failed", "reason": "collision at sample 11",
                                    "failure_origin": {"request_id": "plan-before-snapshot",
                                                       "failed_utc": "2026-12-22T09:34:26Z"},
                                }}).to_payload() if request_id == "operator-smoke" else {"pong": True}),
                            },
                        )
                        _report(results, "pilot:operator")
                    elif message.message_type == "ack":
                        ack = message.payload or {}
                        route = pending_motion.get(ack.get("reply_to"))
                        if (route == (message.source_id, message.source_boot_id, message.lease_id)
                                and message.lease_id == lease_id and ack.get("ok") is True):
                            _report(results, "pilot:ack")
                    elif message.message_type == "telemetry":
                        if (robot_peer and message.source_id == "robot-smoke"
                                and message.source_boot_id == robot_peer.identity.boot_id
                                and lease_id and message.lease_id == lease_id):
                            feedback = TelemetryPayload.from_payload(message.payload).raw
                            assert feedback["motor_current_limits_ma"] == dict.fromkeys("1234", 2500)
                            assert feedback["motor_currents_ma"] == {"1": 0, "2": -12}
                            assert feedback["lease_active"] is True and feedback["torque_enabled"] is False
                            assert feedback["q_source"] == "measured"
                            rows = feedback["slam_arm_samples"]
                            assert len(rows) == 2 and rows[1][1] == feedback["measurement_monotonic_s"]
                            assert list(rows[1][2:]) == list(feedback["q"])
                            _report(results, "pilot:arm-feedback")
                        if (
                            model_requested
                            and (message.payload or {}).get("imu_model_selection_id") == "smoke-selection"
                            and message.lease_id == lease_id
                        ):
                            model_confirmed = True
                            _report(results, "pilot:imu_model")
                # Motion deliberately uses volatile best-effort keep-last-1
                # delivery.  Exercise the bounded command stream used by the
                # runtime instead of assuming that one first sample can arrive
                # before a newly-created motion writer/reader pair matches.
                if (
                    selected
                    and motion_attempts < 20
                    and now - last_motion_at >= 0.1
                ):
                    payload = {"command": "torque_off"}
                    if renewal_lost and robot_peer is not None:
                        assert CAPABILITY_GO2_SIT in robot_peer.descriptor.capabilities
                        payload = {"command": "target", "go2_sport_pose": "sit_down"}
                        if motion_attempts % 3 == 2:
                            payload = {"command": "set_arm_profile", "profile": "compliant"}
                        elif motion_attempts % 3 == 1:
                            # Transport only. The smoke Robot has no motor bus.
                            payload = {"command": "set_motor_tuning", "motor_id": 3,
                                       "position": {"p": 1200, "i": 0, "d": 4}, "goal_current_ma": 300}
                    sent = peer.send(
                        "motion_command",
                        target_id="robot-smoke",
                        lease_id=lease_id,
                        payload=payload,
                    )
                    if robot_peer is not None:
                        pending_motion[sent.message_id] = ("robot-smoke", robot_peer.identity.boot_id, lease_id)
                    motion_attempts += 1
                    last_motion_at = now
                if selected and model_requested and not model_confirmed and now - last_model_at >= 0.1:
                    peer.send(
                        "motion_command", target_id="robot-smoke", lease_id=lease_id,
                        payload={
                            "command": "set_imu_model", "selection_id": "smoke-selection",
                            "model": {"schema_version": 1, "id": "identity", "version": 1,
                                      "program": {"nodes": [
                                          {"op": "q", "index": index} for index in range(4)
                                      ], "outputs": [0, 1, 2, 3]}},
                        },
                    )
                    last_model_at = now
        finally:
            peer.close()

    _run_child("pilot", results, run)


def _sim_process(barrier: Any, stop: Any, results: Any) -> None:
    def run() -> None:
        from elesim_protocol import SimMappingConfig
        from elesim_sim.control_state import SimulationStateSource
        from elesim_sim.endpoint import SimEndpoint

        state = SimulationStateSource(SimMappingConfig())
        mirror = SimEndpoint(endpoint_id="sim-smoke", state=state, streams={},
                             mirror_robot_id="robot-smoke")
        peer = PeerClient(
            EndpointDescriptor("sim-smoke", "sim", (CAPABILITY_ROBOT_STATE_MIRROR, CAPABILITY_PRESENTATION_TARGET)),
            settings=_settings(),
        )
        _wait_barrier(barrier)
        active_session = ""
        ui_id = ""
        status_sent = False
        try:
            while not stop.is_set():
                peer.heartbeat()
                for message in peer.receive(timeout_ms=20):
                    if message.message_type == "presentation_target":
                        mirror.handle_envelope(peer, message)
                        if mirror._mirror_expected_boot == (message.payload or {}).get("robot_boot_id"):
                            _report(results, "sim:presentation-route")
                    elif message.message_type == "telemetry":
                        mirror.handle_envelope(peer, message)
                        if state.estimate_q().roll_rad == 0.2:
                            _report(results, "sim:robot-mirror")
                        if state.go2_base_pos() == (0., 0., .3) and state.go2_base_rpy() == (.1, .2, 0.):
                            _report(results, "sim:mirror-origin")
                    elif message.message_type == "simulation_session_granted":
                        mirror.handle_envelope(peer, message)
                        active_session = message.lease_id
                        ui_id = str((message.payload or {}).get("ui_id", ""))
                        _report(results, "sim:session")
                    elif message.message_type == "simulation_command":
                        command = SimulationCommandRequest.from_payload(
                            message.payload or {}
                        )
                        if command.command == "reset_mirror_origin":
                            mirror.handle_envelope(peer, message)
                            continue
                        if command.command == "set_arm_ghost":
                            assert len(command.arguments["preview"]["positions"]) == 2
                            _report(results, "sim:arm-ghost")
                        if command.command == "set_ik_target":
                            assert command.arguments == {"position": [0.1, -0.2, 0.3], "direction": [0.0, 0.0, 1.0]}
                            _report(results, "sim:ik-target")
                        peer.send(
                            "simulation_result",
                            target_id=message.source_id,
                            lease_id=message.lease_id,
                            payload=SimulationResultPayload(
                                request_id=command.request_id,
                                session_id=command.session_id,
                                command=command.command,
                                ok=True,
                                reason="smoke",
                            ).to_payload(),
                        )
                        _report(results, "sim:command")
                    elif message.message_type == "webrtc_signal":
                        offer = WebRtcSignalPayload.from_payload(
                            message.payload or {}
                        )
                        peer.send(
                            "webrtc_signal",
                            target_id=message.source_id,
                            lease_id=message.lease_id,
                            payload=WebRtcSignalPayload(
                                session_id=offer.session_id,
                                stream=offer.stream,
                                signal="answer",
                                sdp="v=0\r\ns=elesim-smoke\r\n",
                                type="answer",
                            ).to_payload(),
                        )
                        _report(results, "sim:webrtc")
                if active_session and ui_id and not status_sent:
                    for stage in ('to_stand', 'stand'):
                        peer.send('telemetry', target_id=ui_id, payload={
                            'go2_locomotion_stage': stage,
                            'go2_base_pos': [.2, 0., .3],
                            'go2_base_rpy': [.01, -.01, 0.],
                        })
                    for fault in ("GPU MPC produced no finite force trajectory", ""):
                        peer.send("telemetry", target_id=ui_id, payload={
                            "go2_controller_fault": fault,
                        })
                    peer.send(
                        "simulation_status",
                        lease_id=active_session,
                        payload=SimulationStatusPayload(
                            epoch=1,
                            paused=False,
                            speed=1.0,
                            debug_visible=False,
                            sim_time_s=0.0,
                        ).to_payload(),
                    )
                    status_sent = True
        finally:
            peer.close()

    _run_child("sim", results, run)


def _ui_response(message, session_id: str) -> str:
    payload = message.payload or {}
    if message.message_type == "operator_result":
        expected = {"operator-smoke": "ui:operator", "imu-model-smoke": "ui:imu_model"}
        assert message.source_id == "pilot-smoke", message.source_id
        assert payload.get("ok") is True and payload.get("request_id") in expected, payload
        if payload["request_id"] == "operator-smoke":
            view = OperatorViewSnapshot.from_payload(payload["result"])
            assert type(view.service["arm_trajectory"]["arm_command"]["lease_reply"]) is bool
            assert view.service["arm_trajectory"]["failure_origin"] == {
                "request_id": "plan-before-snapshot", "failed_utc": "2026-12-22T09:34:26Z"}
        return expected[payload["request_id"]]

    result = SimulationResultPayload.from_payload(payload)
    assert message.source_id == "sim-smoke", message.source_id
    assert session_id and result.session_id == session_id == message.lease_id, (
        f"expected session {session_id!r}, envelope lease {message.lease_id!r}, result {result!r}"
    )
    assert result.request_id in SIM_REQUESTS, f"unexpected simulation response {result!r}"
    command = SIM_REQUESTS[result.request_id]
    assert result.ok and result.command == command, f"expected successful {command}, got {result!r}"
    return f"ui:result:{result.command}"


def _ui_process(barrier: Any, stop: Any, results: Any) -> None:
    def run() -> None:
        peer = PeerClient(
            EndpointDescriptor("ui-smoke", "ui", ()),
            settings=_settings(),
        )
        _wait_barrier(barrier)
        operator_sent = False
        model_sent = False
        open_sent = False
        session_id = ""
        simulation_sent = False
        go2_fault_seen = False
        try:
            while not stop.is_set():
                peer.heartbeat()
                discovery = peer.send("discover", payload={})
                endpoints = {
                    str(endpoint.get("endpoint_id", ""))
                    for endpoint in (discovery.payload or {}).get("endpoints", [])
                }
                if "pilot-smoke" in endpoints and not operator_sent:
                    peer.send(
                        "operator_intent",
                        target_id="pilot-smoke",
                        payload={
                            "request_id": "operator-smoke",
                            "operation": "view_snapshot",
                            "name": "",
                            "args": [],
                            "kwargs": {},
                        },
                    )
                    operator_sent = True
                if "pilot-smoke" in endpoints and operator_sent and not model_sent:
                    peer.send(
                        "operator_intent", target_id="pilot-smoke",
                        payload={
                            "request_id": "imu-model-smoke", "operation": "service_call",
                            "name": "select_imu_model", "args": ["identity"], "kwargs": {},
                        },
                    )
                    model_sent = True
                if "sim-smoke" in endpoints and not open_sent:
                    peer.send(
                        "open_simulation_session",
                        payload=OpenSimulationSessionRequest(
                            request_id="open-smoke",
                            sim_id="sim-smoke",
                            streams=("observer",),
                        ).to_payload(),
                    )
                    open_sent = True
                for message in peer.receive(timeout_ms=20):
                    if message.message_type in {"operator_result", "simulation_result"}:
                        _report(results, _ui_response(message, session_id))
                    elif message.message_type == "simulation_session_opened":
                        session_id = message.lease_id
                        _report(results, "ui:opened")
                    elif message.message_type == "simulation_status":
                        SimulationStatusPayload.from_payload(message.payload or {})
                        _report(results, "ui:status")
                    elif message.message_type == "telemetry" and message.source_id == "sim-smoke":
                        body = TelemetryPayload.from_payload(message.payload or {}).raw
                        stage = body.get('go2_locomotion_stage')
                        if stage in {'to_stand', 'stand'}:
                            assert body['go2_base_pos']==[.2, 0., .3]
                            _report(results, 'ui:go2-leveling' if stage=='to_stand' else 'ui:go2-standing')
                        fault = body.get('go2_controller_fault')
                        if fault == "GPU MPC produced no finite force trajectory":
                            go2_fault_seen = True
                            _report(results, "ui:go2-fault")
                        elif fault == "" and go2_fault_seen:
                            _report(results, "ui:go2-fault-cleared")
                    elif message.message_type == "webrtc_signal":
                        answer = WebRtcSignalPayload.from_payload(
                            message.payload or {}
                        )
                        if answer.signal == "answer":
                            _report(results, "ui:answer")
                if session_id and not simulation_sent:
                    robot = peer.node.resolve("robot-smoke")
                    if robot is None:
                        continue
                    peer.send(
                        "simulation_command", target_id="sim-smoke", lease_id=session_id,
                        payload=SimulationCommandRequest(
                            request_id="origin-smoke", session_id=session_id,
                            command="reset_mirror_origin", arguments={
                                "robot_id": "robot-smoke", "robot_boot_id": robot.identity.boot_id,
                                "ttl_s": 2.},
                        ).to_payload(),
                    )
                    peer.send(
                        "simulation_command",
                        target_id="sim-smoke",
                        lease_id=session_id,
                        payload=SimulationCommandRequest(
                            request_id="command-smoke",
                            session_id=session_id,
                            command="pause",
                            arguments={},
                        ).to_payload(),
                    )
                    peer.send(
                        "simulation_command", target_id="sim-smoke", lease_id=session_id,
                        payload=SimulationCommandRequest(
                            request_id="ghost-display-smoke", session_id=session_id,
                            command="set_arm_ghost", arguments={"preview":{
                                "plan_id":"preview-smoke", "times_s":[0.,1.],
                                "positions":[[-.1,0,0,0],[-.11,.1,0,0]],
                                "base":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}},
                        ).to_payload(),
                    )
                    peer.send(
                        "simulation_command", target_id="sim-smoke", lease_id=session_id,
                        payload=SimulationCommandRequest(
                            request_id="ik-display-smoke", session_id=session_id,
                            command="set_ik_target", arguments={
                                "position": [0.1, -0.2, 0.3], "direction": [0.0, 0.0, 1.0]},
                        ).to_payload(),
                    )
                    peer.send(
                        "webrtc_signal",
                        target_id="sim-smoke",
                        lease_id=session_id,
                        payload=WebRtcSignalPayload(
                            session_id=session_id,
                            stream="observer",
                            signal="offer",
                            sdp="v=0\r\ns=elesim-smoke\r\n",
                            type="offer",
                        ).to_payload(),
                    )
                    simulation_sent = True
        finally:
            peer.close()

    _run_child("ui", results, run)


def _runtime_available() -> bool:
    try:
        return (
            importlib.util.find_spec("rclpy") is not None
            and importlib.util.find_spec("elesim_interfaces.msg") is not None
        )
    except ModuleNotFoundError:
        return False


def main() -> int:
    if not _runtime_available():
        print(
            "ERROR: ROS 2 rclpy and generated elesim_interfaces are required; "
            "run this required smoke test in the generated Developer environment.",
            file=sys.stderr,
        )
        return 2

    context = mp.get_context("spawn")
    barrier = context.Barrier(4)
    stop = context.Event()
    results = context.Queue()
    processes = (
        context.Process(
            target=_robot_process,
            args=(barrier, stop, results),
            name="elesim-smoke-robot",
        ),
        context.Process(
            target=_controller_process,
            args=(barrier, stop, results),
            name="elesim-smoke-pilot",
        ),
        context.Process(
            target=_sim_process,
            args=(barrier, stop, results),
            name="elesim-smoke-sim",
        ),
        context.Process(
            target=_ui_process,
            args=(barrier, stop, results),
            name="elesim-smoke-ui",
        ),
    )
    for process in processes:
        process.start()

    observed: set[str] = set()
    errors: list[str] = []
    deadline = time.monotonic() + TIMEOUT_S
    try:
        while time.monotonic() < deadline and not EXPECTED <= observed:
            try:
                item = str(results.get(timeout=0.25))
            except queue.Empty:
                if any(
                    process.exitcode not in {None, 0}
                    for process in processes
                ):
                    break
                continue
            if item.startswith("error:"):
                errors.append(item)
            else:
                observed.add(item)
    finally:
        stop.set()
        for process in processes:
            process.join(timeout=5.0)
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)

    for process in processes:
        if process.exitcode not in {0, None}:
            errors.append(f"{process.name} exited with {process.exitcode}")
    missing = sorted(EXPECTED - observed)
    if errors or missing:
        if missing:
            errors.append("missing observations: " + ", ".join(missing))
        raise RuntimeError("\n".join(errors))
    print("Router-free four-process DDS topology smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
