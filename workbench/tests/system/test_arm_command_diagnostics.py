"""Exercise operator → Pilot → Robot → operator with an in-memory DDS carrier."""
import threading

import pytest

from elesim_pilot.operator import OperatorDispatcher
from elesim_protocol import EndpointDescriptor, PeerClient
from elesim_ui.operator_session import OperatorSession
from workbench.tests.apps.pilot.test_connection import connection
from workbench.tests.apps.pilot.test_operator import ViewService, ViewState
from workbench.tests.apps.robot.test_runtime import FakeNativeArm, runtime
from workbench.tests.protocol.test_peer_client import _Bus


@pytest.mark.parametrize("outcome", ["accepted", "rejected", "DDS rejected", "observe only"])
def test_manual_command_diagnostic_roundtrip(outcome, capsys, monkeypatch):
    bus = _Bus()
    def client(name, role):
        return PeerClient(EndpointDescriptor(name, role, ("motion.arm",) if role == "robot" else ()),
                          node_factory=bus.factory)

    ui, pilot, robot = client("ui-a", "ui"), client("pilot-a", "pilot"), client("robot-a", "robot")
    control, sink, _ = connection()
    control._active_endpoint = pilot
    control._connection_thread_ident = threading.get_ident()
    def pump():
        for message in pilot.receive():
            control.handle_envelope(pilot, message)

    class OperatorService(ViewService):
        @property
        def arm_trajectory(self):
            return {"arm_command": control.arm_command_status()}

        def home_controls(self):
            # Fixed post-check target. Geometry has a separate test suite.
            control.send_manual_arm(dict(command="target", source="manual_arm", q=[-.1, 0., 0., 0.]),
                                    control.motion_route())

    control.operator_handler = OperatorDispatcher(ViewState(), OperatorService()).handle
    session = OperatorSession(ui_id="ui-a", pilot_id="pilot-a", autostart=False)
    drive, _ = runtime()
    drive.hw = FakeNativeArm()
    writes = []
    drive.hw.manual_q = writes.append
    pilot.send("discover", payload={"role":"robot"})
    pump()
    if outcome == "observe only":
        found = control.arm_command_status()
        assert found["discovered"] and not found.get("lease_reply") and not found["fresh"]
    grant, = robot.receive()
    drive.grant_lease("pilot-a", grant.lease_id)
    drive.torque_enabled = outcome != "rejected"
    measurement = drive.hw.snapshot()
    measurement.valid = True
    measurement.torque_enabled = drive.torque_enabled
    drive.hw.snapshot = lambda: measurement
    pump()
    if outcome == "observe only":
        def snapshot():
            session.request_snapshot()
            session.run_cycle(ui)
            pump()
            session.run_cycle(ui)
            assert session.status.pilot_discovered and session.status.pilot_online
            return session.service_value("arm_trajectory", {})["arm_command"]

        receipt = snapshot()
        assert receipt["lease_reply"] and not receipt["fresh"] and "owner" not in receipt
        from types import SimpleNamespace
        from elesim_ui.panels import live_visual_status as view

        tables = {}
        monkeypatch.setattr(view, "_draw_columns_table", lambda panel, key, headers, cells, **kwargs:
                            tables.update({key: cells}))
        monkeypatch.setattr(view, "_draw_go2_torque_table", lambda *args: None)
        monkeypatch.setattr(view, "_line", lambda *args, **kwargs: None)
        panel = SimpleNamespace(_host_state=None, service=SimpleNamespace(session=session),
                                state=SimpleNamespace(perception_running=False))
        for currents, load, expected in [
            ([-97, 0, 123, -42], 375, ("-97mA", "0mA", "123mA", "-42mA", "37.5%")),
            ([0, 218, -77, 400], 0, ("0mA", "218mA", "-77mA", "400mA", "0%")),
            ([31, 2, 0, -1], None, ("31mA", "2mA", "0mA", "-1mA", "-")),
        ]:
            measurement.sampled_at += .01
            measurement.currents_ma = dict(enumerate(currents, 1))
            measurement.claw_load_permille = load
            drive._monitor_hardware(drive.clock(), force=True)
            robot.send("telemetry", target_id="pilot-a", lease_id=grant.lease_id, payload=drive.state())
            pump()
            fresh = snapshot()
            assert fresh["fresh"] and fresh["owner"] == "pilot-a", (fresh, session.status)
            assert fresh["currents"] == {str(i): v for i, v in enumerate(currents, 1)}
            view._draw_hardware_brief(panel)
            assert tables["hardware_current_table"] == expected
        assert "sent" not in fresh and not writes and not list(robot.receive())
        assert grant.lease_id not in repr(fresh)
        return
    if outcome == "DDS rejected":
        robot._motion_authority.revoke(now=robot.clock())
        robot._owned_motion = None
        drive.revoke_lease()
    else:
        robot.send("telemetry", target_id="pilot-a", lease_id=grant.lease_id, payload=drive.state())
        pump()

    request = session.submit("service_call", "home_controls")
    session.run_cycle(ui)
    pump()
    session.run_cycle(ui)
    assert session.status.pilot_discovered and session.status.pilot_online
    before = session.service_value("arm_trajectory", {})["arm_command"]
    assert before["sent"]["robot"] == "unconfirmed"
    assert before["sent"]["request_id"] == request
    # The successful operator reply immediately schedules another view.
    pump()
    session.run_cycle(ui)
    inbound = list(robot.receive())
    if outcome == "DDS rejected":
        assert not inbound
    else:
        command, = inbound
        assert command.message_id == before["sent"]["id"]
        ok, reason = drive.apply(command)
        robot.send("ack", target_id=command.source_id, lease_id=command.lease_id,
                   payload=dict(reply_to=command.message_id, ok=ok, reason=reason))
    pump()
    session.request_snapshot()
    session.run_cycle(ui)
    pump()
    session.run_cycle(ui)
    after = session.service_value("arm_trajectory", {})["arm_command"]
    assert after["sent"]["robot"] == outcome
    assert len(writes) == int(outcome == "accepted")
    if outcome == "rejected":
        assert after["sent"]["reason"] == "arm_torque_off"
        assert after["torque"] is False and after["owner"] == "pilot-a"
        assert after["limits"] == dict.fromkeys("1234", 4400)
    if outcome == "DDS rejected":
        assert after["sent"]["reason"] and "owner" not in after
    assert grant.lease_id not in repr(after) + capsys.readouterr().out
