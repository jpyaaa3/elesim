from dataclasses import replace
from types import SimpleNamespace

import pytest

from elesim_protocol import EndpointDescriptor, Envelope, PeerIdentity, SimMappingConfig
from elesim_sim.control_state import SimulationStateSource
from elesim_sim.endpoint import SimEndpoint


def setup_mirror(*, demo=False):
    state = SimulationStateSource(SimMappingConfig())
    endpoint = SimEndpoint(endpoint_id="sim-a", state=state, streams={}, mirror_robot_id="robot-a",
                           demo=demo)
    peer = SimpleNamespace(descriptor=EndpointDescriptor("robot-a", "robot"),
                           identity=PeerIdentity("robot-a", "boot-a"))
    client = SimpleNamespace(node=SimpleNamespace(resolve=lambda _id: peer))
    message = Envelope("telemetry", "robot-a", "sim-a", seq=10, source_boot_id="boot-a",
                       payload={"q": [-0.1, 0.2, 0.3, -0.3], "q_source": "measured"})
    return endpoint, state, peer, client, message


def test_demo_only_marks_advancing_complete_measurements_live(monkeypatch):
    now = [1.]
    monkeypatch.setattr("elesim_sim.endpoint.time.monotonic", lambda: now[0])
    endpoint, state, peer, client, msg = setup_mirror(demo=True)
    assert endpoint._mirror_status(False) == "independent"
    data = dict(msg.payload, measurement_monotonic_s=5., measurement_time_s=23., hardware_read_failures=0,
                go2_pose_source="measured",
                go2=dict(timestamp=23., position=[0., 0., .32], rpy=[0.]*3, leg_q=[.1]*12))
    endpoint.handle_envelope(client, replace(msg, payload=dict(data, measurement_time_s=22.6)))
    assert not state.robot_mirror_active
    endpoint.handle_envelope(client, replace(msg, payload=dict(data, go2={})))
    assert not state.robot_mirror_active
    endpoint.handle_envelope(client, replace(msg, payload=data))
    assert endpoint._mirror_status(False) == "measured"
    assert endpoint._mirror_status(True) == "held"
    now[0] += .36
    endpoint.handle_envelope(client, replace(msg, payload=data, seq=11))
    assert endpoint._mirror_status(False) == "held"
    assert state.estimate_q().roll_rad == .2
    peer.identity = PeerIdentity("robot-a", "restart")
    endpoint.handle_envelope(client, replace(msg, source_boot_id="restart", seq=1,
                                             payload=dict(data, measurement_monotonic_s=1.)))
    assert endpoint._mirror_status(False) == "measured"
    assert not endpoint.active_lease


def test_measured_pose_needs_no_motion_lease_and_never_sends_commands():
    endpoint, state, _peer, client, message = setup_mirror()
    endpoint.handle_envelope(client, message)
    assert state.estimate_q().roll_rad == 0.2
    assert not endpoint.active_lease
    # Client intentionally has no send method: this display path cannot actuate.
    assert state.go2_vel() == (0.0, 0.0, 0.0)
    assert state.robot_mirror_active
    state.apply_target({"command": "target", "q": [-0.1, 0, 0, 0]})
    assert not state.robot_mirror_active


def test_mirror_uses_measured_gripper_instead_of_default_open_state():
    endpoint, state, _peer, client, message = setup_mirror()
    endpoint.handle_envelope(client, replace(message, payload={**message.payload, "claw_closed": True}))
    assert state.claw_closed() is True
    endpoint.handle_envelope(client, replace(message, seq=11, payload={**message.payload, "claw_closed": False}))
    assert state.claw_closed() is False


@pytest.mark.parametrize("changes", [
    {"source_id": "other-robot"}, {"source_boot_id": "old-boot"},
    {"source_boot_id": ""}, {"target_id": "other-sim"},
    {"payload": {"q": [-0.1, 0.4, 0.3, -0.3]}},
    {"payload": {"q_source": "estimated", "q": [-0.1, 0.4, 0.3, -0.3]}},
    {"payload": {"q_source": "measured", "q": [-0.1, 0.4]}},
    {"payload": {"q_source": "measured", "q": [-0.1, True, 0.3, -0.3]}},
])
def test_untrusted_or_unmeasured_state_does_not_change_pose(changes):
    endpoint, state, _peer, client, message = setup_mirror()
    before = state.estimate_q()
    endpoint.handle_envelope(client, replace(message, **changes))
    assert state.estimate_q() == before
    assert not state.robot_mirror_active
    # A rejected envelope cannot consume the valid sample's sequence.
    endpoint.handle_envelope(client, message)
    assert state.estimate_q().roll_rad == .2


def test_sequence_replay_old_boot_and_new_robot_boot():
    endpoint, state, peer, client, message = setup_mirror()
    endpoint.handle_envelope(client, message)
    changed = {"q_source": "measured", "q": [-0.1, 0.5, 0.3, -0.3]}
    endpoint.handle_envelope(client, replace(message, seq=9, payload=changed))
    assert state.estimate_q().roll_rad == 0.2
    peer.identity = PeerIdentity("robot-a", "boot-b")
    endpoint.handle_envelope(client, replace(message, seq=20, payload=changed))
    assert state.estimate_q().roll_rad == 0.2
    endpoint.handle_envelope(client, replace(message, source_boot_id="boot-b", seq=1, payload=changed))
    assert state.estimate_q().roll_rad == 0.5


def test_no_discovered_robot_lost_peer_and_wrong_role_leave_pose_unchanged():
    for blocked in ("disabled", "lost", "wrong-role"):
        endpoint, state, peer, client, message = setup_mirror()
        before = state.estimate_q()
        if blocked == "disabled":
            endpoint.mirror_robot_id = ""
            client.node.discover = lambda **_: []
        elif blocked == "lost":
            client.node.resolve = lambda _: None
        elif blocked == "wrong-role":
            peer.descriptor = EndpointDescriptor("robot-a", "pilot")
        endpoint.handle_envelope(client, message)
        assert state.estimate_q() == before


def test_robot_mirror_takes_display_ownership_even_with_a_previous_sim_lease():
    endpoint, state, peer, client, message = setup_mirror()
    endpoint.grant_lease("pilot-a", "lease-a")
    endpoint.handle_envelope(client, message)
    assert state.estimate_q().roll_rad == 0.2
    assert endpoint._apply_motion(Envelope(
        "motion_command", "pilot-a", "sim-a", lease_id="lease-a", payload={"command": "target", "q": [0] * 4},
    )) == (False, "robot_present_sim_is_presentation_only")


def test_discovered_robot_blocks_sim_motion_before_first_telemetry_and_after_loss():
    endpoint, state, robot, client, telemetry = setup_mirror()
    endpoint.mirror_robot_id = ""
    endpoint.grant_lease("pilot-a", "lease-a")
    client.node.discover = lambda **kwargs: [robot]
    replies = []
    client.send = lambda *args, **kwargs: replies.append(kwargs["payload"])
    motion = Envelope("motion_command", "pilot-a", "sim-a", lease_id="lease-a",
        payload={"command": "target", "q": [-.1, .3, .1, -.1]}, seq=1)
    before = state.estimate_q()
    endpoint.handle_envelope(client, motion)
    assert replies[-1]["reason"] == "robot_present_sim_is_presentation_only"
    client.node.discover = lambda **kwargs: []
    client.node.resolve = lambda identity: None
    endpoint.handle_envelope(client, replace(motion, seq=2))
    assert len(replies) == 2
    assert replies[-1]["reason"] == "robot_present_sim_is_presentation_only"
    assert replies[-1]["ok"] is False
    assert state.estimate_q() == before


def test_selected_robot_route_rejects_wrong_pilot_boot_and_reordered_updates():
    endpoint, state, robot, client, telemetry = setup_mirror()
    endpoint = SimEndpoint(endpoint_id='sim-a', state=state, streams={})
    client.node.discover = lambda **kwargs: [robot]
    endpoint._select_discovered_robot(client)
    pilot = SimpleNamespace(descriptor=EndpointDescriptor("pilot-a", "pilot"),
                            identity=PeerIdentity("pilot-a", "pilot-boot"))
    other = SimpleNamespace(descriptor=EndpointDescriptor("robot-b", "robot"),
                            identity=PeerIdentity("robot-b", "boot-b"))
    directory = {"pilot-a": pilot, "robot-a": robot, "robot-b": other}
    client.node.resolve = directory.get
    route = Envelope("presentation_target", "pilot-a", "sim-a", seq=2, source_boot_id="pilot-boot",
                     payload={"robot_id": "robot-b", "robot_boot_id": "boot-b"})
    endpoint.handle_envelope(client, replace(route, source_boot_id="old-pilot"))
    assert endpoint.mirror_robot_id == "robot-a"
    endpoint.handle_envelope(client, route)
    assert endpoint.mirror_robot_id == "robot-b"
    endpoint.handle_envelope(client, replace(route, seq=1, payload={"robot_id": "robot-a", "robot_boot_id": "boot-a"}))
    endpoint.handle_envelope(client, telemetry)
    assert endpoint.mirror_robot_id == "robot-b"
    assert state.estimate_q().roll_rad != 0.2
    endpoint.handle_envelope(client, replace(telemetry, source_id="robot-b", source_boot_id="boot-b"))
    assert state.estimate_q().roll_rad == 0.2


def test_explicit_mirror_robot_pin_cannot_be_replaced_by_pilot_selection():
    endpoint, state, robot, client, telemetry = setup_mirror()
    pilot = SimpleNamespace(descriptor=EndpointDescriptor('pilot-a', 'pilot'),
                            identity=PeerIdentity('pilot-a', 'pilot-boot'))
    other = SimpleNamespace(descriptor=EndpointDescriptor('robot-b', 'robot'),
                            identity=PeerIdentity('robot-b', 'boot-b'))
    client.node.resolve = {'pilot-a': pilot, 'robot-a': robot, 'robot-b': other}.get
    route = Envelope('presentation_target', 'pilot-a', 'sim-a', seq=2, source_boot_id='pilot-boot',
        payload={'robot_id': 'robot-b', 'robot_boot_id': 'boot-b'})
    endpoint.handle_envelope(client, route)
    assert endpoint.mirror_robot_id == 'robot-a'
    endpoint.handle_envelope(client, replace(telemetry, source_id='robot-b', source_boot_id='boot-b'))
    assert state.estimate_q().roll_rad != .2
    endpoint.handle_envelope(client, telemetry)
    assert state.estimate_q().roll_rad == .2
    robot.identity = PeerIdentity('robot-a', 'boot-new')
    endpoint.handle_envelope(client, replace(route, seq=3,
        payload={'robot_id': 'robot-a', 'robot_boot_id': 'boot-new'}))
    assert endpoint._mirror_expected_boot == 'boot-new'
    endpoint.handle_envelope(client, replace(telemetry, seq=1, source_boot_id='boot-new',
        payload={**telemetry.payload, 'q': [-.1, .4, .3, -.3]}))
    assert state.estimate_q().roll_rad == .4


def test_latest_snapshot_clears_missing_go2_data_and_rejects_partial_invalid_updates():
    endpoint, state, _peer, client, message = setup_mirror()
    state.update_go2_mirror(base_pos=(1, 2, 3), leg_q=(0,) * 12)
    endpoint.handle_envelope(client, message)
    assert state.go2_base_pos() is None
    assert state.go2_leg_q() is None
    before = state.estimate_q()
    endpoint.handle_envelope(client, replace(message, seq=11, payload={
        "q_source": "measured", "q": [-0.1, 0.5, 0.3, -0.3], "go2_leg_q": [0],
    }))
    assert state.estimate_q() == before


def test_available_go2_pose_is_displayed_without_forwarding_velocity_or_torque():
    endpoint, state, _peer, client, message = setup_mirror()
    endpoint.handle_envelope(client, replace(message, payload={
        **message.payload, "torque_enabled": True,
        "go2": {"position": [1, 2, 0.3], "rpy": [0, 0, 0.4]},
        "go2_velocity": [1, 1, 1],
    }))
    assert state.go2_base_pos() == (1.0, 2.0, 0.3)
    assert state.go2_base_rpy() == (0.0, 0.0, 0.4)
    assert state.control_feedback()["torque_enabled"] is False
    assert state.go2_vel() == (0.0, 0.0, 0.0)


def request_origin(endpoint, client, seq=1, boot="boot-a", lease="session"):
    from elesim_protocol import SimulationCommandRequest

    endpoint.simulation_ui_id, endpoint.simulation_session_id = "ui-a", "session"
    replies = []
    client.send = lambda kind, **kwargs: replies.append((kind, kwargs))
    request = SimulationCommandRequest(
        request_id=f"origin-{seq}", session_id=lease, command="reset_mirror_origin",
        arguments={"robot_id": "robot-a", "robot_boot_id": boot, "ttl_s": 2.})
    endpoint.handle_envelope(client, Envelope(
        "simulation_command", "ui-a", "sim-a", seq=seq, lease_id=lease, payload=request.to_payload()))
    assert len(replies) == 1 and replies[0][0] == "simulation_result"
    return replies[0][1]["payload"]["ok"]


def test_respawn_zeroes_heading_and_rotates_future_motion_in_the_raw_frame():
    from math import pi

    endpoint, state, peer, client, message = setup_mirror()
    assert request_origin(endpoint, client)
    pose = {"position": [1., 2., .31], "rpy": [.1, -.2, pi / 2], "leg_q": [.2] * 12}
    sample = replace(message, payload={**message.payload, "go2": pose})
    endpoint.handle_envelope(client, sample)
    assert state.go2_base_pos() == (0., 0., .31)
    assert state.go2_base_rpy() == (.1, -.2, 0.)
    assert state.go2_leg_q() == (.2,) * 12 and state.estimate_q().roll_rad == .2
    assert pose["position"] == [1., 2., .31] and pose["rpy"][2] == pi / 2
    pose["position"][1] += 1.
    endpoint.handle_envelope(client, replace(sample, seq=11))
    assert state.go2_base_pos() == pytest.approx((1., 0., .31))
    assert request_origin(endpoint, client, seq=2)
    pose["rpy"][2] = pi - .02
    endpoint.handle_envelope(client, replace(sample, seq=12))
    assert state.go2_base_pos() == (0., 0., .31)
    assert state.go2_base_rpy() == (.1, -.2, 0.)
    pose["rpy"][2] = -pi + .01
    endpoint.handle_envelope(client, replace(sample, seq=13))
    assert state.go2_base_rpy() == pytest.approx((.1, -.2, .03))
    peer.identity = PeerIdentity("robot-a", "boot-b")
    endpoint.handle_envelope(client, replace(sample, seq=1, source_boot_id="boot-b"))
    assert state.go2_base_pos() == (1., 3., .31)


@pytest.mark.parametrize("case", ["expired", "revoked", "wrong_boot", "wrong_session", "valid"])
def test_only_a_fresh_valid_sample_and_session_can_establish_origin(case):
    endpoint, state, _, client, message = setup_mirror()
    state.clock = lambda: 10.
    accepted = request_origin(endpoint, client, boot="old" if case == "wrong_boot" else "boot-a",
                              lease="old" if case == "wrong_session" else "session")
    assert accepted == (case not in {"wrong_boot", "wrong_session"})
    raw = dict(message.payload, go2_base_pos=[3., 4., .3], go2_base_rpy=[0., 0., 1.])
    endpoint.handle_envelope(client, message)
    endpoint.handle_envelope(client, replace(message, seq=11, payload=dict(raw, go2_pose_source="estimated")))
    endpoint.handle_envelope(client, replace(message, seq=12, payload=dict(raw, go2_leg_q=[0.])))
    if case == "revoked":
        endpoint.revoke_simulation_session()
    state.clock = lambda: 12.01 if case == "expired" else 11.
    raw["go2_base_pos"] = [5., 6., .3]
    endpoint.handle_envelope(client, replace(message, seq=13, payload=raw))
    assert state.go2_base_pos() == ((0., 0., .3) if case == "valid" else (5., 6., .3))


def test_ambiguous_robot_cannot_set_or_update_origin():
    from elesim_protocol import PeerAmbiguityError

    endpoint, state, peer, client, message = setup_mirror()

    def ambiguous(robot_id):
        raise PeerAmbiguityError(robot_id, (peer.identity, PeerIdentity(robot_id, "boot-b")))

    client.node.resolve = ambiguous
    assert not request_origin(endpoint, client)
    endpoint.handle_envelope(client, message)
    assert not state.robot_mirror_active
