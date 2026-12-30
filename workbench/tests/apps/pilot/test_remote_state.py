from __future__ import annotations

import pytest

from elesim_pilot.remote_state import RemoteState
from elesim_protocol import SimMappingConfig


def test_mounted_leg_sample_expires_on_next_unpaired_base_pose():
    state = RemoteState(SimMappingConfig())
    state.target_changed('sim')
    body = dict(go2_base_pos=[0., 0., .3], go2_base_timestamp_s=10., q_source='simulated')
    state.accept_telemetry(dict(body, go2_leg_q=list(range(12))))
    assert state.snapshot(tx_seq=0).go2_leg_q == tuple(range(12))
    state.accept_telemetry(dict(body, go2_base_timestamp_s=11.))
    assert state.snapshot(tx_seq=0).go2_leg_q is None


@pytest.mark.parametrize('legacy', [False, True])
def test_home_physics_clock_stays_with_body_when_next_joint_arrives(legacy):
    state = RemoteState(SimMappingConfig())
    state.target_changed('sim')
    packet = dict(go2_base_pos=[0,0,.3], go2_base_timestamp_s=100., measurement_time_s=99.99,
                  sim_time_s=2., q_source='simulated')
    if not legacy:
        packet['go2_base_sim_time_s'] = 2.
    state.accept_telemetry(packet)
    assert state.snapshot(tx_seq=0).go2_base_sim_time_s == 2.
    packet.update(measurement_time_s=101., sim_time_s=2.4)
    state.accept_telemetry(packet)
    assert state.snapshot(tx_seq=0).go2_base_sim_time_s == 2.
    state.target_changed('new-sim')
    assert state.snapshot(tx_seq=0).go2_base_sim_time_s is None
    packet.pop('go2_base_sim_time_s', None)
    state.accept_telemetry(packet)
    assert state.snapshot(tx_seq=0).go2_base_sim_time_s is None


def test_go2_controller_fault_survives_operator_codec_and_explicit_reset():
    from elesim_protocol import decode_value, encode_value
    state = RemoteState(SimMappingConfig(), clock=lambda:10.)
    state.peer_connected(True)
    state.target_changed('sim-a')
    state.accept_telemetry({'go2_controller_fault':'touchdown timeout'})
    host = state.snapshot(tx_seq=0)
    assert host.go2_controller_fault == 'touchdown timeout'
    assert decode_value(encode_value(host)).go2_controller_fault == 'touchdown timeout'
    state.accept_telemetry({'sim_time_s':1.})
    assert state.snapshot(tx_seq=0).go2_controller_fault == 'touchdown timeout'
    state.accept_telemetry({'go2_controller_fault':''})
    assert state.snapshot(tx_seq=0).go2_controller_fault == ''
    state.target_changed('robot-a')
    assert state.snapshot(tx_seq=0).go2_controller_fault == ''


def test_measured_q_is_the_canonical_control_state() -> None:
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.peer_connected(True)
    state.target_changed("robot-a")
    state.accept_telemetry(
        {"q": [-0.1, 0.2, 0.3, -0.4], "q_source": "measured", "torque_enabled": True}
    )

    snapshot = state.snapshot(tx_seq=7)
    assert snapshot.connected is True
    assert snapshot.tx_seq == 7
    assert snapshot.q is not None
    assert snapshot.q.linear_m == -0.1
    assert snapshot.u is not None
    assert snapshot.torque_enabled is True


def test_nested_robot_go2_telemetry_reaches_ik_and_sim_mirror_fields():
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.peer_connected(True)
    state.target_changed("robot-go2")
    state.accept_telemetry({
        "q": [-0.1, 0.0, 0.0, 0.0],
        "go2": {
            "position": [1.0, 2.0, 0.41],
            "rpy": [0.1, -0.2, 0.3],
            "linear_velocity_body": [0.01, 0.02, 0.0],
            "angular_velocity": [0.0, 0.0, 0.04],
            "timestamp": 9.9,
            "leg_q": [float(i) / 10 for i in range(12)],
            "leg_dq": [float(i) / 20 for i in range(12)],
            "leg_torque_nm": [float(i) for i in range(12)],
        },
    })

    snapshot = state.snapshot(tx_seq=0)
    assert snapshot.go2_base_pos == (1.0, 2.0, 0.41)
    assert snapshot.go2_base_rpy == (0.1, -0.2, 0.3)
    assert snapshot.go2_base_lin_vel_body == (0.01, 0.02, 0.0)
    assert snapshot.go2_base_ang_vel == (0.0, 0.0, 0.04)
    assert snapshot.go2_base_timestamp_s == 9.9
    assert snapshot.go2_leg_q == tuple(float(i) / 10 for i in range(12))
    assert snapshot.go2_leg_dq == tuple(float(i) / 20 for i in range(12))
    assert snapshot.go2_leg_torque_nm == tuple(float(i) for i in range(12))


def test_flat_go2_telemetry_takes_precedence_over_nested_legacy_shape():
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.peer_connected(True)
    state.target_changed("robot-go2")
    state.accept_telemetry({
        "go2_base_pos": [4.0, 5.0, 0.6],
        "go2": {"position": [1.0, 2.0, 0.4], "rpy": [0.0, 0.0, 0.0]},
    })

    assert state.snapshot(tx_seq=0).go2_base_pos == (4.0, 5.0, 0.6)


def test_missing_go2_fields_in_new_robot_snapshot_do_not_reuse_old_pose():
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.peer_connected(True)
    state.target_changed("robot-go2")
    state.accept_telemetry({"device": "/dev/ttyUSB0", "go2": {
        "position": [1.0, 2.0, 0.4], "rpy": [0.0, 0.0, 0.0], "leg_q": [0.0] * 12,
    }})
    assert state.snapshot(tx_seq=0).go2_base_pos == (1.0, 2.0, 0.4)

    state.accept_telemetry({"device": "/dev/ttyUSB0", "q": [-0.1, 0.0, 0.0, 0.0]})
    snapshot = state.snapshot(tx_seq=0)
    assert snapshot.go2_base_pos is None
    assert snapshot.go2_base_rpy is None
    assert snapshot.go2_leg_q is None


def test_gripper_feedback_survives_operator_snapshot_and_target_switch():
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.peer_connected(True)
    state.target_changed("robot-a")
    state.accept_telemetry({"claw_closed": True})
    assert state.snapshot(tx_seq=0).claw_closed is True
    state.accept_telemetry({"claw_closed": False})
    assert state.snapshot(tx_seq=0).claw_closed is False
    state.target_changed("sim-a")
    assert state.snapshot(tx_seq=0).claw_closed is None


def test_estimated_gripper_load_is_separate_from_motor_current():
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.peer_connected(True)
    state.target_changed("robot-a")
    state.accept_telemetry({"claw_load_permille": 375, "motor_currents_ma": {"1": 120},
                            "motor_current_limits_ma": {"1": 4400}})

    snapshot = state.snapshot(tx_seq=0)
    assert snapshot.claw_load_permille == 375
    assert snapshot.motor_currents_ma == {"1": 120}
    assert snapshot.motor_current_limits_ma == {"1": 4400}
    state.accept_telemetry({"device": "arm", "claw_load_permille": 0})
    assert state.snapshot(tx_seq=0).claw_load_permille == 0
    assert state.snapshot(tx_seq=0).motor_currents_ma == {}
    assert state.snapshot(tx_seq=0).motor_current_limits_ma == {}
    state.accept_telemetry({"device": "arm"})
    assert state.snapshot(tx_seq=0).claw_load_permille is None


def test_target_switch_clears_previous_robot_measurements() -> None:
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)
    state.target_changed("robot-a")
    state.accept_telemetry({"q": [-0.1, 0.2, 0.3, -0.4]})
    assert state.snapshot(tx_seq=0).q is not None
    state.target_changed("robot-b")

    snapshot = state.snapshot(tx_seq=0)
    assert snapshot.q is None
    assert snapshot.connected is False


def test_stale_telemetry_is_not_reported_as_connected() -> None:
    now = [10.0]
    state = RemoteState(SimMappingConfig(), stale_after_s=1.0, clock=lambda: now[0])
    state.peer_connected(True)
    state.target_changed("robot-a")
    state.accept_telemetry({"q": [0.0, 0.0, 0.0, 0.0]})
    now[0] = 11.0
    assert state.snapshot(tx_seq=0).connected is True
    now[0] = 11.1

    assert state.snapshot(tx_seq=0).connected is False


def test_snapshot_before_first_telemetry_uses_a_finite_unknown_age() -> None:
    state = RemoteState(SimMappingConfig(), clock=lambda: 10.0)

    snapshot = state.snapshot(tx_seq=0)

    assert snapshot.connected is False
    assert snapshot.rx_age_s == -1.0
    assert snapshot.host_state_age_s == -1.0


@pytest.mark.parametrize('reason',[
    'no_active_target','no_active_lease','motion command rejected: no_active_lease',
    'motion lease renewal rejected: no_active_lease',
])
def test_new_grant_same_endpoint_clears_only_obsolete_missing_lease_error(reason):
    state = RemoteState(SimMappingConfig(), clock=lambda:10.)
    state.peer_connected(True)
    state.target_changed("robot-a")
    state.accept_telemetry({"q":[-.1,0,0,0],"q_source":"measured"})
    state.accept_error(reason)
    state.accept_telemetry({"q":[-.1,0,0,0],"q_source":"measured"})
    assert not state.snapshot(tx_seq=0).reply_ok
    state.target_changed("robot-a")  # new lease, same Robot endpoint
    assert state.snapshot(tx_seq=0).reply_ok
    assert state.snapshot(tx_seq=0).reply_reason == ""
    state.accept_error("motor overcurrent")
    state.target_changed("robot-a")
    assert not state.snapshot(tx_seq=0).reply_ok
    assert state.snapshot(tx_seq=0).reply_reason == "motor overcurrent"


def test_arm_profile_tracks_robot_telemetry():
    state = RemoteState(SimMappingConfig())
    state.target_changed("robot")
    state.accept_telemetry({"device": "test", "arm_profile": "compliant"})
    assert state.snapshot(tx_seq=0).arm_profile == "compliant"
    state.accept_telemetry({"device": "test"})
    assert not state.snapshot(tx_seq=0).arm_profile


def test_profile_is_one_standalone_command():
    from elesim_pilot.pick.client import ControlClient
    from elesim_pilot.connection import canonical_motion_payload

    client = ControlClient()
    sent = []
    client.attach_sender(lambda body, force: sent.append((canonical_motion_payload(body), force)))
    client.set_arm_profile("compliant")
    assert sent == [({"command": "set_arm_profile", "profile": "compliant"}, True)]
