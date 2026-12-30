import pytest

from elesim_protocol.exhibition import DemoCommand
from elesim_protocol.messages import ProtocolError
from elesim_protocol.payloads import OperatorIntentRequest, OperatorViewSnapshot, SimulationStatusPayload


def test_d100_is_exact_and_distinct_from_generic_timed_arm():
    from elesim_protocol.exhibition import D100_FORWARD
    from elesim_protocol.timed_arm import validate
    start = dict(id="123", operation="start_d100", sample_s=1., path_sha256=D100_FORWARD)
    assert validate(start) == start
    for edit in (dict(q=[]), dict(sample_s=True), dict(sample_s=-1), dict(sample_s=float("nan")),
                 dict(path_sha256="0"*64), dict(operation="start"), dict(dt_s=.01)):
        with pytest.raises(ValueError):
            validate(dict(start, **edit))
    fields = dict(id="123", operation="start_d100", dt_s=.01, sample_s=1.,
                  q=[[0., 0., 0., 0.]]*2001)
    for edit in ({}, {"sample_s":-1.}, {"sample_s":True}, {"dt_s":.005},
                 {"operation":"start"}, {"q":fields["q"][:-1]}, {"operation":"start_hug"}):
        with pytest.raises(ValueError):
            validate(dict(fields, **edit))
    assert DemoCommand.from_kwargs(dict(action="reset_sim", ticket="a"*32)).action == "reset_sim"
    with pytest.raises(ProtocolError):
        DemoCommand.from_kwargs(dict(action="reset_sim"))


def test_display_confirmation_is_a_single_optional_read_argument():
    payload = dict(operation="view_snapshot", request_id="read", kwargs={"displayed_ticket": "b"*32})
    assert OperatorIntentRequest.from_payload(payload).kwargs == payload["kwargs"]
    for change in (dict(kwargs={"displayed_ticket":""}), dict(name="bad"), dict(args=[1]),
                   dict(kwargs={"displayed_ticket":"b"*32,"unknown":0})):
        with pytest.raises(ProtocolError):
            OperatorIntentRequest.from_payload(dict(payload, **change))


def test_demo_mirror_is_optional_and_bounded():
    plain = SimulationStatusPayload(1, False, 1., False, 2.).to_payload()
    assert "demo_mirror" not in plain
    for mode in ("independent", "measured", "held"):
        data = dict(plain, demo_mirror=mode)
        assert SimulationStatusPayload.from_payload(data).to_payload() == data
    with pytest.raises(ProtocolError):
        SimulationStatusPayload.from_payload(dict(plain, demo_mirror="live"))


def intent(**fields):
    return OperatorIntentRequest.from_payload(dict(
        operation="service_call", name="demo_control", request_id="id", kwargs=fields))


def test_sport_targets_are_exclusive_measured_and_bounded():
    from elesim_protocol.dds_transport import _manual_arm_request
    from elesim_protocol.payloads import MotionCommandRequest
    ticket = "b"*32
    assert intent(action="sport_stop")
    assert intent(action="sport_move", ticket=ticket, velocity=[.8, -.35, .8])
    cmd = dict(command="target", source="demo_sport", demo_sample_s=1.)
    for pose in ("stand_up", "stand_down", "sit_down"):
        assert intent(action="sport_pose", ticket=ticket, pose=pose)
        target = dict(cmd, go2_sport_pose=pose)
        assert MotionCommandRequest.from_payload(target).raw == target and _manual_arm_request(target)
    assert _manual_arm_request(dict(cmd, go2_vel=[0., 0., 0.]))
    assert not _manual_arm_request(dict(cmd, go2_vel=[.8, 0., 0.]))
    for velocity in ([True, 0, 0], [0., float("nan"), 0.], [.81, 0., 0.], [.1], [0., .36, .4]):
        with pytest.raises(ProtocolError):
            intent(action="sport_move", ticket=ticket, velocity=velocity)
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload(dict(cmd, go2_vel=velocity))
    for edit in (dict(q=[0.]*4), dict(shift="forward"), dict(go2_sport_pose="damp"),
                 dict(go2_sport_pose="stand_down"), dict(demo_sample_s=None)):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload(dict(cmd, go2_vel=[.1,0.,0.], **edit))
    with pytest.raises(ProtocolError):
        intent(action="sport_pose", ticket=ticket, pose="sit")
    with pytest.raises(ProtocolError):
        intent(action="sport_move", ticket=ticket, velocity=[0.]*3)


def test_demo_single_axis_and_stops():
    fields = dict(action="slider", axis="roll", value=100., ticket="1"*32)
    assert DemoCommand.from_kwargs(intent(**fields).kwargs).axis == "roll"
    for action in ("stop", "estop", "torque_off"):
        assert intent(action=action).kwargs == {"action": action}
    assert intent(action="execute", ticket="0"*32, plan_id="2"*32)


@pytest.mark.parametrize("invalid", [
    dict(action="execute"), dict(action="execute", plan_id="x", ticket="0"*32),
    dict(action="home", ticket="A"*32), dict(action="go2"),
    dict(action="open", ticket="0"*32, extra="unexpected"),
    dict(action="slider", ticket="1"*32, axis="roll", value=True),
    dict(action="slider", ticket="1"*32, axis="roll", value=float("nan")),
    dict(action="slider", ticket="1"*32, axis="leg", value=0),
    dict(action="slider", ticket="1"*32, axis="s1", value=361),
    dict(action="estop", ticket="0"*32),
])
def test_reject_malformed_demo_command(invalid):
    with pytest.raises(ProtocolError):
        intent(**invalid)


def test_demo_view_ticket():
    for ticket in ("", "3"*32):
        view = OperatorViewSnapshot({}, {"demo_ticket": ticket})
        assert OperatorViewSnapshot.from_payload(view.to_payload()) == view
    with pytest.raises(ProtocolError):
        OperatorViewSnapshot.from_payload(OperatorViewSnapshot({}, {"demo_ticket": []}).to_payload())


def test_measured_motion_uses_existing_manual_and_stream_qos():
    from elesim_protocol.dds_transport import _manual_arm_request
    from elesim_protocol.payloads import MotionCommandRequest

    manual = {"command": "target", "source": "manual_arm", "q": [0.]*4, "demo_sample_s": 1.}
    streamed = dict(manual, source="curobo")
    claw = {"command": "target", "source": "target", "claw_closed": False, "demo_sample_s": 1.}
    for payload in (manual, streamed, claw):
        assert MotionCommandRequest.from_payload(payload).raw == payload
    assert _manual_arm_request(manual) and _manual_arm_request(claw)
    assert not _manual_arm_request(streamed)
    for patch in (dict(demo_sample_s=True), dict(demo_sample_s=-1), dict(demo_sample_s=float("inf")),
                  dict(source="slider"), dict(claw_closed=True), dict(command="torque_off"),
                  dict(go2_vel=[0., 0., 0.])):
        with pytest.raises(ProtocolError):
            MotionCommandRequest.from_payload(dict(manual, **patch))


@pytest.mark.parametrize("system", ["demo", "demo_sim", "custom", "DEMO_ROBOT", "demo_robot_2", "elesim_demo_trial"])
def test_ordinary_systems_default_to_simulation(system):
    from elesim_protocol.exhibition import motion_target
    assert motion_target(system) == "sim-default"


@pytest.mark.parametrize("system", ["demo_robot", "elesim_demo"])
def test_explicit_hardware_systems(system):
    from elesim_protocol.exhibition import motion_target
    assert motion_target(system) == "robot-go2"
