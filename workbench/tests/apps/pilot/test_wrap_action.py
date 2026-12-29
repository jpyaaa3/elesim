"""Unit tests for the wrap-grasp action.

The runner is deliberately free of pilot imports -- three callables are its
whole interface to the arm -- so the loop can be exercised without a robot or a
simulator, which is the only way these get run at all.
"""

from __future__ import annotations

from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
from pathlib import Path
from typing import Sequence

import pytest

from elesim_pilot.pick.wrap import (
    WrapActions, WrapGraspConfig, WrapGraspOutcome, WrapGraspRunner, wrap_summary,
)

REPOSITORY_ROOT = next(
    path for path in Path(__file__).resolve().parents if (path / "payload").is_dir()
)
DEPLOY = REPOSITORY_ROOT / "payload/data/policies/wrap-grasp"


def _require_export():
    if find_spec("torch") is None:
        pytest.skip("exported Wrap policy requires Torch")
    assert (DEPLOY / "policy.pt").is_file(), f"missing shipped policy under {DEPLOY}"


def _cfg(**kw) -> WrapGraspConfig:
    _require_export()
    return WrapGraspConfig(
        policy_path=str(DEPLOY / "policy.pt"),
        manifest_path=str(DEPLOY / "interface.json"),
        **kw,
    )


def test_missing_files_say_where_they_were_looked_for(tmp_path, monkeypatch):
    """`torch.jit.load` on a missing path raises without naming the search, and
    the pilot's working directory is not obvious from inside a container.
    """

    monkeypatch.chdir(tmp_path)
    cfg = WrapGraspConfig(
        policy_path="nope/policy.pt", manifest_path="nope/interface.json",
        search_roots=(str(tmp_path),),
    )
    with pytest.raises(FileNotFoundError, match="Searched:") as error:
        WrapGraspRunner(cfg, read_joints=lambda: (0, 0, 0, 0),
                        command_waypoint=lambda w, t: True)
    assert str(tmp_path / cfg.policy_path) in str(error.value)


def test_bare_filenames_under_a_search_root_are_found(tmp_path, monkeypatch):
    """An explicit legacy policy path remains supported."""
    import shutil
    monkeypatch.chdir(tmp_path.parent)
    _require_export()

    for name in ("policy.pt", "interface.json"):
        shutil.copy2(DEPLOY / name, tmp_path / name)
    cfg = WrapGraspConfig(
        policy_path="config/policy/policy.pt",
        manifest_path="config/policy/interface.json",
        search_roots=(str(tmp_path),),
    )
    runner = WrapGraspRunner(cfg, read_joints=lambda: (0, 0, 0, 0),
                            command_waypoint=lambda w, t: True)
    # The restored oct27 export expects all four load channels, 16 in total.
    assert runner.policy.iface.obs_dim == 16
    assert runner.policy.iface.expects_load


def _force_lift(runner):
    """Make the policy ask to lift on every step, and return the runner.

    The gate tests below used to rely on the shipped checkpoint asking by
    itself -- the stage-2 policy asked on 67.7% of steps, so it always did
    within the budget.  That made them tests of the checkpoint rather than of
    the gate: the stage-3 policy asks on different steps, reached the step
    limit without asking, and the gate under test never ran.  Forcing the
    request leaves the gate, the roll-back and the summary real.
    """
    inner = runner.policy.act

    def act(**kw):
        waypoint, _ = inner(**kw)
        return waypoint, True

    runner.policy.act = act
    return runner


class _Arm:
    """An arm that reaches whatever it is told, and remembers the order."""

    def __init__(self, *, reach=True):
        self.q = [-0.1656, 0.0, -0.5934, 0.5934]
        self.commanded: list[tuple] = []
        self.rolls: list[float] = []
        self.reach = reach

    def read(self) -> Sequence[float]:
        return tuple(self.q)

    def command(self, waypoint, timeout_s) -> bool:
        self.commanded.append(tuple(waypoint))
        if self.reach:
            self.q = list(waypoint)
        return self.reach

    def command_roll(self, roll: float) -> None:
        self.rolls.append(float(roll))
        self.q[1] = float(roll)


def test_it_steps_the_policy_and_commands_every_waypoint():
    arm = _Arm()
    out = WrapGraspRunner(
        _cfg(max_steps=5), read_joints=arm.read, command_waypoint=arm.command,
        command_roll=arm.command_roll, sleep=lambda _s: None,
    ).run()
    assert out.steps == len(arm.commanded) > 0
    assert all(len(w) == 4 for w in arm.commanded)


def test_a_waypoint_the_arm_cannot_reach_stops_the_attempt():
    arm = _Arm(reach=False)
    out = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
    ).run()
    assert out.steps == 1 and "waypoint was not reached" in out.reason


def test_cancelling_stops_before_the_next_command():
    arm = _Arm()
    flag = {"stop": False}

    def cancelled() -> bool:
        was = flag["stop"]
        flag["stop"] = True         # cancel after the first check
        return was

    out = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
        cancelled=cancelled,
    ).run()
    assert out.reason == "cancelled"
    assert len(arm.commanded) <= 1


def test_the_lift_ramps_the_roll_and_leaves_the_rest_alone():
    arm = _Arm()
    runner = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
        command_roll=arm.command_roll, sleep=lambda _s: None,
    )
    arm.q[1] = -1.5673                     # wrapped at roll -90
    assert runner._run_lift((0.0, -1.5673, 0.0, 0.0), WrapGraspOutcome())
    assert arm.rolls[0] < arm.rolls[len(arm.rolls) // 2] <= 0.0
    assert arm.rolls[-1] == pytest.approx(0.0, abs=1e-9)


def test_a_lift_request_without_a_roll_path_is_reported_not_crashed():
    arm = _Arm()
    runner = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
    )
    assert runner._run_lift((0.0, -1.5673, 0.0, 0.0), WrapGraspOutcome()) is False


def test_no_load_proxy_is_sent_to_a_policy_that_has_no_load_channels():
    """The manifest decides, not the config flag.

    `zero_load_proxy` chose *what* to send when the channels existed.  The
    stage-3 observation has none, so the question is no longer what to send but
    whether to send anything -- and a reader wired up is not a reason to.
    """
    arm = _Arm()
    runner = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
        read_load=lambda: (999.0, 999.0, 999.0, 999.0),
    )
    from dataclasses import replace
    runner.policy.iface = replace(runner.policy.iface, channel_names=tuple(
        name for name in runner.policy.iface.channel_names if not name.startswith("load/")
    ), obs_dim=12)
    assert not runner.policy.iface.expects_load
    assert runner._load_proxy() is None


def test_the_shipped_policy_steps_with_zeroed_unreconciled_load_channels():
    """Keep the oct27 16-channel export's load slots without inventing forces."""
    arm = _Arm()
    runner = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
    )
    waypoint, lift = runner.policy.act(
        joint_estimate=arm.read(),
        object_geometry=_cfg().object_geometry,
        load_proxy=runner._load_proxy(),
    )
    assert len(waypoint) == 4
    assert runner._load_proxy() == (0.0,) * 4
    assert isinstance(lift, bool)


def test_currents_map_onto_the_four_channels():
    """The sim reports one bend load into two channels, so the segments average."""
    got = WrapGraspRunner.load_proxy_from_currents(
        {"linear": 100, "roll": 200, "seg1": 300, "seg2": 500}
    )
    assert got == (100.0, 200.0, 400.0, 400.0)
    # Names are matched loosely, the way the UI panel does it.
    assert WrapGraspRunner.load_proxy_from_currents({"S1": 10, "s2": 30})[2] == 20.0
    # ...and a missing joint reads zero rather than raising.
    assert WrapGraspRunner.load_proxy_from_currents({})[0] == 0.0


def test_a_bad_joint_reading_is_refused():
    arm = _Arm()
    arm.q = [0.0, 0.0, 0.0]                # three, not four
    out = WrapGraspRunner(
        _cfg(), read_joints=arm.read, command_waypoint=arm.command,
    ).run()
    assert "expected 4 joint estimates" in out.reason


def test_the_mixin_defaults_to_the_nominal_condition():
    cfg = WrapActions().wrap_grasp_config()
    assert len(cfg.object_geometry) == 7
    assert cfg.zero_load_proxy is True


def test_operator_stop_event_cancels_wrap_and_a_new_attempt_resets_it():
    import threading
    started, release = threading.Event(), threading.Event()
    class Service(WrapActions):
        _pick_stop_event = threading.Event()
        def _wrap_grasp_attempt(self):
            started.set()
            release.wait(2.)
            return WrapGraspOutcome(steps=0,reason='cancelled' if self._wrap_cancelled() else 'done')
    service = Service()
    service._pick_stop_event.set()
    assert service.start_wrap_grasp()
    assert started.wait(1.)
    assert not service._pick_stop_event.is_set()
    service._pick_stop_event.set()  # Existing stop_object_pick / stop_pick_e2e path.
    release.set()
    service._wrap_worker.join(2.)
    assert not service.wrap_grasp_running()
    assert 'cancelled' in service.wrap_grasp_result()


def test_operator_stop_during_ramp_prevents_remaining_targets_and_roll(monkeypatch):
    import threading
    from types import SimpleNamespace as NS
    from elesim_pilot.pick import wrap
    stop, sent = threading.Event(), []
    class Service(WrapActions):
        _pick_stop_event = stop
        state = NS(set_q=lambda *q:sent.append(q))
        def wrap_grasp_config(self):
            return WrapGraspConfig(approach_substeps=5)
        def current_host_state(self):
            return NS(q=NS(linear_m=0.,roll_rad=0.,theta1_rad=0.,theta2_rad=0.))
        def _clamp_q(self,q):
            return q
        def send_current_target(self,**_):
            pass
        def _wait_until_q_settled(self,*a,**k):
            pytest.fail('cancelled ramp must not issue a final target or wait for it')
    class Probe:
        def __init__(self,cfg,**callbacks):
            self.callbacks = callbacks
        def run(self):
            assert not self.callbacks['command_waypoint']((.1,.1,.1,.1),1.)
            assert len(sent) == 1
            assert self.callbacks['cancelled']()
            self.callbacks['command_roll'](.2)
            assert len(sent) == 1
            return WrapGraspOutcome(steps=0,reason='cancelled')
    monkeypatch.setattr(wrap,'WrapGraspRunner',Probe)
    monkeypatch.setattr(wrap.time,'sleep',lambda _:stop.set())
    assert Service()._wrap_grasp_attempt().reason == 'cancelled'


@pytest.mark.parametrize('reached',[True,False])
def test_cancel_during_waypoint_is_reported_as_cancelled_not_settle_or_lift(reached):
    import threading
    from types import SimpleNamespace as NS
    stop = threading.Event()
    runner = WrapGraspRunner.__new__(WrapGraspRunner)
    runner.cfg = WrapGraspConfig(max_steps=1)
    runner.policy = NS(reset=lambda:None,iface=NS(expects_load=False,max_steps=1),
        act=lambda **_:((0.,0.,-.2,.2),True))
    runner._cancelled = stop.is_set
    runner._read_joints = lambda:(0.,0.,0.,0.)
    runner._overloaded = runner._currents = lambda:{}
    runner._loaded = lambda:False
    runner._command_waypoint = lambda *_:stop.set() or reached
    runner._command_roll = lambda *_:pytest.fail('cancelled attempt must not lift')
    assert runner.run().reason == 'cancelled'


def test_an_attempt_runs_off_the_request_thread_and_reports_through_the_snapshot():
    """The intent handler must come back before the attempt does.

    One attempt is 28 macro steps plus the lift -- over ten seconds.  The
    operator dispatcher answers one request at a time, so running it inline
    stalls every other request for that whole span and the caller's reply has
    long since timed out.  Starting it returns immediately; how it went shows
    up in the values the view snapshot carries.
    """

    import threading

    release = threading.Event()

    class _Service(WrapActions):
        def _wrap_grasp_attempt(self):
            release.wait(5.0)
            return WrapGraspOutcome(steps=7, reason="lift",
                                    lift_requested=True, lift_completed=True)

    service = _Service()
    assert service.wrap_grasp_running() is False

    assert service.start_wrap_grasp() is True
    assert service.wrap_grasp_running() is True
    # A second press while one is in flight must not start a rival attempt.
    assert service.start_wrap_grasp() is False

    release.set()
    service._wrap_worker.join(5.0)
    assert service.wrap_grasp_running() is False
    assert service.wrap_grasp_result() == "Lift executed · 7 steps · roll 0° (retention unverified)"


def test_a_failed_attempt_surfaces_as_a_result_rather_than_killing_the_worker():

    class _Service(WrapActions):
        def _wrap_grasp_attempt(self):
            raise RuntimeError("policy file missing")

    service = _Service()
    assert service.start_wrap_grasp() is True
    service._wrap_worker.join(5.0)
    assert service.wrap_grasp_running() is False
    assert "policy file missing" in service.wrap_grasp_result()


def test_a_step_that_never_settles_stops_the_attempt():
    """A timed-out step is not a reached waypoint.

    The pilot's send helper returns the host state and drops the settle flag,
    so treating a non-None reply as arrival let the policy plan its next step
    from a pose the arm was still travelling toward.
    """

    calls: list[tuple[float, ...]] = []

    def command(waypoint, timeout_s):
        calls.append(tuple(waypoint))
        return False                      # never settles

    runner = WrapGraspRunner(
        _cfg(),
        read_joints=lambda: (-0.166, 0.0, 0.0, 0.0),
        command_waypoint=command,
        command_roll=lambda roll: None,
    )
    outcome = runner.run()

    assert outcome.reason == "waypoint was not reached"
    assert outcome.steps == 1              # it stops instead of walking on
    assert len(calls) == 1
    assert outcome.lift_requested is False


def test_a_lift_asked_for_before_the_arm_is_curled_is_held_back():
    """Training gated the lift on a wrap angle the robot cannot measure.

    Honouring a bare request unwinds a roll that never wrapped and ends the
    attempt after two steps, so the request has to be held until the arm is
    actually curled.  The request is forced here rather than waited for: which
    steps a given checkpoint asks on is not what this test is about.
    """

    lifted: list[float] = []
    q = [-0.166, 0.0, 0.0, 0.0]            # straight, nowhere near a wrap

    runner = WrapGraspRunner(
        _cfg(max_steps=3),
        read_joints=lambda: tuple(q),
        command_waypoint=lambda waypoint, timeout_s: True,
        command_roll=lambda roll: lifted.append(roll),
    )
    outcome = _force_lift(runner).run()

    assert lifted == []                     # the roll-back never ran
    assert outcome.lift_requested is False
    assert outcome.lift_requests_held > 0
    assert "lift requests held" in wrap_summary(outcome)


def test_the_gate_admits_the_curl_a_wrap_actually_reaches():

    runner = WrapGraspRunner(
        _cfg(),
        read_joints=lambda: (-0.09, -1.57, -0.24, -0.25),
        command_waypoint=lambda waypoint, timeout_s: True,
        command_roll=lambda roll: None,
    )
    # sim reaches its wrap around theta1/theta2 = -0.24/-0.25 ...
    assert runner._wrap_gate((-0.09, -1.57, -0.24, -0.25)) is True
    # ... and the robot with theta2 pinned at the -0.628 joint limit.  A band
    # with a lower edge admitted the first and refused the second, which is why
    # a hardware attempt wrapped by step 11 held 23 requests.
    assert runner._wrap_gate((-0.14, -1.36, -0.22, -0.628)) is True
    assert runner._wrap_gate((-0.17, 0.0, 0.0, 0.0)) is False
    assert runner._wrap_gate((-0.17, 0.0, -0.59, 0.59)) is False


def _adapter(monkeypatch, cfg, *, settled=True):
    """Capture the real operator callbacks at the policy boundary."""
    from elesim_pilot.pick import wrap

    host = SimpleNamespace(
        q=SimpleNamespace(linear_m=-.1, roll_rad=.6, theta1_rad=-.2, theta2_rad=.2),
        motor_currents_ma={},
    )
    sent, waits, callbacks = [], [], {}
    state = SimpleNamespace(linear=0., roll=0., theta1=0., theta2=0.)
    state.set_q = lambda *q: setattr(state, "target", q)

    def send(*, source):
        assert source == "wrap_policy"
        sent.append(state.target)

    def settle(q, **options):
        waits.append((len(sent), tuple(q), options))
        return host, settled

    def capture(config, **actions):
        assert config is cfg
        callbacks.update(actions)
        return SimpleNamespace(run=WrapGraspOutcome)

    monkeypatch.setattr(wrap, "WrapGraspRunner", capture)
    monkeypatch.setattr(wrap, "time", SimpleNamespace(sleep=lambda _: None))
    service = SimpleNamespace(
        state=state, wrap_grasp_config=lambda: cfg, current_host_state=lambda: host,
        _clamp_q=lambda q: q, send_current_target=send, _wait_until_q_settled=settle,
        _wrap_cancelled=lambda: False,
    )
    WrapActions._wrap_grasp_attempt(service)
    return SimpleNamespace(**callbacks, sent=sent, waits=waits, host=host)


@pytest.mark.parametrize("sign", [1., -1.])
@pytest.mark.parametrize("roll", [-.6, .6])
def test_roll_convention_covers_measured_pose_waypoint_and_lift(monkeypatch, sign, roll):
    assert WrapGraspConfig().roll_sign == 1.
    arm = _adapter(monkeypatch, WrapGraspConfig(roll_sign=sign, approach_substeps=1))
    arm.host.q.roll_rad = roll
    assert arm.read_joints() == (-.1, sign * roll, -.2, .2)
    assert arm.command_waypoint((-.08, roll / 2, -.3, .1), 1.)
    arm.host.q.linear_m = -.09
    assert arm.read_joints() == (-.09, sign * roll, -.2, .2)
    arm.command_roll(roll / 4)
    assert arm.sent == [(-.08, sign * roll / 2, -.3, .1), (-.08, sign * roll / 4, -.3, .1)]
    assert len(arm.waits) == 1


@pytest.mark.parametrize("settled", [True, False])
def test_each_ramp_continues_from_last_target_and_settles_only_at_end(monkeypatch, settled):
    cfg = WrapGraspConfig(roll_sign=-1.)
    assert cfg.approach_substeps == 12 and cfg.approach_substep_s > 0.
    assert cfg.settle_consecutive == 1
    assert cfg.settle_linear_tol_m > .002 and cfg.settle_angle_tol_rad > .0349
    arm = _adapter(monkeypatch, cfg, settled=settled)
    start = (-.1, .6, -.2, .2)
    first = (-.08, .3, -.3, .1)
    second = (-.06, .1, -.4, -.1)
    assert arm.command_waypoint(first, 1.) is settled
    target = (-.08, -.3, -.3, .1)
    np.testing.assert_allclose(arm.sent, np.linspace(start, target, 13)[1:], atol=1e-12)
    options = dict(timeout_s=1., linear_tol_m=cfg.settle_linear_tol_m,
                   angle_tol_rad=cfg.settle_angle_tol_rad, consecutive=1)
    assert arm.waits == [(12, target, options)]
    if settled:
        assert arm.command_waypoint(second, 1.)
        final = (-.06, -.1, -.4, -.1)
        np.testing.assert_allclose(arm.sent[12:], np.linspace(target, final, 13)[1:], atol=1e-12)
        assert arm.waits == [(12, target, options), (24, final, options)]


def test_a_motor_over_the_load_limit_stops_the_attempt():
    """Report the overloaded motor without issuing another command."""

    runner = WrapGraspRunner(
        _cfg(),
        read_joints=lambda: (-0.166, 0.0, 0.0, 0.0),
        command_waypoint=lambda waypoint, timeout_s: True,
        command_roll=lambda roll: None,
        overloaded=lambda: {"1": -4401},
    )
    outcome = runner.run()

    assert outcome.reason == "load limit"
    assert outcome.steps == 0                 # refused before commanding a move
    assert outcome.overload_ma == {"1": -4401}
    assert "4401" in wrap_summary(outcome)


def test_default_load_limit_applies_to_all_four_axes(monkeypatch):
    arm = _adapter(monkeypatch, WrapGraspConfig())
    arm.host.motor_currents_ma = {1: 4400, 2: -4400, 3: -4400, 4: 4400}
    assert arm.overloaded() == {}
    arm.host.motor_currents_ma = {1: 4401, 2: -4401, 3: -4401, 4: 4401}
    assert arm.overloaded() == {"1": 4401, "2": -4401, "3": -4401, "4": 4401}


def test_reported_robot_limits_can_only_lower_pilot_thresholds(monkeypatch):
    arm = _adapter(monkeypatch, WrapGraspConfig())
    arm.host.motor_currents_ma = {1: 2501, 2: -2501, 3: 4401, 4: -2500}
    arm.host.motor_current_limits_ma = {"1": 2500, "2": 4400, "3": 4600, "4": 2500}
    assert arm.overloaded() == {"1": 2501, "3": 4401}


def test_the_load_limit_can_be_disabled(monkeypatch):
    arm = _adapter(monkeypatch, WrapGraspConfig(abort_current_ma=0.))
    arm.host.motor_currents_ma = {1: -4401}
    assert arm.overloaded() == {}
    assert arm.command_waypoint((-.08, .3, -.3, .1), 1.)
    assert len(arm.waits) == 1
    arm.host.motor_current_limits_ma = {"1": 4400}
    assert arm.overloaded() == {"1": -4401}


def test_roll_abort_override_does_not_change_other_thresholds(monkeypatch):
    from elesim_pilot.pick.wrap import wrap_grasp_config_from_mapping

    cfg = wrap_grasp_config_from_mapping({"abort_current_ma": 2400, "abort_roll_current_ma": 4400})
    arm = _adapter(monkeypatch, cfg)
    arm.host.motor_currents_ma = {1: 2401, 2: -4035, 3: -2401, 4: 2401}
    assert arm.overloaded() == {"1": 2401, "3": -2401, "4": 2401}
    arm.host.motor_currents_ma = {2: -4401}
    assert arm.overloaded() == {"2": -4401}


def test_runner_advances_one_step_with_load_limit_disabled():
    arm = _Arm()
    outcome = WrapGraspRunner(
        _cfg(abort_current_ma=0., max_steps=1), read_joints=arm.read,
        command_waypoint=arm.command, overloaded=lambda: {},
    ).run()
    assert outcome.steps == len(arm.commanded) == 1


def test_the_lift_holds_the_grasp_and_only_unwinds_roll():
    """The lift must keep the pose it wrapped with.

    It used to base each roll command on `policy_waypoint`, which is set once
    before the attempt from the mapper's reset value -- Home.  Every lift drove
    the arm back to Home while ramping roll, dropping what it had wrapped.
    """

    WRAPPED = (-0.140, -1.360, -0.230, -0.628)
    sent: list[tuple[float, ...]] = []

    runner = WrapGraspRunner(
        _cfg(),
        read_joints=lambda: WRAPPED,
        command_waypoint=lambda waypoint, timeout_s: True,
        command_roll=lambda roll: sent.append((roll,)),
        sleep=lambda seconds: None,
    )
    assert runner._run_lift(WRAPPED, WrapGraspOutcome()) is True

    assert sent, "roll ramp did not run"
    assert sent[-1][0] == pytest.approx(0.0, abs=1e-6)         # roll came home


def test_motor_load_opens_the_lift_gate_on_its_own():
    """Load is the closest thing this arm has to the contact sensing training used."""

    lifted: list[float] = []
    runner = WrapGraspRunner(
        _cfg(),
        read_joints=lambda: (-0.166, 0.0, 0.0, 0.0),   # nowhere near curled
        command_waypoint=lambda waypoint, timeout_s: True,
        command_roll=lambda roll: lifted.append(roll),
        sleep=lambda seconds: None,
        loaded=lambda: True,
    )
    outcome = _force_lift(runner).run()

    assert outcome.lift_requested is True
    assert outcome.lift_requests_held == 0
    assert lifted, "lift did not run"


def test_the_two_current_thresholds_do_not_collide():
    """Opening the gate must sit below aborting, or a grasp aborts itself."""

    cfg = WrapGraspConfig()
    assert cfg.grasp_current_ma < cfg.abort_current_ma
    assert cfg.abort_current_ma == 4400.0


def test_only_the_bend_motors_count_as_a_grasp():
    """Linear and roll carry load for reasons that are not a grasp."""

    cfg = WrapGraspConfig()
    assert cfg.grasp_current_motor_ids == ("3", "4")
    assert "1" not in cfg.grasp_current_motor_ids   # linear
    assert "2" not in cfg.grasp_current_motor_ids   # roll


@pytest.mark.parametrize("motor,ma,grasp,overload", [
    (4, -1500, True, {}), (3, 4400, True, {}), (4, 4401, True, {"4": 4401}),
    (1, -4401, False, {"1": -4401}), (2, 1500, False, {}), (3, 1499, False, {}),
], ids=["bend-contact", "abort-boundary", "bend-overload", "linear-overload",
        "roll-only", "below-contact"])
def test_contact_inside_the_ramp_ends_the_step_where_it_happened(monkeypatch, motor, ma, grasp, overload):
    arm = _adapter(monkeypatch, WrapGraspConfig(approach_substeps=4))
    from elesim_pilot.pick import wrap
    assert arm.currents() == {}
    def contact(_):
        arm.host.motor_currents_ma = {motor: ma}
    monkeypatch.setattr(wrap.time, "sleep", contact)
    assert arm.command_waypoint((-.06, .2, -.4, -.2), 1.)
    assert arm.currents() == {str(motor): ma}
    assert arm.loaded() is grasp
    assert arm.overloaded() == overload
    if grasp or overload:
        assert not arm.waits, f"motor {motor} at {ma} mA must stop after first target, sent={arm.sent}"
        np.testing.assert_allclose(arm.sent, [[-.09, .5, -.25, .1]])
        if not overload:
            arm.command_roll(.25)
            np.testing.assert_allclose(arm.sent[-1], [-.09, .25, -.25, .1])
    else:
        assert len(arm.sent) == 4 and len(arm.waits) == 1


def test_an_overload_is_not_turned_into_a_lift():
    """Past the abort threshold the attempt stops, even though 1500 also passed."""

    readings = iter([{}, {"4": 4401}])
    lifted: list[float] = []
    runner = WrapGraspRunner(
        _cfg(),
        read_joints=lambda: (-0.146, -1.43, -0.21, -0.50),
        command_waypoint=lambda waypoint, timeout_s: True,
        command_roll=lambda roll: lifted.append(roll),
        sleep=lambda seconds: None,
        loaded=lambda: True,                 # would open the gate on its own
        overloaded=lambda: next(readings),      # but this outranks it
    )
    outcome = _force_lift(runner).run()

    assert outcome.steps == 1 and outcome.reason == "load limit"
    assert not outcome.lift_requested and lifted == []


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("direction", [1., -1.])
def test_curl_cap_applies_only_to_bend_joints(monkeypatch, enabled, direction):
    cfg = WrapGraspConfig() if enabled else WrapGraspConfig(theta_command_max_rad=None)
    if enabled:
        assert 0. < cfg.theta_command_max_rad < .6283
    else:
        assert cfg.theta_command_max_rad is None
    arm = _adapter(monkeypatch, cfg)
    assert arm.command_waypoint((-.11, -.95, direction*.6283, -direction*.6283), 1.)
    bound = cfg.theta_command_max_rad if enabled else .6283
    assert arm.sent[-1] == (-.11, -.95, direction*bound, -direction*bound)


def test_the_config_block_can_move_the_object():
    """Changing an object radius must not mean editing source."""

    from elesim_pilot.pick.wrap import wrap_grasp_config_from_mapping

    cfg = wrap_grasp_config_from_mapping({
        "object": {"radius_m": 0.045, "xyz_m": [0.40, 0.10, 0.55]},
    })
    assert cfg.object_geometry == (0.045, 1.1, 0.40, 0.10, 0.55, 0.0, 0.0)
    # anything not named keeps the default
    assert cfg.grasp_current_ma == WrapGraspConfig().grasp_current_ma


def test_an_empty_or_missing_block_is_the_defaults():
    from elesim_pilot.pick.wrap import wrap_grasp_config_from_mapping

    assert wrap_grasp_config_from_mapping(None) == WrapGraspConfig()
    assert wrap_grasp_config_from_mapping({}) == WrapGraspConfig()


def test_a_typo_in_the_block_is_refused_rather_than_ignored():
    """A silently dropped key looks exactly like a value that had no effect."""

    from elesim_pilot.pick.wrap import wrap_grasp_config_from_mapping

    with pytest.raises(ValueError, match="unknown key"):
        wrap_grasp_config_from_mapping({"grasp_current_mA": 1200})
    with pytest.raises(ValueError, match="unknown keys"):
        wrap_grasp_config_from_mapping({"object": {"radius": 0.05}})
    with pytest.raises(ValueError, match="three numbers"):
        wrap_grasp_config_from_mapping({"object": {"xyz_m": [0.1, 0.2]}})
