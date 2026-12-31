import numpy as np
import pytest

from elesim_sim.robot.go2.pympc_controller import ContactGatedGait, TouchdownTimeout, swing_foot_reference


def tick(gate, force=(50., 50., 50., 50.), heights=(.02, .02, .02, .02)):
    return gate.update(force, dt=.02, gait_hz=2.5, duty=.6,
                       horizon_dt=.02, horizon=12, settling=False, foot_heights=heights)


def ready():
    gate = ContactGatedGait()
    for _ in range(2):
        gate.prime([50.] * 4, dt=.02)
    return gate


def test_existing_support_is_not_unloaded_at_start():
    gate = ready()
    np.testing.assert_array_equal(tick(gate)[:, 0], np.ones(4))
    np.testing.assert_array_equal(gate.load, np.ones(4))
    assert not gate.search.any()


def test_brief_unloading_preserves_support_and_load():
    gate = ready()
    tick(gate, [0., 50., 50., 50.])
    assert gate.confirmed[0] and gate.load[0] == 1.
    tick(gate)
    assert gate.load[0] == 1.


@pytest.mark.parametrize('clearance_height', [.032, .04, .08])
@pytest.mark.parametrize('normal', [0., 50.])
def test_airborne_support_loss_prevents_next_pair_liftoff_in_same_tick(clearance_height, normal):
    gate = ready()
    gate.time = .02  # FR/RL liftoff is reached on the next tick.
    schedule = tick(gate, [normal, 50., 50., 50.], [clearance_height, .02, .02, .02])
    assert gate.time == pytest.approx(.02)
    np.testing.assert_array_equal(schedule[:, 0], [0., 1., 1., 1.])
    assert gate.search[0]


def test_airborne_impulses_do_not_confirm_ground_landing():
    gate = ContactGatedGait()
    # The authored foot sphere is 22 mm radius; even allowing its 2 mm
    # origin offset, a 34 mm foot center is clear of the flat ground.
    # Cached/impulsive force alone must not override that geometry.
    tick(gate, heights=[.034]*4)
    tick(gate, heights=[.034]*4)
    assert not gate.confirmed.any()
    assert not gate.load.any()
    tick(gate)  # Airborne impulses must not count toward ground evidence.
    assert not gate.confirmed.any()
    tick(gate)
    assert gate.confirmed.all()


def test_airborne_loss_requires_fresh_ground_evidence_before_reloading():
    gate = ContactGatedGait()
    tick(gate)
    tick(gate)
    assert gate.confirmed.all()
    tick(gate, heights=[.034, .02, .02, .02])
    assert not gate.confirmed[0]
    tick(gate)
    assert not gate.confirmed[0]
    tick(gate)
    assert gate.confirmed[0]


def test_missing_contact_never_becomes_support_and_times_out():
    gate = ContactGatedGait()
    for _ in range(15):
        assert not tick(gate, [0.] * 4, [.08] * 4).any()
    with pytest.raises(TouchdownTimeout, match=r"touchdown timeout after 0\.30s: FL,FR,RL,RR"):
        tick(gate, [0.] * 4, [.08] * 4)


def test_one_impulse_does_not_confirm_landing():
    gate = ContactGatedGait()
    tick(gate)
    assert not gate.confirmed.any()
    tick(gate, [0.] * 4)
    assert not gate.confirmed.any()


def test_repeated_ground_contact_with_one_unloaded_tick_confirms_landing():
    gate = ContactGatedGait()
    tick(gate)
    tick(gate, [0.] * 4)
    tick(gate)
    assert gate.confirmed.all()
    assert not gate.search.any()


def test_landing_load_ramps_and_releases_gait_clock():
    gate = ContactGatedGait()
    tick(gate)
    tick(gate)
    assert np.all((gate.load > 0) & (gate.load < 1))
    assert gate.blocked
    tick(gate)
    tick(gate)
    assert not gate.blocked
    assert gate.time == 0.
    tick(gate)
    assert gate.time > 0.


def test_liftoff_clears_previous_contact_and_load():
    gate = ready()
    gate.time = .06
    schedule = tick(gate)
    np.testing.assert_array_equal(schedule[:, 0], [1., 0., 0., 1.])
    assert not gate.confirmed[[1, 2]].any()
    assert not gate.load[[1, 2]].any()


def test_already_airborne_feet_finish_swing_while_other_support_is_missing():
    gate = ready()
    gate.time = .04
    tick(gate)  # FR/RL have started their swing.
    for _ in range(10):
        schedule = tick(gate, [0., 50., 50., 50.], [.08, .02, .02, .02])
    assert gate.search[0]
    np.testing.assert_array_equal(schedule[[1, 2], 0], [1., 1.])


@pytest.mark.parametrize("progress", [0., 1.])
def test_swing_has_zero_endpoint_velocity(progress):
    _, velocity = swing_foot_reference(progress, np.array([0., 0., .025]),
                                      np.array([.15, .02, .025]), duration_s=.16)
    np.testing.assert_allclose(velocity, np.zeros(3), atol=1e-10)


def test_paused_gait_holds_swing_position_without_velocity_feedforward():
    start, end = np.array([0., .1, .02]), np.array([.1, .12, .025])
    position, velocity = swing_foot_reference(.4, start, end, duration_s=.16, phase_rate=0.)
    np.testing.assert_array_equal(position, swing_foot_reference(.4, start, end, duration_s=.16)[0])
    np.testing.assert_array_equal(velocity, np.zeros(3))


def test_overlap_loss_of_both_diagonals_brakes_and_reports_only_expired_feet():
    gate = ready()
    gate.update([0., 0., 50., 50.], dt=.02, gait_hz=2.5, duty=.6, horizon_dt=.02,
                horizon=12, settling=False, foot_heights=[.08, .08, .02, .02], support_handover=True)
    assert gate.recovering_support and gate.posture_hold and gate.phase_rate == 0.
    gate.missing_age[0] = .30
    with pytest.raises(TouchdownTimeout, match=r"0\.30s: FL; FL Fz=0.00N airborne=True.*missing_age=0.320s"):
        tick(gate, [0., 0., 50., 50.], [.08, .08, .02, .02])


@pytest.mark.parametrize("airborne", range(4))
def test_clear_contact_evidence_for_one_foot_with_changing_window(airborne):
    gate = ready()
    for dt in (.01, .01, .005, .005, .02, .02, .01, .01):
        gate.update(np.full(4, 50.), dt=dt, gait_hz=2.5, duty=.6,
                    horizon_dt=.02, horizon=12, settling=True, foot_heights=np.full(4, .02))
    heights = np.full(4, .02)
    heights[airborne] = .08
    gate.update(np.full(4, 50.), dt=.02, gait_hz=2.5, duty=.6,
                horizon_dt=.02, horizon=12, settling=True, foot_heights=heights)
    assert gate.contact_age[airborne] == 0.
    np.testing.assert_allclose(np.delete(gate.contact_age, airborne), .06)
    assert len(gate._contact_window) == 4


def test_contact_threshold_and_load_after_alternating_impulses():
    gate = ContactGatedGait()
    for i in range(8):
        normal = [6. if i % 2 else 2., 5., 50., 50.]
        gate.update(normal, dt=.01, gait_hz=2.5, duty=.6, horizon_dt=.02,
                    horizon=12, settling=True, foot_heights=[.03, .02, .03001, .02])
        if i < 7:
            assert not gate.confirmed[0]
    np.testing.assert_array_equal(gate.confirmed, [True, False, False, True])
    np.testing.assert_allclose(gate.contact_age, [.04, 0., 0., .08])
    np.testing.assert_allclose(gate.load, [1/6, 0., 0., 5/6])
    np.testing.assert_allclose(gate.missing_age, [0., .08, .08, 0.])
