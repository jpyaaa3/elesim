"""Host-only actuator and archived-state checks. No solver GPU or physics."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_teacher96_action as adapter

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def sim_imports(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "payload/runtime/docker/sim/app"))


@pytest.fixture
def sample():
    data = np.zeros(52)
    data[12:16] = 48.
    data[16:28] = np.repeat([0., .8, -1.5], 4)
    data[40:] = np.array([[.20, .14, .022], [.20, -.14, .022],
                          [-.20, .14, .022], [-.20, -.14, .022]]).ravel()
    return data


def project(obs, action, *, k=2, phase="walk", position=False, prior=None, raw=None, **kwargs):
    prior = np.zeros(12) if prior is None else prior
    raw = np.zeros(12) if raw is None else raw
    base = obs[16:28].copy()
    if position:
        base = base[adapter.LEG_ORDER]
    row = adapter.target_row(k, position, raw, base, prior)
    return adapter.project_action(action, obs, obs, phase, row,
                                  base_position=[0., 0., .31], previous_delta=prior, **kwargs)


def test_physical_limits_and_invalid_inputs(sample):
    np.testing.assert_array_equal(adapter.clip_action(np.full(9, 50.)), adapter.LIMITS)
    np.testing.assert_array_equal(adapter.clip_action(np.full(9, -50.)),
                                  np.r_[-adapter.LIMITS[:8], 0.])
    for action in (np.ones(8), np.full(9, np.nan), np.full(9, np.inf)):
        with pytest.raises(ValueError):
            project(sample, action)
    with pytest.raises(ValueError):
        project(sample, np.zeros(9), loads=[1., 1., 1., 1.01])
    with pytest.raises(ValueError):
        project(sample, np.zeros(9), prior=np.full(12, .041))


def test_support_is_a_veto_and_repeated_observation_is_not_confirmation(sample):
    old = sample.copy()
    old[12] = 5.
    sample[40+3+2] = .031
    assert adapter.confirmed_support(sample, old, "place_RL").tolist() == [False, False, False, True]
    assert not adapter.confirmed_support(sample, old, "place_RL", allowed=[1, 1, 1, 0]).any()
    assert not adapter.confirmed_support(sample, sample, "walk", stamps=(0, 0)).any()
    assert not adapter.confirmed_support(sample, None, "walk").any()
    assert not adapter.confirmed_support(sample, old, "hold").any()
    with pytest.raises(ValueError):
        adapter.confirmed_support(sample, old, "walk", stamps=(2, 1))
    result = project(sample, adapter.LIMITS, allowed=[1, 0, 0, 0])
    assert result.reason == "insufficient_support"
    assert not result.active.any() and not result.delta.any()


@pytest.mark.parametrize("position", [False, True])
def test_zero_identity_and_odd_hold_even_across_mode_changes(sample, position):
    raw = np.linspace(-.025, .025, 12)
    base = sample[16:28].copy()
    if position:
        base = base[adapter.LEG_ORDER]
    row = adapter.target_row(2, position, raw, base, np.zeros(12))
    zero = project(sample, np.zeros(9), raw=raw, position=position)
    assert row[38:].tobytes() == zero.output.tobytes()
    prior = np.linspace(-.04, .04, 12)
    odd = project(sample, adapter.LIMITS, k=3, position=position, prior=prior)
    expected = base + (prior[adapter.LEG_ORDER] if position else prior)
    assert odd.output.tobytes() == expected.tobytes()
    assert not odd.active.any()
    release = project(sample, np.zeros(9), position=position, prior=prior)
    np.testing.assert_allclose(np.max(abs(release.delta)), .03)
    assert np.max(abs(release.delta-prior)) <= .0100000001


@pytest.mark.parametrize("position", [False, True])
def test_all_signed_axes_obey_cone_motor_order_and_combined_slew(sample, position):
    from workbench.research.experiments.go2_repair_finish import _reaction_torque
    base = sample[16:28]
    prior = np.linspace(-.002, .002, 12)
    raw = prior + .002
    neutral = project(sample, np.zeros(9), position=position, prior=prior, raw=raw)
    for axis in range(6):
        for sign in (-1, 1):
            u = np.zeros(9)
            u[axis] = sign*adapter.LIMITS[axis]
            result = project(sample, u, position=position, prior=prior, raw=raw)
            assert result.reason == "projected"
            assert sign * result.achieved[axis] > 0.
            np.testing.assert_allclose(result.achieved+result.error, u[:6], atol=1.e-12)
            assert np.max(abs(result.delta-prior)) <= .01000000001
            assert np.max(abs(result.delta)) <= .04
            f = result.nominal+result.forces
            assert np.all((f[:, 2] >= -1.e-7) & (f[:, 2] <= 180.0000001))
            assert np.all(np.linalg.norm(f[:, :2], axis=1) <= .55*f[:, 2] + 1.e-7)
            # Positive vertical GRF means downward foot effort, not J^T * GRF.
            tau = _reaction_torque(base[adapter.LEG_ORDER].reshape(4, 3), -result.forces)
            a = adapter.motor_write(sample, position, result.output)
            b = adapter.motor_write(sample, position, neutral.output)
            np.testing.assert_allclose((a-b)*(90. if position else 1.), tau.ravel(), atol=1.e-7)


def test_contact_change_rolls_off_old_force_and_rank_deficiency_is_reported(sample):
    result = project(sample, adapter.LIMITS, loads=[.1, 0., 0., .1],
                     previous_forces=np.tile([.2, .3, .2], (4, 1)))
    assert result.reason == "projected"
    assert result.support.tolist() == [True, False, False, True]
    assert not result.forces[1:3].any()
    assert not result.delta.reshape(3, 4)[:, 1:3].any()
    assert np.all((result.nominal+result.forces)[:, 2] <= 18.0000001)
    assert np.linalg.norm(result.error) > 0.
    sample[24:28] = 0.
    assert project(sample, adapter.LIMITS).reason == "ill_conditioned"


def test_heading_rotation_and_translation_invariance(sample):
    sample[3:5] = [.07, -.03]
    before = project(sample, adapter.LIMITS)
    moved = sample.copy()
    moved[5] = 1.4
    origin = np.array([2., -1., .31])
    moved[40:] = (Rotation.from_euler("z", moved[5]).apply(sample[40:].reshape(4, 3))
                  + [2., -1., 0.]).ravel()
    row = adapter.target_row(2, False, np.zeros(12), moved[16:28], np.zeros(12))
    after = adapter.project_action(adapter.LIMITS, moved, moved, "walk", row,
                                   base_position=origin, previous_delta=np.zeros(12))
    np.testing.assert_allclose(before.arms, after.arms, atol=1.e-12)
    np.testing.assert_allclose(before.delta, after.delta, atol=1.e-8)


def test_event_channels_are_explicitly_unavailable_in_servo_tapes(sample):
    result = project(sample, np.r_[np.zeros(6), adapter.LIMITS[6:]])
    assert result.reason == "event_requires_planner"
    assert result.unsupported == ("landing_x", "landing_y", "brake")
    assert not result.active[6:].any()
    assert not result.delta.any()


def test_planner_keeps_authority_and_consumes_only_one_fresh_swing():
    latch = adapter.LandingLatch()
    target = np.zeros(3)
    for k, leg, permitted, loaded in [(1, 2, True, False), (3, 2, True, False),
                                      (1, 3, True, False), (1, 2, False, False), (1, 2, True, True)]:
        latch.prepare(0, 2, adapter.LIMITS)
        out = latch.consume(k, leg, target, np.pi/2, authorized=permitted, loaded=loaded)
        if (k, leg, permitted, loaded) == (1, 2, True, False):
            np.testing.assert_allclose(out, [-.008, .008, 0.])
        else:
            np.testing.assert_array_equal(out, target)
        assert not latch.consume(k, leg, target, 0., authorized=True, loaded=False).any()


def test_deceleration_no_retroactivity_single_decision_and_restart():
    brake = adapter.BrakeBlend()
    values = []
    for k in range(5, 30):
        nominal = ((29-k)/24.)**3
        action = None if k < 8 else (adapter.LIMITS if k == 8 else np.zeros(9))
        values.append(brake.factor(k, 5, nominal, action))
        if k <= 8:
            assert values[-1] == nominal
    assert np.max(np.diff(values)) <= 0. and values[-1] == 0.
    assert values[4] > ((29-9)/24.)**3
    assert brake.factor(30, 5, 1., None, moving=True) == 1.
    assert brake.weight is None
    for k in range(31, 56):
        nominal = ((55-k)/24.)**4
        assert brake.factor(k, 31, nominal, np.zeros(9)) == nominal


def test_upstream_ik_recomputed_until_total_change_fits(sample):
    q = sample[16:28]
    scale, output = adapter.bounded_event(lambda x: q+.028*x, base=q, previous_delta=np.zeros(12),
                                          position=False, feedback=sample)
    assert scale == .25
    np.testing.assert_allclose(output, q+.007)


def test_pinned_state_with_no_earlier_active_option():
    base = ROOT / "workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base / "jobs-pair1017gabrupt").is_dir():
        pytest.skip("requires public Gen2 archive")
    inventory = ROOT / "workbench/evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv"
    result = adapter.audit_authority(base, inventory, "2")
    assert result["zero_target_ticks"] == 785
    assert result["decision_ticks"] == {"2": 498}
    assert result["max_force_write_error_Nm"] < 3.e-6
    assert not result["body_response_verified"]
    assert result["training_labels"] == 0
