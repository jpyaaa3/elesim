"""Deterministic checks for the independent post-placement contact hypothesis."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import mirror
from workbench.research.support.go2_gen2_deadline_settle import (
    SettleContact, DELTA, BEFORE, AFTER, compare_prefix, overlay,
)


def scene(index=3):
    brake = SimpleNamespace(done=[2, 3, 0, 1], leg=None, phase="settle", fault="",
                            kp=np.full((4, 3), 90.), kd=np.full((4, 3), 6.))
    q = np.tile([0., 1., -1.5], (4, 1))
    sample = SimpleNamespace(q=q.T.reshape(1, 12), dq=np.zeros((1, 12)), loads=np.full((1, 4), 40.),
                             rot=Rotation.identity(1))
    target = q.copy()
    target[index] += np.array([-.14, -.18, .17]) * ([-1, 1, 1] if index%2 == 0 else [1, 1, 1])
    return brake, sample, q.ravel(), target.ravel()


def simulate(index=3, phase="settle", servo_gain=None):
    brake, sample, old, goal = scene(index)
    brake.phase = phase
    c = SettleContact(servo_gain)
    assert c.target(8, brake, sample, old) is old
    sample.loads[0, index] = 5.
    saved = goal.copy()
    changed = c.target(9, brake, sample, goal)
    np.testing.assert_array_equal(saved, goal)
    assert c.target(10, brake, sample, goal) is goal
    return old, goal, changed, c.export()


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("phase", ["hold", "settle"])
def test_all_four_legs_keep_linearized_vertical_reach_and_reduce_motor_demand(index, phase):
    old, goal, changed, record = simulate(index, phase)
    assert record["gen2_settle_first"] == 9
    trace = record["gen2_settle_contact"]
    assert trace.shape == (1, 69)
    row = trace[0]
    np.testing.assert_allclose(changed-goal, row[DELTA], atol=1.e-15)
    assert np.max(np.abs(row[DELTA])) <= .010
    assert np.max(np.abs(row[DELTA])) * 90. <= .80000001
    assert np.array_equal(row[DELTA].reshape(4, 3).any(axis=1), np.arange(4)==index)
    assert np.all((goal-changed)*(changed-old) >= -1.e-12)
    for reserve in (-.045, 0., .045):
        assert np.all(abs(changed-old+reserve) <= abs(goal-old+reserve)+1.e-12)
    before = row[BEFORE].reshape(4, 3)[index]
    after = row[AFTER].reshape(4, 3)[index]
    assert before[2] < 0. and abs(before[2]-after[2]) < 1.e-12
    assert np.linalg.norm(after[:2]) < np.linalg.norm(before[:2])


@pytest.mark.parametrize("index", [0, 2])
def test_mirrored_control(index):
    left = simulate(index)
    right = simulate(index+1)
    np.testing.assert_allclose(mirror(left[2]), right[2], atol=1.e-12)


def test_readback_caps_servo_change_and_invalid_telemetry_rejected():
    read = np.tile([90., 6., 200., 8.], (12, 1)).T
    _, _, _, record = simulate(servo_gain=read)
    delta = record["gen2_settle_contact"][0, DELTA]
    assert delta.any() and np.max(abs(delta)*200.) <= .80000001
    with pytest.raises(ValueError):
        simulate(servo_gain=np.ones((2, 12)))
    read[2, 0] = np.nan
    with pytest.raises(ValueError):
        simulate(servo_gain=read)


@pytest.mark.parametrize("field,value", [
    ("fault", "body_envelope"), ("fault", "unloaded_stand"), ("phase", "walk"),
    ("phase", "decel"), ("phase", "place_FL"), ("phase", "transfer"), ("leg", 2),
    ("done", [1, 0, 3]), ("done", [0, 0, 1, 3]),
])
def test_no_intervention_before_placement_or_on_fault(field, value):
    c = SettleContact()
    b, s, old, goal = scene()
    assert c.target(8, b, s, old) is old
    setattr(b, field, value)
    s.loads[0, 3] = 0.
    assert c.target(9, b, s, goal) is goal
    assert c.export()["gen2_settle_contact"].shape == (0, 69)


@pytest.mark.parametrize("condition", ["gap", "reset", "one_foot", "no_drop", "rising", "motor"])
def test_no_stale_or_unsafe_action(condition):
    c = SettleContact()
    brake, sample, old, goal = scene()
    assert c.target(8, brake, sample, old) is old
    sample.loads[0, 3] = 0.
    tick = 9
    if condition == "gap":
        tick += 1
    elif condition == "reset":
        brake = scene()[0]
    elif condition == "one_foot":
        sample.loads[0, :2] = 0.
    elif condition == "no_drop":
        sample.loads[0, 3] = 5.01
    elif condition == "rising":
        goal = 2*old-goal
    elif condition == "motor":
        sample.dq = (15.*(goal-old)).reshape(4, 3).T.reshape(1, 12)
    assert c.target(tick, brake, sample, goal) is goal
    assert c.export()["gen2_settle_first"] == -1


def test_first_transition_includes_response_state_only_on_following_tick():
    _, _, _, trace = simulate()
    source = dict(rows=np.zeros((13, 59)), write=np.zeros((12, 19)),
                  robust_targets=np.zeros((12, 50)), robust_policy_raw=np.zeros((12, 12)),
                  stages=np.array(["settle"]*13), robust_phase=np.array(["settle"]*12))
    source["write"][:, 1] = 1.
    changed = {k:v.copy() for k,v in source.items()}
    changed.update(trace)
    delta = trace["gen2_settle_contact"][0, DELTA]
    changed["write"][9, 7:] = delta
    changed["robust_targets"][9, 38:] = delta
    changed["rows"][10, 6] = 1.
    assert compare_prefix(source, changed) == 9
    changed["rows"][9, 6] = 1.
    with pytest.raises(AssertionError):
        compare_prefix(source, changed)
    changed["rows"][9, 6] = 0.
    changed["write"][9, 8] += .01
    with pytest.raises(AssertionError):
        compare_prefix(source, changed)
    changed["gen2_settle_first"] = 10
    with pytest.raises(ValueError):
        compare_prefix(source, changed)
    assert compare_prefix(source, {**source, **SettleContact().export()}) == -1


def test_overlay_fixed_branch_and_both_source_formats():
    raw = """def trial():
    source, timing, knees, elapsed, motor = [], [], [], [], []
    if True:
        if True:
            if True:
                if finish.phase in ("settle","hold") and not fault:
                    landing=landing+trim.apply(sensed)
                if terminal is not None and not fault:
                    landing=terminal.apply(k,finish.phase,sensed,finish.kp,landing)
    if replay:
        evidence.update(replay.finish())
"""
    text = overlay(raw)
    assert text.encode() == overlay(raw.encode())
    assert text.index("trim.apply") < text.index("settle_contact.target") < text.index("terminal.apply")
    for bad in (text, raw+raw, raw.replace("trim.apply", "another")):
        with pytest.raises(ValueError):
            overlay(bad)
