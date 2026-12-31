"""The support term, residual and last actuator write are separate signals."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_surface_servo import (
    LEG_ORDER, pitch_target, sample, verify_servo)


def sample_trace(*, policy=True, pitch=True, saturated=False):
    rows = np.zeros((5, 59))
    rows[:, 5] = 7.
    rows[:, 10:14] = [70., 70., 40., 40.]
    rows[:, 20:32] = [0.]*4+[.8]*4+[-1.6]*4
    rows[:, 44:56] = [.2, .14, 0., .2, -.14, 0., -.2, .14, 0., -.2, -.14, 0.]
    rows[:2, 56] = .8
    pair = np.zeros((4, 24))
    pair[:, :12] = rows[0, 20:32] + (2. if saturated else .01)
    if pitch:
        pair[:, 12:] = pitch_target(sample(rows[0]), rows[0, 56:])
    terminal = np.zeros((2, 39))
    terminal[:, 0] = [2, 3]
    terminal[:, 15:27] = .002
    terminal[:, 27:] = rows[0, 20:32][LEG_ORDER]
    target = np.zeros((4, 50))
    target[:, 0] = np.arange(4)
    target[2:, 1] = 1
    target[:2, 26:38] = pair[:2, :12]+pair[:2, 12:]
    target[2:, 26:38] = terminal[:, 27:]+terminal[:, 15:27]
    if policy:
        target[:, 14:26] = np.arange(12)*.0001
    target[:2, 38:] = target[:2, 26:38]+target[:2, 14:26]
    target[2:, 38:] = target[2:, 26:38]+target[2:, 14:26][:, LEG_ORDER]
    trace = np.zeros((4, 39))
    trace[:2, 3:15] = 20.*(target[:2, 38:]-rows[:2, 20:32])
    trace[:2, 15:27] = np.clip(trace[:2, 3:15], -23.5, 23.5)
    writes = np.zeros((4, 19))
    writes[:, 0] = 1
    writes[2:, 1] = 1
    writes[:2, 7:] = trace[:2, 15:27][:, LEG_ORDER]
    writes[2:, 7:] = target[2:, 38:]
    z = dict(write=writes, rows=rows, trace=trace, terminal_trace=terminal, pressure_pair=pair)
    if policy:
        z["robust_targets"] = target
    return z


@pytest.mark.parametrize("policy", [False, True])
@pytest.mark.parametrize("pitch", [False, True])
def test_replay(policy, pitch):
    z = sample_trace(policy=policy, pitch=pitch)
    result = verify_servo(z, pitch_feedback=pitch)
    assert result["support_ticks"] == 2*int(pitch)
    assert result["residual_position_ticks"] == result["residual_torque_ticks"] == 2*int(policy)


def test_saturation_removes_torque_effect():
    result = verify_servo(sample_trace(saturated=True), pitch_feedback=True)
    assert result["support_ticks"] == result["residual_torque_ticks"] == 0
    assert result["residual_position_ticks"] == 2


@pytest.mark.parametrize("key,k,col", [
    ("write", 0, 0), ("write", 1, 1), ("write", 1, 8), ("write", 2, 7),
    ("robust_targets", 1, 30), ("robust_targets", 2, 23), ("robust_targets", 3, 1),
    ("terminal_trace", 0, 0), ("terminal_trace", 1, 15), ("pressure_pair", 1, 12),
    ("pressure_pair", 0, 5), ("trace", 1, 3), ("trace", 0, 16)])
def test_changed_reference_or_motor_write_fails(key, k, col):
    z = sample_trace()
    z[key][k, col] += .001
    with pytest.raises((AssertionError, ValueError)):
        verify_servo(z, pitch_feedback=True)


def test_no_position_ticks_before_early_fault():
    z = sample_trace()
    for k in ("trace", "pressure_pair", "write", "robust_targets"):
        z[k] = z[k][:2]
    z["rows"] = z["rows"][:3]
    z["terminal_trace"] = z["terminal_trace"][:0]
    assert verify_servo(z, pitch_feedback=True)["position_ticks"] == 0


@pytest.mark.parametrize("policy", [False, True])
@pytest.mark.parametrize("forward_first", [False, True])
def test_pitch_switches_on_reversal_and_keeps_last_drive_during_deceleration(policy, forward_first):
    forward = sample_trace(policy=policy, pitch=True)
    backward = sample_trace(policy=policy, pitch=False)
    backward["rows"][:2, 56] = -.8
    first, second = (forward, backward) if forward_first else (backward, forward)
    z = {key: np.concatenate((first[key][:1], data[:1], data))
         for key, data in second.items() if key != "terminal_trace"}
    z["rows"][2:, 56:59] = 0.
    z["terminal_trace"] = second["terminal_trace"]
    z["terminal_trace"][:, 0] += 2
    if policy:
        z["robust_targets"][:, 0] = np.arange(6)
    result = verify_servo(z, pitch_feedback=True)
    assert result["support_ticks"] == (1 if forward_first else 3)
    z["rows"][1, 56] = z["rows"][0, 56]
    with pytest.raises(AssertionError):
        verify_servo(z, pitch_feedback=True)


def lost_trace(*, policy=True):
    z = sample_trace(policy=policy)
    for key in ("rows", "write", "trace", "pressure_pair", "robust_targets"):
        if key in z:
            z[key] = np.concatenate((np.repeat(z[key][:1], 24, axis=0), z[key]))
    z["rows"][:, 0] = np.arange(29)
    z["rows"][2:, 56:59] = 0.
    z["rows"][-2, 13] = 5.
    z["case"] = json.dumps(dict(n=2, split="surface_transport"))
    z["fault"] = "unloaded_stand"
    z["stages"] = np.array(["cts"]*2+["zero"]*24+["hold", "hold", "zero"])
    z["terminal_trace"] = z["terminal_trace"][:1]
    z["terminal_trace"][0, 0] = 26
    z["stand"] = z["terminal_trace"][0, 27:].copy()
    z["write"][-1, 7:] = z["stand"]
    if policy:
        z["robust_phase"] = z["stages"][:-1].copy()
        z["robust_feedback"] = np.zeros((28, 52))
        z["robust_feedback"][:, 12:16] = z["rows"][:-1, 10:14]
        actor = z["robust_targets"]
        actor[:, 0] = np.arange(28)
        actor[-1, 26:38] = z["stand"]
        actor[-1, 38:] = z["stand"]+actor[-1, 14:26][LEG_ORDER]
        z["write"][-1, 7:] = actor[-1, 38:]
    return z


@pytest.mark.parametrize("policy", [False, True])
def test_only_fault_tick_bypasses_damping_and_still_counts_as_a_write(policy):
    z = lost_trace(policy=policy)
    result = verify_servo(z, pitch_feedback=True)
    assert result["position_ticks"] == 2
    assert result["residual_position_ticks"] == 2*int(policy)
    z["write"][-1, 7:] += .002
    with pytest.raises(AssertionError):
        verify_servo(z, pitch_feedback=True)


@pytest.mark.parametrize("policy", [False, True])
@pytest.mark.parametrize("bad", ["missing", "extra", "fault", "late", "early", "phase", "stand", "prefix"])
def test_reject_spurious_or_unverified_bypass(policy, bad):
    z = lost_trace(policy=policy)
    if bad == "missing":
        z["terminal_trace"] = z["terminal_trace"][:0]
    elif bad == "extra":
        z["terminal_trace"] = np.repeat(z["terminal_trace"], 2, axis=0)
        z["terminal_trace"][1, 0] = 27
    elif bad == "fault":
        z["fault"] = "body_envelope"
    elif bad == "late":
        z["rows"][-2:, 13] = [45., 0.]
    elif bad == "early":
        z["rows"][-3, 13] = 5.
    elif bad == "phase":
        z["stages"][-2] = "zero"
    elif bad == "stand":
        z["stand"][2] += .002
    else:
        z["terminal_trace"][0, 15] += .002
    with pytest.raises((ValueError, AssertionError)):
        verify_servo(z, pitch_feedback=True)


@pytest.mark.parametrize("bad", ["base", "residual", "sensor", "phase"])
def test_faulting_actor_cannot_hide_changed_base_or_sensor(bad):
    z = lost_trace()
    if bad == "base":
        z["robust_targets"][-1, [26, 38]] += .002
        z["write"][-1, 7] += .002
    elif bad == "residual":
        z["robust_targets"][-1, 15] += .002
    elif bad == "sensor":
        z["robust_feedback"][-1, 15] += .001
    else:
        z["robust_phase"][-1] = "zero"
    with pytest.raises((AssertionError, ValueError)):
        verify_servo(z, pitch_feedback=True)
