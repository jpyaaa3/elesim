"""Synthetic E2 acquisition clocks, actor binding and motor checks."""
import numpy as np
import pytest

from workbench.research.analysis import go2_robust_training_sensors as audit
from workbench.research.analysis.go2_robust_domain import _sensors
from workbench.tests.research.analysis.test_go2_robust_acceptance_domain import sensor_stream


def packet():
    raw, case, rows = sensor_stream()
    k = len(rows)-1
    case.update(robust=dict(mode="context", sha256="a"*64), path="D2", boot=True,
                event_stop=dict(mode="transfer"), guarded_landing=True, command_history=True,
                dynamic=False, family=7, delay="dynamic")
    arms = raw["e2_arm_truth"]
    rows[:, 56:] = [.8, 0., .8]
    raw["robust_feedback"][:, :3] = rows[:-1, 56:]
    route = np.array([[i, stamp, 1, 0, int(i >= 3), 1.1, 1.1, 1.0552419142088323]
                      for i, stamp in enumerate(raw["sensor_timestamp"][:, 0])])
    raw.update(rl_clock=raw["sensor_timestamp"][:-1].copy(), rl_checkpoint="a"*64,
               arm0=np.r_[arms[0, :12], 0., 0.], arm_dq0=arms[0, 12:].copy(),
               arm_log=np.empty(0), arm_measured=arms[1:, :12].copy(), route_log=route,
               landing_log=np.empty((0, 11)), robust_policy_raw=np.zeros((k, 12)),
               source=np.tile([2, 0, -1, -1, -1, 0, 0], (k, 1)), boundary=np.zeros(3),
               prep=np.zeros(5), attempts=np.empty(0), boot=True, stages=np.full(k+1, "cts"),
               write=np.zeros((k, 19)), robust_phase=np.full(k, "walk"),
               robust_targets=np.zeros((k, 50)))
    raw["write"][:, 0] = 1.
    return raw, case, rows


def test_dynamic_clock_and_relative_imu_actor():
    raw, c, rows = packet()
    audit._schedule(c)
    info = _sensors(raw, c, rows)
    assert info["relative_imu_ticks"] == 7
    assert audit._actor(raw, c, rows, list(range(12)))["actor_samples"] == 8
    audit._servo(raw, c, rows, learned=True)


@pytest.mark.parametrize("field", ["rl_sensors", "rl_clock", "arm_dq0", "arm_measured",
                                    "route_log", "rl_checkpoint", "landing_log", "rl_arm_source"])
def test_actor_history_rejects_substitution(field):
    raw, c, rows = packet()
    if field == "rl_clock":
        raw[field][:, 3] = raw[field][:, 0]
    elif field == "rl_sensors":
        raw[field][4, 2:] = raw["e2_arm_truth"][4]
    elif field == "rl_checkpoint":
        raw[field] = "b"*64
    elif field == "landing_log":
        del raw[field]
    elif field == "rl_arm_source":
        raw[field] = raw["e2_arm_truth"][:-1]
    else:
        raw[field].flat[-1] += 1
    with pytest.raises(ValueError):
        audit._actor(raw, c, rows, list(range(12)))


@pytest.mark.parametrize("field", ["request", "odd", "slew", "writer", "stage", "solver"])
def test_motor_transitions_are_independent_of_sensor_timing(field):
    raw, c, rows = packet()
    if field == "request":
        raw["robust_targets"][1, 2] += .01
    if field == "odd":
        raw["robust_policy_raw"][3, 0] = raw["robust_targets"][3, 2] = .005
    if field == "slew":
        raw["robust_targets"][4, 14] = .02
    if field == "writer":
        raw["write"][2, 0] = 2
    if field == "stage":
        raw["robust_phase"][2] = "hold"
    if field == "solver":
        raw["source"][3, 0] = 1
    with pytest.raises(ValueError):
        audit._servo(raw, c, rows, learned=True)


@pytest.mark.parametrize("field", ["milliseconds", "unscheduled", "load_lag", "zero_delay"])
def test_schedule_is_not_an_unchecked_scalar_delay(field):
    _, c, _ = packet()
    schedules = c["physical"]["delay_ticks"]
    if field == "milliseconds":
        c["delay"] = 1
    if field == "unscheduled":
        c["family"] = 1
    if field == "load_lag":
        schedules["loads"] = [[0, 1]]
    if field == "zero_delay":
        schedules["imu"][0][1] = 0
    with pytest.raises(ValueError):
        audit._schedule(c)


def test_nominal_retains_family_label_without_clock_skew():
    raw, c, rows = packet()
    c.update(suite="E1", group="H", delay=0, gyro_sigma=0., mu=1., gain=1.,
             events=[], split="train", branch="nominal-123")
    c["physical"].update(upper_mass_kg=4.5, com_mm=[0., 0.], leg_gain=[1.]*4,
                         foot_friction=[.8]*4,
                         delay_ticks={s: [[0, 0]] for s in c["physical"]["delay_ticks"]})
    audit._schedule(c)
    with pytest.raises(ValueError, match="timestamps"):
        audit._actor(raw, c, rows, list(range(12)))
    for change in (dict(suite="E2"), dict(group="P"), dict(branch="dr-123"),
                   dict(gyro_sigma=.01), dict(events=[{"type":"boundary"}])):
        with pytest.raises(ValueError):
            audit._schedule(dict(c, **change))


def test_public_zero_records_do_not_prove_training():
    with pytest.raises(ValueError, match="training record"):
        audit.delivered({}, dict(robust=dict(mode="zero"), split="development"))


def test_public_off_proposals_still_observed_and_no_motor_correction():
    raw, c, rows = packet()
    c.update(ablate="off", split="development", suite="E2")
    raw["robust_policy_raw"][:2, 0] = .007
    audit._actor(raw, c, rows, list(range(12)), off=True)
    audit._servo(raw, c, rows, learned=True, off=True)
    with pytest.raises(ValueError, match="control path"):
        audit._actor(raw, c, rows, list(range(12)))
    with pytest.raises(ValueError, match="restricted"):
        audit._check(raw, dict(c, split="train"), learned=True, off=True)
    raw["robust_targets"][:2, 2] = .007
    with pytest.raises(ValueError, match="request"):
        audit._servo(raw, c, rows, learned=True, off=True)
