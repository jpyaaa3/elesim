"""The lateral release may change preload and landing reference only."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2.home_gait.equations import LEG_ORDER, STAND_Q
from workbench.research.analysis.go2_lateral_support import contact_summary, physical
from workbench.research.experiments.go2_compound_finish import LoadedFinish
from workbench.research.experiments.go2_lateral_support import LateralSupport


def fixture(mode="load"):
    root = Path(__file__).resolve().parents[4]
    gait = root / "payload/runtime/docker/sim/app/elesim_sim/robot/go2/home_gait"
    with np.load(gait / "loaded_stand.npz") as z:
        ref = dict(z)
    rot = Rotation.from_euler("xyz", ref["rpy"][None]).inv()
    pos = ref["body"][None].copy()
    sample = SimpleNamespace(
        q=ref["joints"][None], dq=np.zeros((1, 12)), rpy=ref["rpy"][None], pos=pos, rot=rot,
        feet=(rot.inv().apply(ref["feet"]) + pos)[None],
        loads=np.array([[55., 55., 35., 35.]]),
        world_velocity=np.zeros((1, 3)), omega=np.zeros((1, 3)),
    )
    return sample, LateralSupport(ref, STAND_Q[LEG_ORDER], {"mode": mode})


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        fixture("other")


@pytest.mark.parametrize("mode", ["load", "landing"])
def test_stable_preload_is_identical_and_loss_after_hold_still_faults(mode):
    sample, brake = fixture(mode)
    base = LoadedFinish(brake.ref, STAND_Q[LEG_ORDER])
    sample.feet[0, :2, 1] += [-.07, .08]
    sample.loads[0, 0] = 20.
    for _ in range(95):
        np.testing.assert_array_equal(brake.command(sample, np.zeros(12)),
                                      base.command(sample, np.zeros(12)))
    assert brake.hold and not brake.falling and brake.age == base.age
    sample.loads[0, 1] = 5.
    brake.command(sample, np.zeros(12))
    assert brake.fault == "unloaded_stand"


@pytest.mark.parametrize("front", [0, 1])
def test_only_the_first_forefoot_recovers_preload_and_time_is_unchanged(front):
    sample, brake = fixture()
    base = LoadedFinish(brake.ref, STAND_Q[LEG_ORDER])
    delta = []
    sample.loads[0, front] = 0.
    for k in range(70):
        # A single impact cannot enable the next leg. It takes two new
        # loaded samples after a brief loss of support.
        sample.loads[0, front] = {17: 150., 18: 5., 19: 185., 20: 111.}.get(
            k, 50. if k > 20 else 0.)
        initial = base.command(sample, np.zeros(12))
        changed = brake.command(sample, np.zeros(12))
        assert (brake.done, brake.leg, brake.age) == (base.done, base.leg, base.age)
        if k < 20:
            assert not brake.done and not brake.falling
        if k == 20:
            assert brake.falling and brake.done == [front] and brake.leg == 3 - front
        diff = (changed - initial).reshape(4, 3)
        assert not np.delete(diff, front, axis=0).any()
        if brake.done != [front]:
            assert not diff.any()
        delta.append(diff[front])
    delta = np.array(delta)
    np.testing.assert_allclose(delta[23], .32 * brake.preload[front])
    assert abs(delta).max() <= .03000001
    assert abs(np.diff(delta, axis=0)).max() <= .01000001


@pytest.mark.parametrize("front", [0, 1])
def test_last_anchor_moves_at_full_swing_without_acknowledging_contact(front):
    sample, brake = fixture("landing")
    sample.feet[0, front, 1] += -.09 if front == 0 else .09
    brake.command(sample, np.zeros(12))
    brake.age = 40
    brake.falling = True
    brake.done = [front ^ 1, 2, 3]
    sample.loads[0, front] = 0.
    brake.command(sample, np.zeros(12))
    assert brake.leg == front
    for _ in range(brake.swing_ticks // 2 - 1):
        brake.command(sample, np.zeros(12))
    assert abs(brake.anchors[front, 1] - brake.targets[front, 1]) > .08
    for _ in range(12):
        brake.command(sample, np.zeros(12))
        np.testing.assert_array_equal(brake.anchors[front], brake.targets[front])
        assert front not in brake.done and brake.leg == front
    for force in (70., 0., 30., 40.):
        sample.loads[0, front] = force
        brake.command(sample, np.zeros(12))
        assert (front in brake.done) == (force == 40.)


def test_physical_gate_is_not_the_hold_stage():
    sample, brake = fixture()
    rows = np.zeros((4, 59))
    rows[:, 1:4] = sample.pos
    rows[:, 4:7] = np.rad2deg(sample.rpy)
    rows[:, 10:14] = sample.loads
    rows[:, 20:32] = sample.q
    feet = np.broadcast_to(brake.ref["feet"], (4, 4, 3)).copy()
    feet[:3, 0, 1] -= [.01031, .01016, .010015]
    rows[:, 44:56] = (sample.rot.inv().apply(feet.reshape(-1, 3)) + sample.pos).reshape(4, 12)
    rows[:, 14] = [.02472, .02129, .01823, .01560]
    rows[-1, 9] = 1
    failed, values = physical(rows, brake.ref)
    np.testing.assert_array_equal(failed["velocity"], [True, True, False, False])
    np.testing.assert_array_equal(failed["foot_xy"], [True, True, True, False])
    assert values["max_xy_mm"][2] == pytest.approx(10.015)
    rows[0, 9] = 1
    with pytest.raises(ValueError, match="physical Stand"):
        physical(rows, brake.ref)


def test_load_report_uses_delivered_samples_and_observed_contacts_separately():
    stages = np.array(["place_FL"]*5 + ["place_RR"]*5 + ["place_RL"]*5
                      + ["place_FR"]*5 + ["settle", "hold"])
    rows = np.zeros((len(stages), 59))
    rows[:, 10:14] = 40.
    rows[1:4, 10] = [0., 185., 111.]
    rows[6:9, 13] = 0.
    rows[7:9, 10] = 0.
    writes = np.zeros((len(stages)-1, 19))
    writes[:, 1] = 1.
    writes[19:21, 10] = [.071, -.06]
    metrics = {"front_width_deficit_mm": np.zeros(len(stages))}
    summary = contact_summary(stages, rows, writes, 2, metrics)
    assert summary["first_contact_tick"] == 2
    assert summary["falling_impact"] and summary["double_unload_ticks"] == 2
    assert summary["double_unload_first"] == 7
    assert summary["last_landing_ack"] == 20
    assert summary["last_hip_delta_rad"] == pytest.approx(-.131)
    assert not contact_summary(stages, rows, writes, 0, metrics)["falling_impact"]
