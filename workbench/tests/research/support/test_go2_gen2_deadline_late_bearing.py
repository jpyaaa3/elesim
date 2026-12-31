"""Invariants of the late hind landing probe, without a physics process."""
from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.support import go2_gen2_deadline_late_bearing as late
from workbench.research.support import go2_gen2_deadline_rear_floor as rear


def landing(leg=2):
    brake = SimpleNamespace(leg=leg, bearing=1, step=13, swing_ticks=12, done=[],
                            floor_weight=np.full(4, .8))
    sample = SimpleNamespace(loads=np.full((1, 4), 18.),
                             rot=[Rotation.from_euler("xyz", [.12, -.15, .34]).inv()])
    return brake, sample


def apply(probe, brake, sample, previous, active, depth=.035):
    delta = np.tile([.01, -.02, -depth], (4, 1))
    raw = brake.floor_weight[active, None] * delta[active]
    old = raw.copy()
    weights = brake.floor_weight.copy()
    after, rows = probe.apply(brake, sample, previous, active, delta, raw)
    np.testing.assert_array_equal(brake.floor_weight, weights)
    np.testing.assert_array_equal(raw, old)
    world = sample.rot[0].inv().apply(after - raw)
    np.testing.assert_allclose(world[:, :2], 0., atol=1.e-15)
    amounts = {row[0]: row[-1] for row in rows}
    np.testing.assert_allclose(-world[:, 2], [amounts.get(i, 0.) for i in active], atol=1.e-15)
    if not rows:
        assert after is raw
    return rows


@pytest.mark.parametrize("leg", [2, 3])
@pytest.mark.parametrize("done", [[], [0], [1, 0], [0, 1]])
def test_first_late_reading_and_vertical_decay_in_support(leg, done):
    probe = late.LateBearing()
    brake, sample = landing(leg)
    brake.done = done
    previous = np.ones(4)
    for k in range(6):
        brake.floor_weight = np.maximum(previous - .2, 0.)
        if k == 1:
            brake.done = [*done, leg]
            brake.leg, brake.step, brake.bearing = None, 0, 0
        rows = apply(probe, brake, sample, previous, [*done, leg])
        if k < 5:
            row, = rows
            assert row[:5] == [leg, int(k == 0), 13, 12, 18.]
            assert row[5:8] == pytest.approx([previous[leg], brake.floor_weight[leg], 1.-.2*k])
            assert 0 < row[-1] <= .010
        else:
            assert not rows and not probe.pending
        previous = brake.floor_weight.copy()


@pytest.mark.parametrize("reason", ["on_time", "paired_hold", "upward", "lost", "coefficient"])
def test_no_retry_after_first_contact(reason):
    probe = late.LateBearing()
    brake, sample = landing()
    if reason == "on_time":
        brake.step = brake.swing_ticks
    if reason == "paired_hold":
        brake.floor_weight[2] = 1.
    rows = apply(probe, brake, sample, np.ones(4), [2], depth=-.02 if reason == "upward" else .03)
    assert bool(rows) == (reason in {"lost", "coefficient"})
    brake.step += 1
    if reason == "lost":
        sample.loads[0, 2] = 5.
        brake.bearing = 0
    brake.floor_weight[2] = .95
    assert not apply(probe, brake, sample, np.full(4, .8), [2])
    assert not probe.pending
    brake.step += 1
    sample.loads[0, 2], brake.bearing, brake.floor_weight[2] = 16., 1, .8
    assert not apply(probe, brake, sample, np.ones(4), [2])


def test_early_samples_and_front_leg_do_not_arm_and_decay_is_per_leg():
    brake, sample = landing()
    probe = late.LateBearing()
    brake.leg = 0
    assert not apply(probe, brake, sample, np.ones(4), [0])
    brake.leg, brake.bearing = 3, 0
    assert not apply(probe, brake, sample, np.ones(4), [3])
    brake.bearing = 1
    sample.rot = [Rotation.from_euler("x", -.12)]
    row, = apply(probe, brake, sample, np.ones(4), [3], depth=.05)
    assert row[-1] == .010
    brake.leg = 2
    brake.floor_weight[3] = .6
    rows = apply(probe, brake, sample, np.array([1., 1., 1., .8]), [3, 2])
    assert [r[:2] for r in rows] == [[2, 1], [3, 0]]
    assert not apply(probe, brake, sample, brake.floor_weight.copy(), [0])
    assert not probe.pending


def evidence():
    n = 40
    z = dict(robust_phase=np.full(n, "transfer", dtype="U16"),
             robust_feedback=np.zeros((n, 52)), robust_targets=np.zeros((n, 50)))
    z["robust_targets"][:, 0] = np.arange(n)
    z["robust_targets"][:, 1] = 1.
    z["robust_phase"][0:14] = "place_RL"
    z["robust_phase"][15:24] = "walk"
    z["robust_phase"][24:38] = "place_RL"
    z["cts_late_bearing"] = np.array([[13, 2, 1, 13, 12, 18., 1., .8, 1., .007],
                                      [14, 2, 0, 13, 12, 12., .8, .6, .8, .006],
                                      [37, 2, 1, 13, 12, 16., 1., .8, 1., .008]])
    z["robust_feedback"][[13, 14, 37], 14] = [18., 12., 16.]
    return dict(scene="0", split="screen"), z, ("late-m2", {str(i) for i in range(16)}, None)


def test_independent_stops_can_each_trigger_on_an_odd_tick():
    case, z, config = evidence()
    late.verify(case, z, config)
    z["robust_phase"][15:24] = "settle"
    with pytest.raises(ValueError):
        late.verify(case, z, config)
    z["cts_late_bearing"] = np.empty((0, 10))
    late.verify(case, z, config)


@pytest.mark.parametrize("index,value", [(0, 13), (1, 1), (2, 1), (3, 12), (4, 10), (5, 12.01),
                                          (6, .7), (7, .5), (8, .7), (9, .010001), (9, np.nan)])
def test_reject_changed_trace(index, value):
    case, z, config = evidence()
    z["cts_late_bearing"][1, index] = value
    with pytest.raises(ValueError):
        late.verify(case, z, config)


@pytest.mark.parametrize("study,count", [("late-m2impact", 32), ("late-m2", 16)])
def test_signed_overlay_and_both_target_samples(monkeypatch, study, count):
    finish = b"""class LoadedFinish:
    def _place(self, s, previous_weight, active, delta, adjust, now, nxt):
        if active:
            now[active] += adjust
            nxt[active] += adjust
        return now, nxt
"""
    trial = b"""def run():
    roll_log=[]
    if ready:
        if stop:
            landing = finish.command(sensed,tau) if finish and age>=24 else None
    if replay:
        evidence.update(replay.finish())
"""
    key = "go2_compound_finish.py"
    original = {key: finish, "go2_compound_trial.py": trial}
    scenes = {str(i) for i in range(count)}
    entries = [dict(scene=scene, split="screen", **role) for scene in scenes
               for role in ({}, {"ablate": "off"})]
    config = study, scenes, None
    with pytest.raises(ValueError, match="physical finish"):
        late.overlay(original, entries, config)
    monkeypatch.setattr(rear, "PHYSICAL_FINISH", sha256(finish).hexdigest())
    patched = late.overlay(original, entries, config)
    assert original[key] == finish
    namespace = {}
    exec(patched[key], namespace)
    monkeypatch.setitem(sys.modules, "go2_gen2_deadline_late_bearing", late)
    brake, sample = landing()
    place = namespace["LoadedFinish"]._place
    assert "go2_gen2_deadline_late_bearing" in place.__code__.co_names
    delta = np.full((4, 3), -.03)
    now, nxt = place(brake, sample, np.ones(4), [2], delta, delta[[2]]*.8,
                     np.zeros((4, 3)), np.ones((4, 3)))
    assert brake.cts_late_rows[0][-1] > 0
    np.testing.assert_allclose(nxt - now, 1.)
    for bad in (entries[:-1], entries + entries[:1], [dict(entries[0], gen2_terrain={}), *entries[1:]]):
        with pytest.raises(ValueError):
            late.overlay(original, bad, config)
    for name in ("transfer", "taper"):
        with pytest.raises(ValueError):
            late.overlay({**original, f"go2_gen2_deadline_{name}.py": b""}, entries, config)
