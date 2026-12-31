"""Synthetic observation sequences and paired credit. No physics worker."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_robust_training_audit import replay
from workbench.research.experiments import go2_robust_binary as binary
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_control import RobustControl, Intervention
from workbench.research.experiments.go2_robust_reward import landing_cost, reward
from workbench.tests.research.experiments.test_go2_robust_actor import execute, trajectory
from workbench.tests.research.experiments.test_go2_robust_control import sample


def checkpoint(tmp_path, active=()):
    path = tmp_path/"context.npz"
    w = np.zeros(context.SHAPE)
    for family, decision in active:
        w[len(context.DECISIONS)*family + decision, 0] = 1.
    return dict(mode="context", path=str(path), sha256=context.save(path, w, np.zeros_like(w)))


def step(control, k, loads, command, stamp=None):
    s = sample()
    s.loads[0] = loads
    s.world_velocity[0, 0] = .5
    t = k if stamp is None else stamp
    control.actor.observe(k, k, np.zeros(12), np.zeros(12), stamps=[k, t, k, k])
    return control.target(k, s, command, np.zeros(12), False, "walk")


@pytest.mark.parametrize("u,group", [
    ([.8, 0., .8], 0), ([-.8, 0., -.8], 1),
    ([0., .35, .8], 2), ([0., .35, -.8], 3),
])
def test_mirrored_commands_are_isolated(tmp_path, u, group):
    spec = checkpoint(tmp_path, [(1, 1)])
    results = []
    for sign in (-1, 1):
        c = RobustControl(spec)
        q = step(c, 0, [49]*4, np.asarray(u)*[1, sign, sign])
        opt = c.export()["rl_options"][0]
        assert context.family(opt[7:]) == group
        assert bool(q.any()) == (group == 1)
        results.append(q)
    mirror = results[0].reshape(3, 4)[:, [1, 0, 3, 2]].copy()
    mirror[0] *= -1.
    np.testing.assert_allclose(mirror.ravel(), results[1], atol=1.e-12)


def test_unmatched_commands_reset_to_fixed_control(tmp_path):
    c = RobustControl(checkpoint(tmp_path, [(i, 1) for i in range(4)]))
    assert step(c, 0, [49]*4, [.8, 0., .8]).any()
    for k, u in enumerate(([.8, 0., 0.], [0., .35, 0.], [0., 0., -.8],
                           [.4, -.175, .4], [0., 0., 0.]), start=1):
        step(c, k, [49]*4, u)
    assert len(c.actor.choices) == 1 and not c.delta.any()
    assert (c.export()["rl_index"][1:] == -1).all()


def test_transfer_needs_two_distinct_contact_samples(tmp_path):
    spec = checkpoint(tmp_path, [(0, 7), (0, 8)])
    c = RobustControl(spec)
    a, b = [80, 5, 5, 80], [5, 80, 80, 5]
    for k in range(18):
        load = a if k < 11 else [0, 170, 0, 0] if k == 11 else b
        # A single loaded foot cannot confirm the second diagonal. The
        # capture at 12 is repeated at 13 and 14 while the joint clock moves.
        step(c, k, load, [.8, 0., .8], min(k, 12) if k <= 14 else k)
    z = c.export()
    for ch, times in ((1, [0, 16]), (2, [10, 16]), (0, [2])):
        o = z["rl_options"]
        picked = o[o[:, 1] == ch]
        np.testing.assert_array_equal(picked[:, 0], times)
        np.testing.assert_array_equal(picked[:, -1], np.arange(len(times)))
    assert not z["robust_targets"][:16, 14:26].any()
    assert z["robust_targets"][16, 14:26].any()
    np.testing.assert_array_equal(z["rl_clock"][14], [14, 12, 14, 14])
    z["sensor_timestamp"] = z["rl_clock"].copy()
    assert replay(z, dict(robust=spec), spec["path"], sample().feet[0]) < 1.e-9
    z["rl_clock"][14, 1] += 1
    with pytest.raises(AssertionError):
        replay(z, dict(robust=spec), spec["path"], sample().feet[0])


def test_transfer_and_restart_do_not_reuse_previous_choices(tmp_path):
    spec = checkpoint(tmp_path, [(0, 7)])
    c = RobustControl(spec)
    for k in range(8):
        load = [80, 5, 5, 80] if k < 2 else [5, 80, 80, 5]
        step(c, k, load, [.8, 0., .8] if k < 5 else [.8, 0., -.8])
    o = c.export()["rl_options"]
    np.testing.assert_array_equal(o[o[:, 1] == 1][:, [0, 2, -1]], [[0, 0, 0], [4, 1, 1], [6, 0, 0]])
    c.actor.reset()
    assert not c.actor.clocks and not c.actor.choices and c.actor.previous is None


def test_no_hidden_inputs_or_policy_substitution(tmp_path):
    spec = checkpoint(tmp_path)
    with pytest.raises(ValueError):
        context.ContextPolicy(dict(spec, seed=2))
    with pytest.raises(ValueError):
        context.ContextPolicy(dict(spec, noise=23, occurrence=1, sign=-1, explore=6))
    with pytest.raises(ValueError):
        context.load(spec["path"], "0"*64)
    with pytest.raises(ValueError):
        binary.load(spec["path"], spec["sha256"])
    path = tmp_path/"v2.npz"
    sha = binary.save(path, np.zeros(binary.SHAPE), np.zeros(binary.SHAPE))
    with pytest.raises(ValueError):
        context.load(path, sha)
    with pytest.raises(ValueError):
        context.save(tmp_path/"bad.npz", np.full(context.SHAPE, np.nan), np.zeros(context.SHAPE))
    with pytest.raises(ValueError):
        context.ContextPolicy(spec).observe(0, 0, np.zeros(12), np.zeros(12), stamps=[0, 1, 0, 0])
    with pytest.raises(ValueError):
        RobustControl(dict(spec, noise=23, occurrence=0, sign=-1, explore=1),
                      intervention=Intervention("off", 20))


def pair(tmp_path, ch, occurrence=0, *, handover=False, window=None):
    spec = checkpoint(tmp_path)
    w = np.zeros(context.SHAPE)
    out = []
    for sign in (1, -1):
        actor = dict(spec, noise=35, sign=sign, explore=ch, occurrence=occurrence)
        if window is not None:
            actor["window"] = window
        c = dict(n=50, tail=100, robust=actor, name=str(sign), key="WE", train_reserve=False)
        if handover:
            control = RobustControl(actor)
            for k in range(150):
                load = [80, 5, 5, 80] if k < 19 or k >= 30 else [5, 80, 80, 5]
                step(control, k, load, [.8, 0., -.8] if k < 50 else [0.]*3)
            z = control.export()
        else:
            z = execute(actor, release=50)
        writes = np.zeros((150, 19))
        writes[:, 0] = 1.
        writes[:, 7:] = z["robust_targets"][:, 38:]
        r = trajectory()
        r[:50, 58] = -.8
        z.update(rows=r, knee_z=np.full((151, 4), .2), boot=True, prep=np.zeros(5),
                 attempts=[], fault="", write=writes, case=json.dumps(c))
        out.append((c, context.credit(z, w, w)))
    return out


@pytest.mark.parametrize("ch", range(7))
def test_matched_credit_only_affects_one_direction_and_decision(tmp_path, ch):
    data = pair(tmp_path, ch)
    w = np.zeros(context.SHAPE)
    after, value, report = context.improve(data, w, w)
    assert report[ch, 0] == report[:, 0].sum() == 1
    assert value[ch].any()
    assert not after[np.arange(len(w)) != ch].any()
    assert not value[np.arange(len(w)) != ch].any()


def test_unreached_cut_and_suppressed_actions_do_not_count(tmp_path):
    batch = pair(tmp_path, 1, 1)
    assert context.matched(batch)[1] == ["decision_unreached"]*2
    coverage = context.coverage([c for c, _ in batch], batch, np.zeros((context.SHAPE[0], 4)))
    assert coverage["missing"] == [["WE", "steer_transfer"]]
    assert coverage["discarded"] == {"decision_unreached": 2}
    assert coverage["fitted_pairs"] == 0
    with pytest.raises(ValueError, match="No complete"):
        context.improve(batch, np.zeros(context.SHAPE), np.zeros(context.SHAPE))


@pytest.mark.parametrize("ch", [1, 2])
def test_only_first_confirmed_transfer_is_randomized(tmp_path, ch):
    batch = pair(tmp_path, ch, occurrence=1, handover=True)
    for _, data in batch:
        o = data["options"]
        decisions = o[o[:, 1] == ch]
        np.testing.assert_array_equal(decisions[:, 4], [1., .5, 1.])
        np.testing.assert_array_equal(decisions[:, -1], [0, 1, 1])
        assert o[data["experiment"][0], 0] == 20
    w = np.zeros(context.SHAPE)
    _, _, stats = context.improve(batch, w, w)
    assert stats[6+ch, 0] == stats[:, 0].sum() == 1
    report = context.coverage([c for c, _ in batch], batch, stats)
    assert report["fitted_pairs"] == 1 and not report["missing"]
    with pytest.raises(ValueError, match="statistics"):
        context.coverage([c for c, _ in batch], batch, np.zeros_like(stats))


@pytest.mark.parametrize('channel', [1, 2])
def test_window_selects_only_a_real_transfer_and_does_not_create_one(tmp_path, channel):
    batch = pair(tmp_path, channel, 1, handover=True, window=[24, 72])
    for _, data in batch:
        decisions = data["options"][data["options"][:, 1] == channel]
        np.testing.assert_array_equal(decisions[:, 4], [1., 1., .5])
        assert data["start"][data["experiment"][0]] == 32
    a, b = [x[1] for x in batch]
    np.testing.assert_array_equal(a["prefix"], b["prefix"])
    assert (a["writes"][0] != b["writes"][0]).any()
    other = tmp_path / "no_more_transfers"
    other.mkdir()
    missed = pair(other, channel, 1, handover=True, window=[34, 82])
    assert context.matched(missed)[1] == ["decision_unreached"] * 2


def test_no_training_clock_at_inference_or_on_unrelated_channels(tmp_path):
    spec = checkpoint(tmp_path)
    for extra in (dict(window=[0, 48]),
                  dict(window=[0, 48], explore=4, occurrence=1, sign=1, noise=53),
                  dict(window=[0, 48], explore=1, occurrence=0, sign=1, noise=53),
                  dict(window=[1, 48], explore=1, occurrence=1, sign=1, noise=53)):
        with pytest.raises(ValueError):
            context.ContextPolicy(dict(spec, **extra))


def stop_trace(spec, *, weak, mirror=False):
    s = sample()
    c = RobustControl(spec, s.feet[0].copy())
    s.omega[0, 2] = -.1 if mirror else .1
    # The tentative choice at 76 is vetoed. The first real swing can
    # lack a basis for its entire duration, but is still a swing.
    changes = {0: "walk", 50: "decel", 74: "transfer", 76: "place_FL", 77: "transfer",
               78: "place_RR", 83: "place_FL", 89: "transfer", 90: "place_RL",
               94: "place_FR", 99: "settle", 110: "hold"}
    for k in range(150):
        if k in changes:
            phase = changes[k]
            if mirror and phase.startswith("place_"):
                phase = phase[:-1] + ("R" if phase[-1] == "L" else "L")
        loads = [0, 50, 50, 0] if weak and 78 <= k < 83 else [49]*4
        s.loads[0] = np.reshape(loads, (2, 2))[:, ::-1].ravel() if mirror else loads
        u = [.8, 0., .8 if mirror else -.8] if k < 50 else [0.]*3
        c.actor.observe(k, k, np.zeros(12), np.zeros(12))
        c.target(k, s, u, np.zeros(12), k >= 74, phase)
    z = c.export()
    r = trajectory()
    r[:50, 58] = .8 if mirror else -.8
    writes = np.zeros((150, 19))
    writes[:, 0] = 1.
    writes[:, 7:] = z["robust_targets"][:, 38:]
    case = dict(n=50, tail=100, robust=spec, name=str(spec["sign"]), key="WE", train_reserve=False)
    z.update(rows=r, knee_z=np.full((151, 4), .2), boot=True, prep=np.zeros(5), attempts=[],
             fault="", write=writes, case=json.dumps(case))
    return case, z


@pytest.mark.parametrize("weak", [True, False])
def test_second_actual_swing_gets_independent_credit(tmp_path, weak):
    spec = checkpoint(tmp_path)
    w = np.zeros(context.SHAPE)
    batch = []
    for sign in (1, -1):
        actor = dict(spec, noise=33, explore=4, occurrence=1, sign=sign)
        case, z = stop_trace(actor, weak=weak)
        o = z["rl_options"]
        swings = o[o[:, 1] == 4]
        np.testing.assert_array_equal(swings[:, 0], [84, 92, 96] if weak else [80, 84, 92, 96])
        np.testing.assert_array_equal(swings[swings[:, 4] == .5, 0], [84])
        np.testing.assert_array_equal(swings[-3:, -4], [.5, .75, 1.])
        assert (z["rl_index"][:40, 4] == -1).all()
        assert replay(z, case, spec["path"], sample().feet[0]) < 1.e-9
        data = context.credit(z, w, w)
        assert not data["active"][5]  # The held odd tick at 89 belongs to transfer.
        batch.append((case, data))
        z["robust_phase"][77] = "place_FL"
        with pytest.raises(ValueError, match="swing"):
            context.credit(z, w, w)
    stats = np.zeros((context.SHAPE[0], 4))
    stats[4, 0] = 1
    result = context.coverage([entry[0] for entry in batch], batch, stats)
    assert result["effects"] == [dict(pair=33, direction="WE", target="place_2",
                                      chosen=84, motor=84, phase="place_FL")]


def test_missing_placement_does_not_shift_intervention_and_pose_is_mirrored(tmp_path):
    actor = dict(checkpoint(tmp_path), noise=51, explore=4, occurrence=0, sign=1)
    w = np.zeros(context.SHAPE)
    _, a = stop_trace(actor, weak=True)
    _, b = stop_trace(actor, weak=True, mirror=True)
    for z in (a, b):
        assert context.credit(z, w, w)["empty"]
    np.testing.assert_array_equal(a["rl_options"], b["rl_options"])


def test_no_credit_from_truncated_or_unmatched_motor_commands(tmp_path):
    batch = pair(tmp_path, 3)
    a, b = batch[0][1], batch[1][1]
    assert context.matched(batch[:1])[1] == ["missing_mate"]
    b["timeout"][-1] = True
    assert context.matched(batch)[1] == ["missing_mate", "budget_cut"]
    b["timeout"][-1] = False
    a["writes"][:] = b["writes"]
    assert context.matched(batch)[1] == ["no_motor_effect"]*2
    b["prefix"] = np.zeros_like(a["prefix"])
    with pytest.raises(ValueError, match="pre-action"):
        context.matched(batch)
    batch[1][0]["delay"] = 2
    with pytest.raises(ValueError, match="external"):
        context.matched(batch)


def test_post_write_load_cost_excludes_swing_and_honors_release_deadline():
    measured = np.zeros((220, 59))
    measured[:, 10:14] = 40.
    phase = np.full(220, "hold", dtype="U16")
    phase[45:55] = "place_FL"
    measured[45:55, 10] = 0.  # left fore in flight as commanded
    measured[49:51, 13] = 0.  # opposite rear no longer bearing
    measured[119:122, 14] = [.03, .02638, .02279]
    measured[184, 17] = .08
    cost = landing_cost(measured, phase)
    np.testing.assert_array_equal(np.flatnonzero(cost), [49, 50, 120, 121, 184])
    assert cost[120] > cost[121] > cost[184]
    np.testing.assert_array_equal(landing_cost(measured[:122], phase[:122]), cost[:122])
    with pytest.raises(ValueError):
        landing_cost(measured, phase[:-1])


def test_brake_foot_excursion_is_anchored_at_release():
    rows = trajectory()
    knees = np.full((len(rows), 4), .2)
    targets = np.zeros((len(rows)-1, 50))
    phase = np.where(rows[:-1, 56], "walk", "hold")
    def tail():
        return reward(rows, knees, targets, fault="", horizon=150, placement_phases=phase)[50:].sum()
    before = tail()
    rows[11:, 44] = .025
    assert tail() == pytest.approx(before)
    rows[80:, 44] += .012
    assert tail() < before
