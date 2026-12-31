"""Causality and fail-closed checks on CPU, without optimizing any weights."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")
from workbench.research.experiments import go2_teacher96_student as student

ROOT = Path(__file__).resolve().parents[4]


@pytest.fixture(autouse=True)
def imports(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "payload/runtime/docker/sim/app"))


def observation(k, *, yaw=0., halt=False):
    feedback = np.zeros(52)
    feedback[:3] = [0., 0., 0.] if halt else [.8, 0., .8]
    feedback[3:6] = [0., 0., yaw]
    feedback[6:9] = Rotation.from_euler("z", yaw).apply([.6, .15, 0.])
    feedback[12:16] = 50.
    feedback[16:28] = np.repeat([0., .8, -1.5], 4)
    return dict(feedback=feedback, arm_q=np.array([-.1, 0., -.4, .4]), arm_dq=np.zeros(4),
                sensor_stamps=np.full(4, k), valid=np.ones(4, bool), support=np.ones(4, bool),
                phase="decel" if halt else "walk", previous_residual=np.zeros(9),
                limited=np.zeros(9, bool), eligible=np.ones(9, bool))


def test_observation_is_119_columns_without_world_pose_clock_or_privileged_labels():
    assert student.INPUTS == 119
    a, b = student.Encoder(), student.Encoder(414)
    for k in range(4):
        left = observation(k, yaw=.01*k)
        right = observation(k+414, yaw=.01*k + 1.4)
        right["feedback"][40:] = np.linspace(-22., 62., 12)
        x = a.step(k, **left)
        y = b.step(k+414, **right)
        np.testing.assert_allclose(x.features, y.features, atol=1.e-6)
        np.testing.assert_array_equal(x.decision, y.decision)
    for key in ("mass", "mu", "seed", "rank", "future_command", "force", "release", "wrench"):
        with pytest.raises(TypeError):
            a.step(4, **observation(4), **{key: 7})
    from elesim_sim.robot.go2.home_gait.equations import leg_angles
    q = np.r_[[.1, -.1, .1, -.1], [.8, .8, 1., 1.], [-1.5]*4]
    np.testing.assert_allclose(leg_angles(student.leg_fk(q)).T.ravel(), q)
    np.testing.assert_allclose(student.arm_axes(np.arange(12)), [0., 1., 4., 9.])


def test_sensor_delays_and_delivered_targets():
    encoder = student.Encoder()
    x = observation(0)
    with pytest.raises(ValueError, match="future"):
        encoder.step(0, **dict(x, sensor_stamps=[0, 0, 0, 1]))
    with pytest.raises(ValueError, match="arm goal"):
        encoder.step(0, **x, delivered_arm_goal=(1, np.zeros(4)))
    first = encoder.step(0, **x)
    assert not first.decision.any()
    second = encoder.step(1, **dict(observation(1), sensor_stamps=[1, 0, 1, 1]))
    assert not second.decision.any()
    third = encoder.step(2, **dict(observation(2), sensor_stamps=[2, 0, 2, 2]))
    assert not third.decision.any()
    with pytest.raises(ValueError, match="stale"):
        encoder.step(3, **dict(observation(3), sensor_stamps=[3, 0, 3, 3]))
    encoder.step(3, **observation(3))
    fourth = encoder.step(4, **observation(4), delivered_arm_goal=(3, np.zeros(4)))
    assert fourth.decision[:6].all() and fourth.features[-1] == 1.
    encoder.step(5, **observation(5))
    stale = encoder.step(6, **dict(observation(6), valid=np.array([True, True, False, True])))
    assert not stale.decision.any()
    assert not stale.features[52:60].any()


def test_stop_and_swing_decisions_only_once_without_erasing_history():
    encoder = student.Encoder()
    frames = []
    for k in range(12):
        row = observation(k, halt=3 <= k < 7 or k >= 9)
        frames.append(encoder.step(k, **row, planned_leg=0, swing_event=k//6))
    assert [k for k, f in enumerate(frames) if f.decision[8]] == [4, 10]
    assert [k for k, f in enumerate(frames) if f.decision[6:8].all()] == [0, 6]
    assert all(not f.decision.any() for f in frames[1::2])
    # An odd-tick request cancelled before the next even tick is never sampled.
    fresh = student.Encoder()
    for k in range(3):
        assert not fresh.step(k, **observation(k, halt=k == 1)).decision[8]


def batch():
    x = torch.zeros((1, 64, student.INPUTS))
    x[:, :, :3] = torch.arange(64)[None, :, None]/64.
    chosen = torch.zeros((1, 64, 9), dtype=torch.bool)
    chosen[:, ::2, :6] = True
    chosen[:, 20, 6:] = True
    return x, chosen


@torch.no_grad()
def test_recurrent_prefix_reconstruction_no_future_input_or_unapproved_action():
    network = student.Student(approved=np.ones(9, bool))
    x, chosen = batch()
    whole = network(x, chosen, first_tick=0)
    assert not whole.action.any() and whole.decision.any()
    assert whole.hidden.shape == (1, 1, 64) and whole.wrench.shape == (1, 64, 12)
    assert whole.value.shape == (1, 64)
    initial = network(x[:, :16], chosen[:, :16], first_tick=0)
    later = network(x[:, 16:], chosen[:, 16:], first_tick=16, hidden=initial.hidden)
    torch.testing.assert_close(later.hidden, whole.hidden)
    torch.testing.assert_close(later.wrench, whole.wrench[:, 16:])
    x[:, 36:] += 10.
    other = network(x, chosen, first_tick=0)
    torch.testing.assert_close(other.wrench[:, :36], whole.wrench[:, :36])
    assert not torch.equal(other.hidden, whole.hidden)
    with pytest.raises(ValueError, match="odd"):
        network(x, chosen, first_tick=1)
    closed = student.Student()
    closed.actor.bias.fill_(1.)
    disabled = closed(x, chosen, first_tick=0)
    assert not disabled.action.any() and not disabled.decision.any()


@torch.no_grad()
def test_masked_probability_uses_only_selected_and_consumed_draws():
    x, chosen = batch()
    network = student.Student(approved=np.ones(9, bool))
    before = {name: t.clone() for name, t in network.state_dict().items()}
    output = network(x, chosen, first_tick=0)
    rng = torch.Generator().manual_seed(1)
    latent, action = student.draw(output, .1, rng)
    assert not action[~chosen].any()
    assert torch.all((action[..., 8] >= 0.) & (action[..., 8] <= 1.))
    # Event was prepared on tick 20 then vetoed. No log-density contribution.
    used = chosen.clone()
    used[:, 20, 6:] = False
    logp = student.log_probability(output, latent, .1, used)
    latent[~used] = 1234.
    torch.testing.assert_close(logp, student.log_probability(output, latent, .1, used))
    assert not logp[:, 1::2].any()
    with pytest.raises(ValueError):
        student.log_probability(output, latent, .1, torch.ones_like(used))
    empty = network(x, torch.zeros_like(chosen), first_tick=0)
    state = rng.get_state()
    student.draw(empty, .1, rng)
    assert torch.equal(state, rng.get_state())
    assert all(torch.equal(before[key], t) for key, t in network.state_dict().items())


def test_auxiliary_supervision_excludes_unfinished_central_difference():
    wrench = np.tile(np.arange(36.)[:, None], (1, 6))
    target, ok = student.wrench_supervision(wrench)
    assert not ok[:5].any() and not ok[:20, 6:].any()
    np.testing.assert_allclose(target[20, :6], 17.)
    np.testing.assert_allclose(target[20, 6:], 9.5)
    wrench[20:] = np.nan
    other, valid = student.wrench_supervision(wrench)
    np.testing.assert_array_equal(target[:21], other[:21])
    assert valid[20].all() and not valid[21].any()


@pytest.fixture
def sample_registry(monkeypatch):
    from workbench.research.analysis import go2_gen2_deadline_teacher_exclusions as old
    from workbench.research.support.go2_gen2_deadline_training import physical_id, family
    # A signed acquisition ledger is deliberately absent in a host-only fixture.
    monkeypatch.setattr(old, "check_candidates", lambda base, rows: old.Inventory(
        frozenset(), frozenset(), 0).check(rows))
    case = dict(split="train", key="W", n=160)
    record = student.Approval("1"*64, physical_id(case), family(case), "2"*64,
                              "3"*64, "recovery")
    return case, record


def test_provenance_rejects_public_train_records_repeat_families_and_unverified_sources(sample_registry):
    case, record = sample_registry
    cleared = {record.scene: record.lineage}
    public = student.public_sources()
    assert len(public) == 40
    for candidate, approval in ((dict(case, split="screen"), record),
                                (case, replace(record, source=next(iter(public)))),
                                (case, replace(record, replay=next(iter(public)))),
                                (case, replace(record, verdict="failed")),
                                (case, replace(record, lineage="4"*64)),
                                (case, replace(record, family="5"*64))):
        with pytest.raises(ValueError, match="lineage"):
            student.TrainingRegistry(None, [candidate], [approval], cleared_lineages=cleared)
    with pytest.raises(ValueError, match="lineage"):
        student.TrainingRegistry(None, [case, case], [record, replace(record, source="9"*64)],
                                 cleared_lineages=cleared)


@torch.no_grad()
def test_bc_contract_excludes_burn_in_unconsumed_and_saturated_axes(sample_registry):
    case, record = sample_registry
    registry = student.TrainingRegistry(None, [case], [record], cleared_lineages={record.scene: record.lineage})
    x, chosen = batch()
    mask = chosen[0].numpy()
    used = mask.copy()
    used[20, 6:] = False
    blocked = np.zeros_like(mask)
    blocked[16, 0] = True
    labels = np.tile(student.LIMITS, (64, 1))
    args = dict(chosen=mask, executed=used, saturated=blocked, action=labels, first_tick=0)
    target, active = registry.labels(record, **args)
    assert not target[:16].any() and not active[:16].any()
    assert not active[20, 6:].any() and not active[16, 0]
    assert active[18, :6].all()
    with pytest.raises(ValueError, match="unregistered"):
        registry.labels(replace(record, replay="6"*64), **args)
    network = student.Student(approved=np.ones(9, bool))
    output = network(x, chosen, first_tick=0)
    loss = student.imitation_loss(output, torch.tensor(target[None], dtype=torch.float32),
                                  torch.tensor(active[None]), joint_map=torch.zeros(1, 64, 12, 9),
                                  joint_valid=torch.ones(1, 64, dtype=torch.bool),
                                  wrench=torch.zeros(1, 64, 12),
                                  wrench_valid=torch.zeros(1, 64, 12, dtype=torch.bool),
                                  verdict=record.verdict)
    assert loss.item() == pytest.approx(1.)
