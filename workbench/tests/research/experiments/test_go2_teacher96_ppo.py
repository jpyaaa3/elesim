"""CPU-only synthetic losses and derivatives. No optimizer or parameter update."""
from dataclasses import replace
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from workbench.research.experiments import go2_teacher96_ppo as ppo
from workbench.research.experiments import go2_teacher96_student as student


def inputs(n):
    reward = torch.zeros(1, n*2, dtype=torch.float64)
    value = reward[:, ::2].clone()
    return dict(reward=reward, value=value, active=torch.ones_like(value, dtype=torch.bool),
                valid=torch.ones_like(reward, dtype=torch.bool),
                terminated=torch.zeros_like(reward, dtype=torch.bool),
                truncated=torch.zeros_like(reward, dtype=torch.bool), bootstrap=value.clone())


def test_sparse_gae_discounts_each_elapsed_20ms_including_held_pairs():
    args = inputs(5)
    args["reward"][0] = torch.arange(1, 11)
    args["value"][0] = torch.tensor([1., 1000., 3000., 4., 5000.])
    args["active"][0] = torch.tensor([True, False, False, True, False])
    args["bootstrap"][0, -1] = 6.
    g, lam = .8, .6
    result = ppo.gae(**args, gamma=g, trace_lambda=lam)
    a3 = 15+g*19+g**2*6-4
    a0 = 3+g*7+g**2*11+g**3*4-1+(g*lam)**3*a3
    assert result.elapsed.tolist() == [[3, 0, 0, 2, 0]]
    assert result.advantages[0].tolist() == pytest.approx([a0, 0., 0., a3, 0.])
    assert result.returns[0].tolist() == pytest.approx([a0+1., 0., 0., a3+4., 0.])


@pytest.mark.parametrize("flag,expected", [("terminated", 3.), ("truncated", 3.+.99*7)])
def test_terminal_clears_bootstrap_and_truncation_uses_pre_reset_observation(flag, expected):
    args = inputs(3)
    args["reward"][0] = torch.tensor([1., 2., 300., 400., 500., 600.])
    args[flag][0, 1] = True
    args["bootstrap"][0, 0] = 7.
    result = ppo.gae(**args)
    assert result.advantages[0, 0].item() == pytest.approx(expected)
    assert result.elapsed[0, 0] == 1
    assert result.advantages[0, 1] > 700.


def test_nondecision_boundary_cuts_the_trace_and_accepts_single_final_tick():
    args = inputs(4)
    args["active"][0, 1:] = False
    args["valid"][0, 3:] = False
    args["truncated"][0, 2] = True
    args["bootstrap"][0, 1] = 3.
    args["reward"][0, :3] = torch.tensor([2., 3., 5.])
    result = ppo.gae(**args)
    assert result.elapsed[0, 0].item() == 2
    assert result.returns[0, 0].item() == pytest.approx(5.+.99*5.+.99**2*3.)
    args["truncated"].zero_()
    with pytest.raises(ValueError, match="partial"):
        ppo.gae(**args)


@pytest.mark.parametrize("error", ["both", "interleave", "invalid_active", "invalid_reward", "nonfinite",
                                   "bad_clock", "leaky_value", "bad_gamma"])
def test_gae_refuses_malformed_inputs(error):
    args = inputs(4)
    if error == "both":
        args["truncated"][0, 1] = args["terminated"][0, 1] = True
    elif error == "interleave":
        args["valid"][0, 3] = False
    elif error == "invalid_active":
        args["valid"][0, -2:] = False
    elif error == "invalid_reward":
        args["valid"][0, -2:] = args["active"][0, -1] = False
        args["reward"][0, -1] = 2.
    elif error == "nonfinite":
        args["bootstrap"][0, 2] = float("inf")
    elif error == "bad_clock":
        args["reward"] = torch.zeros(1, 5)
    elif error == "leaky_value":
        args["value"].requires_grad_(True)
    else:
        args["gamma"] = 1.2
    with pytest.raises(ValueError):
        ppo.gae(**args)


@pytest.fixture
def window():
    # Empty heads, deterministic synthetic inputs, no environment or training data.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        policy = student.Student(approved=np.ones(9, bool)).double()
    features = torch.zeros(1, student.WINDOW, student.INPUTS, dtype=torch.float64)
    features[0, :, 0] = torch.linspace(-1., 1., 64)
    mask = torch.zeros(1, 64, 9, dtype=torch.bool)
    mask[0, 0, 1] = True  # preparation decision, never scored
    mask[0, 16, 0] = True
    mask[0, 20, 6:8] = True  # prepared swing vetoed by the controller
    mask[0, 28, 8] = True
    with torch.no_grad():
        old = policy(features, mask, first_tick=0)
    executed = mask.clone()
    executed[0, 20] = False
    ids = torch.full((1, 64, 2), -1, dtype=torch.long)
    ids[0, 20, 0] = 7
    ids[0, 28, 1] = 12
    latent, sampled = student.draw(old, .2, torch.Generator().manual_seed(12))
    reward = torch.zeros_like(old.value)
    reward[0, 16:18] = 1.
    reward[0, 28:30] = -.5
    valid = torch.ones_like(old.value, dtype=torch.bool)
    terminated = torch.zeros_like(valid)
    terminated[0, -1] = True
    roll = ppo.Rollout(source="on_policy", behavior_id=14, first_tick=0, features=features,
                       behavior=old, latent=latent, sampled=sampled, executed=executed, event_ids=ids,
                       sigma=.2, reward=reward, valid=valid, terminated=terminated,
                       truncated=torch.zeros_like(valid), bootstrap=torch.zeros(1, 32, dtype=torch.float64))
    return policy, roll


def loss(policy, rollout, **kwargs):
    options = dict(behavior_id=14, pass_index=0, progress=0.)
    return ppo.clipped_loss(policy, rollout, **dict(options, **kwargs))


def test_burn_in_rebuilds_memory_and_no_gradient_crosses_its_boundary(window):
    policy, roll = window
    replay = ppo._recurrent(policy, roll)
    torch.testing.assert_close(replay.value, roll.behavior.value[:, 16:])
    torch.testing.assert_close(replay.hidden, roll.behavior.hidden)
    result = loss(policy, roll)
    assert result.decisions == result.consumed_channels == 2
    assert result.targets.elapsed[0, 8].item() == 6
    assert result.targets.elapsed[0, 14].item() == 18
    assert result.targets.elapsed.sum() == 24
    assert result.kl == 0. and result.clip_fraction == 0.
    assert result.entropy == pytest.approx(.5*math.log(2.*math.pi*math.e*.2**2))
    assert result.actor.detach().item() == pytest.approx(-result.targets.advantages.sum().item()/2.)
    assert not result.targets.advantages.requires_grad
    # Detached history still changes the reconstructed hidden state.
    changed = roll.features.clone()
    changed[:, :16, 0] = 8.
    other = ppo._recurrent(policy, replace(roll, features=changed))
    assert not torch.equal(other.value[:, 0], replay.value[:, 0])
    with torch.no_grad():
        no_burn = policy(roll.features[:, 16:], roll.behavior.decision[:, 16:], first_tick=16)
    assert not torch.equal(no_burn.value[:, 0], replay.value[:, 0])


def test_clipping_has_correct_sign_and_uses_unsquashed_density(window):
    policy, roll = window
    # Tiny mean shifts, chosen tails. Both likelihood ratios cross opposite
    # clipping thresholds while the exact KL stays below the guard.
    with torch.no_grad():
        policy.actor.bias[0] = .02
        policy.actor.bias[8] = -.02
    latent = roll.latent.clone()
    latent[0, 16, 0] = 1.1
    latent[0, 28, 8] = 1.1  # physically clamps to 1
    altered = replace(roll, latent=latent, sampled=student.transform(latent, roll.behavior.decision))
    result = loss(policy, altered)
    assert result.total is not None and result.clip_fraction == 1.
    assert result.kl.item() == pytest.approx(.005)
    pos, neg = result.targets.advantages[0, [8, 14]].tolist()
    assert pos > 0 and neg < 0
    assert result.actor.item() == pytest.approx(-(.5*1.15*pos + .5*.85*neg))
    # Unclipped, adverse directions must retain their actual likelihood ratios.
    with torch.no_grad():
        policy.actor.bias[0] = -.02
        policy.actor.bias[8] = .02
    opposite = loss(policy, altered)
    assert opposite.actor.item() == pytest.approx(-.5*(math.exp(-.555)*pos + math.exp(.545)*neg))


def test_no_credit_for_unconsumed_swing_or_preparation_and_no_mutation(window):
    policy, roll = window
    baseline = loss(policy, roll)
    with torch.no_grad():
        policy.actor.bias[6:8] = 50.
        policy.actor.bias[1] = -20.
    latent = roll.latent.clone()
    latent[0, 20, 6:8] = 100.
    latent[0, 0, 1] = -100.
    changed = roll.reward.clone()
    changed[:, :16] = 100.
    altered = replace(roll, reward=changed, latent=latent,
                      sampled=student.transform(latent, roll.behavior.decision))
    result = loss(policy, altered)
    torch.testing.assert_close(result.total, baseline.total)
    assert result.kl == 0.
    before = {k: p.clone() for k, p in policy.state_dict().items()}
    gradients, norm = ppo.checked_gradients(result, policy.parameters())
    assert norm > .5
    magnitude = torch.cat([g.flatten() for g in gradients]).norm()
    assert magnitude.item() == pytest.approx(.5)
    actor_bias = gradients[list(dict(policy.named_parameters())).index("actor.bias")]
    assert not actor_bias[[1, 6, 7]].any()
    assert all(p.grad is None for p in policy.parameters())
    assert all(torch.equal(v, policy.state_dict()[key]) for key, v in before.items())


def test_kl_veto_and_nonfinite_gradient_are_fail_closed(window):
    policy, rollout = window
    with torch.no_grad():
        policy.actor.bias[0] = .5
    veto = loss(policy, rollout)
    assert veto.kl > ppo.TARGET_KL and veto.total is None
    with pytest.raises(ValueError, match="KL"):
        ppo.checked_gradients(veto, policy.parameters())
    with torch.no_grad():
        policy.actor.bias.zero_()
    # A finite auxiliary scalar can still have an infinite derivative.
    unsafe = loss(policy, rollout, bc_loss=policy.actor.bias[0].sqrt())
    with pytest.raises(ValueError, match="gradient"):
        ppo.checked_gradients(unsafe, policy.parameters())


def test_bc_schedule_is_separate_from_on_policy_gae(window):
    policy, rollout = window
    base = loss(policy, rollout)
    aux = policy.critic.bias.sum().square()+1.
    for progress, weight in ((0., .10), (.5, .06), (1., .02)):
        result = loss(policy, rollout, bc_loss=aux, progress=progress)
        assert result.bc_coefficient == pytest.approx(weight)
        torch.testing.assert_close(result.total, base.total+weight*aux)
        torch.testing.assert_close(result.targets.advantages, base.targets.advantages)
    with pytest.raises(ValueError, match="auxiliary"):
        loss(policy, rollout, bc_loss=torch.tensor(float("nan"), dtype=torch.float64))


@pytest.mark.parametrize("reason", ["archive", "stale", "passes", "reset", "odd", "unauthorized",
                                    "vetoed", "unmatched", "sample", "repeated", "disabled"])
def test_rollout_contract_rejects_inconsistent_ownership_and_masks(window, reason):
    policy, r = window
    args = {}
    if reason == "archive":
        r = replace(r, source="teacher")
    elif reason == "stale":
        args["behavior_id"] = 15
    elif reason == "passes":
        args["pass_index"] = 4
    elif reason == "reset":
        r.truncated[0, 25] = True
    elif reason == "odd":
        r.behavior.decision[0, 17, 1] = True
    elif reason == "unauthorized":
        r.executed[0, 18, 0] = True
    elif reason == "vetoed":
        r.executed.zero_()
    elif reason == "unmatched":
        r.event_ids[0, 20, 0] = -1
    elif reason == "sample":
        r.sampled[0, 16, 0] += .2
    elif reason == "repeated":
        r.behavior.decision[0, 30, 8] = True
        r.event_ids[0, 30, 1] = 12
    else:
        policy.approved[0] = False
    with pytest.raises(ValueError):
        loss(policy, r, **args)
