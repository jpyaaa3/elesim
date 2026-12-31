"""Tensor-only recurrent PPO equations for the Teacher96 residual student.

No collector, simulator, optimizer, checkpoint loader or parameter updates.
The collector owns behavior snapshot IDs, delivered observations, exposure and
the final pre-reset bootstrap observation. Archived teacher actions enter only
through the separate, already verified student.imitation_loss scalar.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from . import go2_teacher96_student as student

GAMMA = .99
LAMBDA = .95
CLIP = .15
TARGET_KL = .015
GRAD_LIMIT = .5
VALUE_COEF = .5
ENTROPY_COEF = .003
MAX_PASSES = 4


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _check(x, shape, ref, name, *, dtype=None, detached=True):
    _require(isinstance(x, torch.Tensor) and x.shape == shape and x.device == ref.device
             and x.dtype == (ref.dtype if dtype is None else dtype)
             and (not detached or not x.requires_grad) and torch.isfinite(x).all(),
             f"invalid {name} shape, device, dtype, gradient or value")


@dataclass(frozen=True)
class Targets:
    """50 Hz arrays. Inactive rows have zero elapsed time, advantage and target."""
    advantages: torch.Tensor
    returns: torch.Tensor
    elapsed: torch.Tensor


@torch.no_grad()
def gae(reward, value, active, *, valid, terminated, truncated, bootstrap,
        gamma=GAMMA, trace_lambda=LAMBDA):
    """Compute advantages on irregular decision times without losing held rewards.

    reward, valid, terminated and truncated are [batch, 2*N] at 100 Hz,
    beginning on an even tick. value, active and bootstrap are [batch, N] at
    50 Hz. bootstrap is the value just after a truncated pair or an unfinished
    window, before the environment resets. True terminations ignore it. Each
    row is right-padded. A final one-tick interval must explicitly end.
    """
    _require(isinstance(reward, torch.Tensor) and reward.ndim == 2 and reward.numel()
             and reward.shape[1] % 2 == 0 and reward.dtype in (torch.float32, torch.float64)
             and 0. < gamma <= 1. and 0. <= trace_lambda <= 1., "invalid GAE clock or discounts")
    b, n = reward.shape[0], reward.shape[1]//2
    _check(reward, (b, 2*n), reward, "reward")
    for flag, name in ((valid, "valid"), (terminated, "termination"), (truncated, "truncation")):
        _check(flag, reward.shape, reward, name, dtype=torch.bool)
    _check(value, (b, n), reward, "behavior value")
    _check(bootstrap, (b, n), reward, "bootstrap")
    _check(active, (b, n), reward, "decision", dtype=torch.bool)
    done = terminated | truncated
    _require(valid[:, 0].all() and not (valid[:, 1:] & ~valid[:, :-1]).any()
             and not (done & ~valid).any() and not (terminated & truncated).any()
             and not reward[~valid].any() and not (active & ~valid[:, ::2]).any(),
             "invalid padding or overlapping end flags")
    # Never mix a final reward and the first reward of a reset episode.
    _require(torch.equal(done[:, ::2], valid[:, ::2] & ~valid[:, 1::2]),
             "invalid partial 20 ms interval")
    pairs = reward.reshape(b, n, 2).sum(-1)
    terminal = terminated.reshape(b, n, 2).any(-1)
    boundary = done.reshape(b, n, 2).any(-1)
    live = valid[:, ::2]
    boundary[:, :-1] |= ~live[:, 1:]
    boundary[:, -1] = True

    advantages = torch.zeros_like(value)
    elapsed = torch.zeros_like(value, dtype=torch.long)
    zeros = reward.new_zeros(b)
    duration = elapsed.new_zeros(b)
    total = next_value = next_advantage = zeros
    for j in range(n-1, -1, -1):
        cut = boundary[:, j]
        end_value = torch.where(terminal[:, j], zeros, bootstrap[:, j])
        next_value = torch.where(cut, end_value, next_value)
        next_advantage = torch.where(cut, zeros, next_advantage)
        duration = torch.where(cut, 0, duration) + 1
        total = pairs[:, j] + gamma*torch.where(cut, zeros, total)
        # All undispatched 20 ms rewards are folded into the current option.
        # The next TD residual is separated by the same physical duration.
        delta = total + torch.pow(reward.new_tensor(gamma), duration)*next_value - value[:, j]
        adv = delta + torch.pow(reward.new_tensor(gamma*trace_lambda), duration)*next_advantage
        take = active[:, j]
        advantages[:, j] = torch.where(take, adv, zeros)
        elapsed[:, j] = torch.where(take, duration, 0)
        next_value = torch.where(take, value[:, j], next_value)
        next_advantage = torch.where(take, adv, next_advantage)
        duration = torch.where(take, 0, duration)
        total = torch.where(take, zeros, total)
    returns = torch.where(active, value+advantages, 0.)
    _require(torch.isfinite(advantages).all() and torch.isfinite(returns).all(),
             "nonfinite advantages")
    return Targets(advantages, returns, elapsed)


@dataclass(frozen=True)
class Rollout:
    """One batch of contiguous 64-tick windows, one episode per row.

    behavior is the frozen Student output recorded at collection. latent and
    sampled are the two results of student.draw *before* servo projection.
    executed marks eventual consumption on the original decision tick, never
    the later landing tick. event_ids[..., 0/1] denotes a swing/stop opportunity
    and must be -1 when unselected. IDs are not inputs to the network.
    """
    source: str
    behavior_id: int
    first_tick: int
    features: torch.Tensor
    behavior: student.PolicyOutput
    latent: torch.Tensor
    sampled: torch.Tensor
    executed: torch.Tensor
    event_ids: torch.Tensor
    sigma: float
    reward: torch.Tensor
    valid: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    bootstrap: torch.Tensor
    initial_hidden: torch.Tensor | None = None


@dataclass(frozen=True)
class Loss:
    """A KL veto makes total unavailable. Metrics remain available for diagnosis."""
    total: torch.Tensor | None
    actor: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    kl: torch.Tensor
    clip_fraction: torch.Tensor
    bc_coefficient: float
    decisions: int
    consumed_channels: int
    targets: Targets


def _validate(batch, behavior_id, pass_index):
    b = batch
    _require(b.source == "on_policy" and type(behavior_id) is int and behavior_id >= 0
             and type(b.behavior_id) is int and b.behavior_id == behavior_id
             and type(pass_index) is int and 0 <= pass_index < MAX_PASSES,
             "requires the current on-policy collection and a valid PPO pass")
    _require(type(b.first_tick) is int and b.first_tick % 2 == 0 and b.first_tick >= 0
             and isinstance(b.sigma, (int, float)) and not isinstance(b.sigma, bool)
             and math.isfinite(b.sigma) and b.sigma > 0, "invalid clock or exploration")
    x = b.features
    _require(isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[0] > 0
             and x.dtype in (torch.float32, torch.float64), "invalid recurrent input")
    n, t = x.shape[0], student.WINDOW
    _check(x, (n, t, student.INPUTS), x, "features")
    old = b.behavior
    _check(old.value, (n, t), x, "frozen values")
    _check(old.latent, (n, t, 9), x, "frozen means")
    _check(old.decision, (n, t, 9), x, "selection", dtype=torch.bool)
    _check(b.executed, (n, t, 9), x, "consumption", dtype=torch.bool)
    _check(b.latent, (n, t, 9), x, "pre-transform sample")
    _check(b.sampled, (n, t, 9), x, "sampled action")
    _check(b.event_ids, (n, t, 2), x, "event identifiers", dtype=torch.long)
    for mask in (b.valid, b.terminated, b.truncated):
        _check(mask, (n, t), x, "time mask", dtype=torch.bool)
    if b.initial_hidden is not None:
        _check(b.initial_hidden, (1, n, 64), x, "initial memory")
    chosen = old.decision
    _require(not chosen[:, 1::2].any() and not (b.executed & ~chosen).any()
             and not chosen[~b.valid].any(), "unselected, odd or padded action")
    _require(torch.equal(b.sampled, student.transform(b.latent, chosen)),
             "pre-transform draw does not match sampled action")
    _require(not ((b.terminated | b.truncated)[:, :-1] & b.valid[:, 1:]).any(),
             "recurrent window crosses an episode reset")
    opportunities = torch.stack((chosen[..., 6:8].any(-1), chosen[..., 8]), dim=-1)
    ids = b.event_ids
    _require((ids[~opportunities] == -1).all() and (ids[opportunities] >= 0).all(),
             "missing or unselected swing/brake opportunity")
    previous = ids.cummax(dim=1).values[:, :-1]
    _require(not ((ids[:, 1:] <= previous) & opportunities[:, 1:]).any(),
             "repeated swing/brake opportunity")
    _require(b.executed[:, student.BURN_IN:].any(), "no executed decisions after burn-in")


def _recurrent(policy, batch):
    """Rebuild GRU state without propagating loss through the preparation prefix."""
    burn = student.BURN_IN
    x, chosen = batch.features, batch.behavior.decision
    with torch.no_grad():
        seed = policy(x[:, :burn], chosen[:, :burn], first_tick=batch.first_tick,
                      hidden=batch.initial_hidden)
    result = policy(x[:, burn:], chosen[:, burn:], first_tick=batch.first_tick+burn,
                    hidden=seed.hidden)
    _require(torch.equal(seed.decision, chosen[:, :burn])
             and torch.equal(result.decision, chosen[:, burn:]), "changed channel authorization")
    _require(torch.isfinite(result.value).all() and torch.isfinite(result.latent).all()
             and torch.isfinite(result.hidden).all(), "nonfinite student replay")
    return result


def clipped_loss(policy, batch, *, behavior_id, pass_index, progress, bc_loss=None):
    """Clipped PPO for sampled and actually consumed latent coordinates.

    progress is the fraction of the *whole* fine-tuning budget. A separate BC
    window may supply a verified student.imitation_loss. PPO advantages always
    come from this behavior rollout. Fixed sigma gives constant Gaussian entropy
    with respect to the mean and an exact masked Gaussian KL.
    """
    _validate(batch, behavior_id, pass_index)
    _require(isinstance(progress, (int, float)) and not isinstance(progress, bool)
             and 0. <= progress <= 1., "invalid BC schedule")
    if bc_loss is not None:
        _check(bc_loss, (), batch.features, "auxiliary imitation loss", detached=False)
    burn = student.BURN_IN
    old, taken = batch.behavior, batch.executed
    selected = taken.any(dim=-1)[:, ::2].clone()
    selected[:, :burn//2] = False
    targets = gae(batch.reward, old.value[:, ::2], selected, valid=batch.valid,
                  terminated=batch.terminated, truncated=batch.truncated, bootstrap=batch.bootstrap)
    with torch.no_grad():
        previous = student.log_probability(old, batch.latent, batch.sigma, taken)
    new = _recurrent(policy, batch)
    used = taken[:, burn:]
    ticks = used.any(-1)
    current = student.log_probability(new, batch.latent[:, burn:], batch.sigma, used)
    log_ratio = current[ticks] - previous[:, burn:][ticks]
    ratio = log_ratio.exp()
    _require(torch.isfinite(log_ratio).all() and torch.isfinite(ratio).all(), "invalid likelihood ratio")
    advantage = targets.advantages[selected]
    surrogate = torch.minimum(ratio*advantage, ratio.clamp(1.-CLIP, 1.+CLIP)*advantage)
    actor = -surrogate.mean()
    value = (new.value[ticks]-targets.returns[selected]).square().mean()
    entropy = used.sum(-1)[ticks].to(actor.dtype).mean() * (.5*math.log(2.*math.pi*math.e)+math.log(batch.sigma))
    with torch.no_grad():
        difference = (new.latent-old.latent[:, burn:])/batch.sigma
        kl = .5*torch.where(used, difference.square(), 0.).sum(-1)[ticks].mean()
        fraction = (abs(ratio-1.) > CLIP).to(actor.dtype).mean()
    coefficient = .10 - .08*progress if bc_loss is not None else 0.
    total = actor + VALUE_COEF*value - ENTROPY_COEF*entropy
    if bc_loss is not None:
        total = total + coefficient*bc_loss
    _require(torch.isfinite(total) and torch.isfinite(kl), "nonfinite PPO objective")
    return Loss(None if kl > TARGET_KL else total, actor, value, entropy, kl, fraction,
                coefficient, int(ticks.sum()), int(used.sum()), targets)


def checked_gradients(loss, parameters):
    """Return finite, globally norm-bounded gradients. Does not mutate .grad or weights."""
    _require(loss.total is not None and loss.kl <= TARGET_KL, "target KL exceeded")
    params = tuple(parameters)
    _require(params and len({id(p) for p in params}) == len(params)
             and all(p.requires_grad for p in params), "invalid trainable residual parameters")
    gradients = torch.autograd.grad(loss.total, params)
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in gradients]))
    _require(torch.isfinite(norm), "nonfinite PPO gradient")
    scale = GRAD_LIMIT / norm.clamp_min(GRAD_LIMIT)
    return tuple(g*scale for g in gradients), norm
