"""Seed a fresh single-case PPO actor from the archived D100 deterministic MLP.

Only the actor and its observation statistics were exported. The experiment
must create and validate its own physical reset bank, critic and optimizer.
An imported actor has no verified outcomes in the target environment.
"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from ..hug_pipeline.contracts import canonical
from ..hug_pipeline.policy import ACTIONS, OBSERVATIONS, NumpyPolicy


# Final actor exports in hug-linear200-d100-fixed-20261113-v1. Pin the exact
# bytes independently of the path used to stage an artifact on another host.
ARCHIVE = {
    'c-0eb2a987a2aa202bbd65': 'fd47b009c7a16d11ea7cf9fd7747bd6747867eeef038af76889236c31b690f2a',
    'c-38c46eda13c96c8e5134': 'bcf1da0f64445c74c6b1ec5f823f77be73f81316c8db12a733374894b9bd5069',
    'c-d21a7e45a0721a29777f': '1294c28784a8124a6da2562aa56ec3436fa9ef7b80197aa86b49ecf8ed7c28bd',
}
CONSTANTS = ('goal_q3_total_rad', 'goal_q4_total_rad', 'diameter_m')
_COLS = [OBSERVATIONS.index(name) for name in CONSTANTS]
# Equivalent weight of 128 historical 512-env, 16-step rollouts. This is a
# finite prior, not an inferred number of samples or updates in the archive.
PRIOR_COUNT = 128 * 512 * 16


def _constants(case):
    q = np.asarray(case['q_deg'], dtype=float)
    diameter = float(case['diameter_mm'])
    if (q.shape != (2,) or not np.isfinite(q).all() or np.any(abs(q) > 180)
            or not np.isfinite(diameter) or diameter <= 0):
        raise ValueError('Invalid target angles or diameter')
    goal = np.deg2rad(q) / 5
    if 'goal_command' in case:
        command = np.asarray(case['goal_command'], dtype=float)
        if command.shape != (4,) or not np.allclose(command[2:], goal, rtol=0, atol=1e-7):
            raise ValueError('Target goal_command and q_deg differ')
        goal = command[2:]
    # Match HugEnv.get_observations, which expands per-node float32 commands.
    return np.array([*(goal.astype(np.float32) * 5), diameter / 1000], dtype=np.float32)


def recentered(source_npz, case):
    """Return a standalone NumPy actor and a provenance record for CPU probes.

    For any dynamic inputs, the initial output equals the archived output at
    its own trained constants. The other 18 features retain their learned
    scales. No historical success or simulation context is inherited.
    """
    raw = Path(source_npz).read_bytes()
    digest = sha256(raw).hexdigest()
    if digest not in ARCHIVE.values():
        raise ValueError('Unknown D100 actor SHA-256')
    actor = NumpyPolicy(BytesIO(raw))
    source = actor.metadata
    if (ARCHIVE.get(source['case_id']) != digest or np.any(actor.std[_COLS] != 0)
            or not np.allclose(actor.mean[_COLS], _constants(source), rtol=0, atol=1e-6)):
        raise ValueError('Invalid D100 actor constants')
    target = _constants(case)
    original = actor.mean[_COLS].copy()
    # Probe a deterministic set of points spanning the dynamic observation
    # distribution. These are algebraic checks, never physical evaluations.
    observations = actor.mean + np.random.default_rng(42).standard_normal(
        (64, len(OBSERVATIONS))).astype(np.float32) * actor.std
    expected = actor(observations)
    observations[:, _COLS] = target
    naive = actor(observations)
    actor.mean[_COLS] = target
    # Zeroing the unidentifiable columns also removes small effects from
    # float32 batch reductions when the running means are updated online.
    actor.layers[0][0][:, _COLS] = 0
    error = float(np.max(abs(actor(observations) - expected)))
    if error > 1e-5:
        raise ValueError('D100 actor function changed during transfer')
    record = dict(
        initialization='d100-actor-only-v1', resume=False, scripted_episode_actions=False,
        source_policy_sha256=digest, source_case_id=source['case_id'],
        source_checkpoint_sha256=source['checkpoint_sha256'],
        source_model_sha256=source['simulation_context']['model_sha256'],
        source_code_sha256=source['simulation_context']['code_sha256'],
        target_case_id=case['case_id'],
        target_case_sha256=canonical(case),
        zeroed_inputs=list(CONSTANTS), source_constants=original.tolist(), target_constants=target.tolist(),
        normalized_shift=((target - original) / actor.eps).tolist(),
        numpy_probe=dict(samples=len(expected), seed=42, max_abs_error=error,
                         naive_max_abs_error=float(np.max(abs(naive - expected)))),
    )
    actor.metadata = dict(initialization=record)
    return actor, record


def initialize_actor(actor, source_npz, case, *, prior_count=PRIOR_COUNT, action_std=None):
    """Initialize learner.alg.get_policy() before its first PPO rollout.

    Existing parameters stay attached to the optimizer. By default the fresh
    actor's trainable Gaussian standard deviations are retained. An explicit
    four-vector uses the pipeline action ordering and remains trainable.
    """
    import torch
    from rsl_rl.modules import EmpiricalNormalization, GaussianDistribution

    if case.get('split') != 'train':
        raise ValueError('Warm initialization requires a training case')
    if type(prior_count) is not int or not 0 < prior_count < 2**62:
        raise ValueError('Expected a positive integer normalizer prior_count')
    policy, record = recentered(source_npz, case)
    norm, dist = actor.obs_normalizer, actor.distribution
    if (list(actor.obs_groups) != ['policy'] or not isinstance(norm, EmpiricalNormalization)
            or norm._mean.shape != (1, len(OBSERVATIONS)) or norm.eps != policy.eps
            or norm.until is not None or norm.count.item() != 0):
        raise ValueError('Expected a fresh 21-input empirical actor normalizer')
    if (not isinstance(dist, GaussianDistribution) or dist.std_type != 'scalar'
            or dist.std_param.shape != (len(ACTIONS),) or not dist.std_param.requires_grad):
        raise ValueError('Expected four trainable Gaussian action deviations')
    std = (dist.std_param.detach().cpu().numpy() if action_std is None
           else np.asarray(action_std, dtype=np.float32))
    if (std.shape != (len(ACTIONS),) or not np.isfinite(std).all()
            or np.any(std < dist.std_range[0]) or np.any(std > dist.std_range[1])):
        raise ValueError('Invalid Gaussian action_std')
    modules = list(actor.mlp)
    linear = modules[::2]
    if (len(modules) != 2 * len(policy.layers) - 1
            or any(not isinstance(m, torch.nn.ELU) or m.alpha != 1 for m in modules[1::2])
            or any(not isinstance(m, torch.nn.Linear) or m.bias is None
                   or m.weight.shape != w.shape or m.bias.shape != b.shape
                   for m, (w, b) in zip(linear, policy.layers))):
        raise ValueError('Incompatible actor architecture')
    with torch.no_grad():
        for layer, (w, b) in zip(linear, policy.layers):
            layer.weight.copy_(torch.from_numpy(w))
            layer.bias.copy_(torch.from_numpy(b))
        norm._mean.copy_(torch.from_numpy(policy.mean[None]))
        norm._std.copy_(torch.from_numpy(policy.std[None]))
        # EmpiricalNormalization updates _var directly, then derives _std.
        norm._var.copy_(norm._std.square())
        norm.count.fill_(prior_count)
        if action_std is not None:
            dist.std_param.copy_(torch.from_numpy(std))
    return dict(record, normalizer_prior_count=prior_count, normalizer_eps=policy.eps,
                action_names=list(ACTIONS), action_std=std.tolist(),
                action_std_source='fresh' if action_std is None else 'explicit')
