"""D100 initialization tests use CPU only. Real archived weights are optional."""
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments.hug_diameter import warm
from workbench.research.experiments.hug_pipeline.policy import NumpyPolicy


STAGES = (Path(__file__).resolve().parents[4] / 'evidence/generated'
          / 'hug-linear200-d100-fixed-20261113-v1/stages')
TARGETS = [[-98.5, -133.5], [-44.5, -147.5], [-23.5, -137.5]]
COLS = [8, 9, 16]


def _archive(index):
    identity = list(warm.ARCHIVE)[index]
    source = STAGES / identity / 'train/attempt-001/training/policy.npz'
    if not source.exists():
        pytest.skip('D100 evidence is absent on this host')
    q = TARGETS[index]
    case = dict(case_id=f'train-{index}', split='train', q_deg=q, diameter_mm=150.,
                goal_command=[0., -np.pi / 2, *np.deg2rad(np.array(q) / 5).tolist()])
    return source, case


def test_unpinned_input_rejected_before_deserializing(tmp_path):
    path = tmp_path / 'policy.npz'
    path.write_bytes(b'unknown')
    with pytest.raises(ValueError, match='SHA-256'):
        warm.recentered(path, {})


def test_goal_units():
    case = dict(q_deg=TARGETS[0], diameter_mm=150.)
    np.testing.assert_allclose(warm._constants(case), [*np.deg2rad(TARGETS[0]), .15])
    with pytest.raises(ValueError, match='goal_command'):
        warm._constants(dict(case, goal_command=[0., 0., *np.deg2rad(TARGETS[0])]))
    with pytest.raises(ValueError, match='diameter'):
        warm._constants(dict(case, diameter_mm=np.nan))


@pytest.mark.parametrize('index', range(3))
def test_archived_actor_matches_original_constants(index):
    path, case = _archive(index)
    original = NumpyPolicy(path)
    actor, report = warm.recentered(path, case)
    assert report['source_policy_sha256'] == warm.ARCHIVE[original.metadata['case_id']]
    assert report['target_case_sha256'] == warm.canonical(case)
    assert report['resume'] is False
    assert 'simulation_context' not in actor.metadata
    assert report['numpy_probe']['naive_max_abs_error'] > 1.
    json.dumps(report, allow_nan=False)
    np.testing.assert_array_equal(actor.std, original.std)
    np.testing.assert_array_equal(np.delete(actor.mean, COLS), np.delete(original.mean, COLS))
    np.testing.assert_array_equal(actor.layers[0][0][:, COLS], 0.)
    np.testing.assert_allclose(actor.mean[COLS], [*np.deg2rad(case['q_deg']), .15])
    # Realistic statement about the actor function only. No assertion about
    # which physical configurations an observation might correspond to.
    obs = np.random.default_rng(99).normal(size=(39, 21)).astype(np.float32)
    obs = original.mean + original.std * obs
    expected = original(obs)
    obs[:, COLS] = actor.mean[COLS]
    np.testing.assert_allclose(actor(obs), expected, atol=1e-5)


def _fresh_actor():
    torch = pytest.importorskip('torch')
    pytest.importorskip('rsl_rl')
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    obs = TensorDict({'policy': torch.zeros(1, 21)}, batch_size=[1])
    return MLPModel(obs, {'actor': ['policy']}, 'actor', 4,
                    hidden_dims=(256, 128, 64), activation='elu', obs_normalization=True,
                    distribution_cfg=dict(class_name='rsl_rl.modules.GaussianDistribution',
                                          init_std=.5, std_type='scalar', learn_std=True))


@pytest.mark.parametrize('std', [None, [.25, .5, .5, .5]])
def test_cpu_rsl_actor_update_and_export(tmp_path, std):
    path, case = _archive(0)
    actor = _fresh_actor()
    import torch
    from tensordict import TensorDict
    from workbench.research.experiments.hug_pipeline.policy import export_policy

    expected, _ = warm.recentered(path, case)
    ids = [id(param) for param in actor.parameters()]
    with pytest.raises(ValueError, match='action_std'):
        warm.initialize_actor(actor, path, case, action_std=[0., .5, .5, .5])
    with pytest.raises(ValueError, match='training case'):
        warm.initialize_actor(actor, path, dict(case, split='test'))
    with pytest.raises(ValueError, match='prior_count'):
        warm.initialize_actor(actor, path, case, prior_count=0)
    report = warm.initialize_actor(actor, path, case, action_std=std)
    assert ids == [id(param) for param in actor.parameters()]
    assert report['action_std'] == (std or [.5] * 4)
    assert actor.distribution.std_param.requires_grad
    norm = actor.obs_normalizer
    assert norm.count.item() == warm.PRIOR_COUNT
    np.testing.assert_allclose(norm._var.numpy()[0], expected.std ** 2)
    obs = np.tile(expected.mean + expected.std, (512, 1))
    batch = TensorDict({'policy': torch.from_numpy(obs)}, batch_size=[len(obs)])
    np.testing.assert_allclose(actor(batch).detach().numpy(), expected(obs), atol=1e-5)
    actor.update_normalization(batch)
    rate = len(obs) / (warm.PRIOR_COUNT + len(obs))
    assert norm.count.item() == warm.PRIOR_COUNT + len(obs)
    np.testing.assert_allclose(norm._mean.numpy()[0], expected.mean + rate * expected.std, atol=1e-6)
    np.testing.assert_allclose(norm._var.numpy()[0], expected.std ** 2 * (1 - rate ** 2), atol=1e-6)
    with pytest.raises(ValueError, match='fresh'):
        warm.initialize_actor(actor, path, case)
    export_policy(actor, tmp_path / 'tested.npz', dict(initialization=report))
    reloaded = NumpyPolicy(tmp_path / 'tested.npz')
    np.testing.assert_allclose(reloaded(obs), actor(batch).detach().numpy(), atol=1e-5)
