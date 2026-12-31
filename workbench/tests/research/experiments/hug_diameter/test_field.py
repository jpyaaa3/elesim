"""Exercise the demonstration, feedback and PPO boundaries without Genesis."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.hug_c.control import advance_command
from workbench.research.experiments.hug_diameter import demonstrations, field, field_ppo
from workbench.research.experiments.hug_diameter.geometry import MANIFEST
from workbench.research.experiments.hug_pipeline import learning


HOME = np.asarray(MANIFEST['home'])
GOAL = np.array([0., -np.pi / 2, *np.deg2rad(np.array([-98.5, -133.5]) / 5)])
VIA = (GOAL + HOME) / 2 + [0., .12, .01, .05]
STEP = np.asarray(MANIFEST['max_step']) * 10
SETTINGS = dict(action_ticks=10, action_delta_linear_m=STEP[0], action_delta_roll_rad=STEP[1],
                action_delta_bend_total_rad=5 * STEP[2], linear_min_m=MANIFEST['lower'][0],
                linear_max_m=MANIFEST['upper'][0], roll_min_rad=MANIFEST['lower'][1],
                roll_max_rad=MANIFEST['upper'][1], bend_per_node_rad=MANIFEST['upper'][2])


@pytest.fixture(scope='module')
def reverse():
    # A synthetic reverse path bends at a known waypoint before stopping at Home.
    return np.vstack((np.linspace(GOAL, VIA, 341), np.linspace(VIA, HOME, 341)[1:],
                      np.tile(HOME, (35, 1))))


@pytest.fixture(scope='module')
def demo(reverse):
    return demonstrations.teaching_motion(reverse, -71., -155., 28, 4)


@pytest.fixture(scope='module')
def actor(demo):
    return field.fit(demo, SETTINGS)


def test_demonstration_preserves_reverse_approach_goal_and_preload(demo):
    np.testing.assert_allclose(demo[[0, 340, 680]], [HOME, VIA, GOAL], atol=1e-14)
    np.testing.assert_allclose(demo[680:721, 1], GOAL[1])
    assert demo[720, 2] > GOAL[2] and demo[720, 3] < GOAL[3]
    assert demo[721, 1] > demo[720, 1]
    finish = [0., 0., *np.deg2rad(np.array([-71., -155.]) / 5)]
    np.testing.assert_allclose(demo[1000:], np.tile(finish, (1001, 1)))


@pytest.mark.parametrize('hold', [3, 4, 200])
def test_rejects_short_plateau_or_stationary_teacher(hold):
    path = np.vstack((np.linspace(HOME, GOAL, 2001 - 10 * hold), np.tile(GOAL, (10 * hold, 1))))
    if hold == 200:
        path[:] = HOME
    with pytest.raises(ValueError, match='terminal plateau'):
        field.fit(path, SETTINGS)


def test_five_action_terminal_plateau_is_sufficient():
    path = np.vstack((np.linspace(HOME, GOAL, 1951), np.tile(GOAL, (50, 1))))
    field.fit(path, SETTINGS)


def test_ppo_loader_rejects_test_split_failed_lift_and_modified_command(tmp_path, monkeypatch, reverse, demo):
    # Replace the expensive physical study loader with an admitted synthetic teacher.
    case = dict(split='train', case_id='A', xy_mm=[-134., 152.])
    study = dict(shared_context={'fixture': {'model_sha256': 'model'}}, d100_physics=True, diameter_mm=150.)
    plan = dict(case=case, pool_ticks=list(range(32)), shared_context=study['shared_context'],
                reference_path_sha256='reverse', settings=SETTINGS)
    monkeypatch.setattr(field_ppo, 'load_study', lambda root: study)
    monkeypatch.setattr(learning, 'load', lambda directory: (plan, {'command': reverse}))
    (tmp_path / 'selection.json').write_text(json.dumps({'cases': [case]}))
    (tmp_path / 'plan.json').write_text(json.dumps(study))
    stage = dict(result={'accepted': True}, status='complete', output=str(tmp_path), artifacts={})
    manifest = dict(plan_sha256=field_ppo.sha(tmp_path / 'plan.json'),
                    stages={'A/' + key: stage for key in ('reverse', 'ppo-plan', 'check')})
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))

    def load(split='train', passed=True, commands=demo):
        data, report = tmp_path / 'demo.npz', tmp_path / 'results.json'
        np.savez(data, commands=[commands], xy_mm=[case['xy_mm']])
        identity = dict(input_sha256=field_ppo.sha(data), diameter_mm=150.)
        row = dict(case, split=split, finish_q=[-71., -155.], preload=4, duration=28,
                   lane=0, initial_pose_sha256='reverse')
        data.with_suffix('.json').write_text(json.dumps(dict(identity, rows=[row])))
        result = dict(index=0, success=passed, grasp=True, hold_s=5. if passed else 0.,
                      reason='success' if passed else 'dropped', would_abort=False, body_stop_tick=-1,
                      xy_mm=case['xy_mm'], measured_xy_mm=case['xy_mm'], diameter_mm=150.)
        replay = dict(identity, schema='hug-diameter-replay-v1', free=False, urdf_sha256='model',
                      policy_sha256='policy', settings={'hold_duration_s': 5}, dt_s=.01, substeps=4,
                      genesis_version='test', height_m=1.1, mass_kg=.3, rows=[result])
        report.write_text(json.dumps(replay))
        return field_ppo.load_inputs(tmp_path, 0, data, report)

    assert load()[3]['demo']['split'] == 'train'
    with pytest.raises(ValueError, match='successful demonstration'):
        load(split='test')
    with pytest.raises(ValueError, match='successful demonstration'):
        load(passed=False)
    modified = demo.copy()
    modified[230, 3] += 1e-5
    with pytest.raises(ValueError, match='Teaching motion was changed'):
        load(commands=modified)


def observed(commands):
    obs = np.zeros((len(commands), 21))
    obs[:, :4] = obs[:, 4:8] = commands * field.SCALE
    return obs


def test_export_and_permuted_centres_do_not_require_episode_history(actor, demo, tmp_path):
    path = tmp_path / 'actor.npz'
    actor.save(path, {'split': 'train'})
    restored = field.Field.load(path)
    assert restored.metadata == {'split': 'train'}
    obs = observed(demo[::10])
    expected = actor(obs)
    # Goal, object and clock observations must have no effect on the actor.
    rng = np.random.default_rng(117)
    obs[:, 8:] = rng.normal(size=obs[:, 8:].shape)
    np.testing.assert_array_equal(restored(obs), expected)
    order = rng.permutation(len(obs))
    centres = rng.permutation(len(actor.centres))
    restored.centres = restored.centres[centres]
    restored.w[:len(centres)] = restored.w[centres]
    np.testing.assert_allclose(restored(obs[order]), expected[order], atol=1e-12)
    assert not np.allclose(expected[0], expected[68])


def test_joint_feedback_and_command_integration(actor, demo):
    w = actor.w.copy()
    w[-4:] = np.eye(4)
    feedback = field.Field(actor.rate, actor.centres, actor.width, w)
    starts = demo[[0, 340, 680]]
    obs = observed(starts)
    mean = feedback(obs)
    perturbed = obs.copy()
    perturbed[:, :4] += .2 * field.SCALE * actor.rate
    np.testing.assert_allclose(feedback(perturbed) - mean, .2, atol=1e-12)
    rollout = field.rollout(feedback, starts, SETTINGS)
    np.testing.assert_allclose(rollout[:, 1], advance_command(starts, mean, SETTINGS))
    # The learned action at Home is an approximation to a demonstration.
    assert not np.allclose(rollout[0], demo[::10])


def test_reset_schedule_includes_all_bins_then_nominal_home():
    *banks, last = field_ppo.GATES
    assert [i for group in banks for i in group] == list(range(32))
    assert last == (-1,)


def test_cpu_ppo_includes_terminal_action_and_ignores_later_frames(actor):
    torch = pytest.importorskip('torch')

    class Cohort:
        num_envs, device, max_episode_length = 32, 'cpu', 3
        s = {'reward_gamma': .995}

        def __init__(self, perturb):
            self.perturb = perturb
            self.step_number = 0
            self.early = torch.arange(self.num_envs) < 16
            self.resets = []
            self.hold = SimpleNamespace(count=torch.zeros(self.num_envs))

        def set_mode(self, name, k):
            self.mode = (name, k)

        def reset(self, ids):
            self.resets.append((self.mode, ids.tolist()))

        def get_observations(self):
            row = observed([HOME, VIA, GOAL, GOAL])[self.step_number]
            obs = torch.tensor(row, dtype=torch.float32).repeat(self.num_envs, 1)
            if self.step_number and self.perturb:
                obs[self.early] += .5
            return {'policy': obs}

        def step(self, action):
            self.step_number += 1
            done = self.early if self.step_number == 1 else ~self.early & (self.step_number == 3)
            self.success = self.early & done
            self.episode_wrong = ~self.early & done
            self.fault = self.early & (self.step_number > 1)
            reward = torch.arange(self.num_envs).float() / 32
            if self.perturb:
                reward[self.fault] = -10000.
            return self.get_observations(), reward, done, {}

    def train(perturb):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(299)
            opt = field_ppo.Optimizer(actor, 'cpu')
            cohort = Cohort(perturb)
            obs = cohort.get_observations()['policy']
            pred = (opt.features(obs) @ opt.w).detach().numpy()
            np.testing.assert_allclose(pred, actor(obs.numpy()), atol=1e-5)
            result = field_ppo.learn(cohort, opt, (31, -1))
            assert cohort.resets == [(('fixed', 31), list(range(16))),
                                     (('nominal-home', 0), list(range(16, 32)))]
            assert result['active_samples'] == 16 + 16 * 3
            assert result['by_bin'] == [1., 0.]
            assert (result['fault'], result['wrong']) == (0, 16)
            assert result['optimizer_steps'] > 0 and result['weight_delta_from_bc'] > 0
            assert torch.all((opt.w.detach() != opt.initial).any(dim=0))
            return opt.export().w

    np.testing.assert_array_equal(train(False), train(True))
