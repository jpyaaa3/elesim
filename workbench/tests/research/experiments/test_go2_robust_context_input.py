"""Pure worker specification checks with hand-built fixtures and no condition draw."""
from copy import deepcopy

import pytest

from workbench.research.analysis import go2_robust_acceptance_registry as registry
from workbench.research.experiments import go2_robust_inventory as inventory
from workbench.research.experiments.go2_compound_trial import registration
from workbench.research.experiments.go2_repair_evaluation import controller
from workbench.research.experiments.go2_robust_routes import fixed_support


def _spec(item, role):
    files = {'weights/model.npz': 'a'*64}
    policy = dict(checkpoint='weights/model.npz', files=list(files),
                  id=registry.policy_id(files, list(files)))
    freeze = dict(files=files, policies={role: policy})
    return inventory.context_input(item, role, freeze, 'b'*64, '/trial/plans/frozen.npz')


def test_selection_same_support_and_actorless_reference():
    roles = ['off', *registry.branches(dict(seeds=[10, 20], teacher=False))]
    c = dict(split='select', key='AQ', pose='capture', group='X', domain='X1', n=365,
             noise_seed=321, delay=2, mu=.99, order=list(reversed(roles)))
    item = inventory._item('select-test', 'select', c, roles)
    assert [r for _, r in inventory.execution_order([item])] == c['order']
    off = _spec(item, 'off')
    zero = inventory.zero_reference(off)
    assert zero == dict({k:v for k,v in off.items() if k not in ('ablate', 'evidence')},
                        name='select-test--zero', robust=dict(mode='zero'))
    for role in roles:
        case, tags = registration(_spec(item, role), 'c'*64, '')
        assert tags['role'] == role and tags['policy_sha256'] == case['robust']['sha256']
        assert case.pop('ablate', None) == ('off' if role == 'off' else None)
        assert case == dict(zero, name='select-test--'+role, robust=off['robust'])
    assert item['condition'] == c and 'ablate' in off
    for change in (dict(robust={}), dict(ablate='off_land'), dict(boot=False)):
        with pytest.raises(ValueError):
            registration(dict(off, **change), 'c'*64, '')


def test_registered_control_versus_original_d2_and_comparators():
    c = dict(group='F', key='SE', n=350, tail=220, boot=True, name='old')
    old = controller(c, 'D2')
    item = inventory._item('previous', 'C_old', old, inventory.GROUP_ROLES['F'])
    learned = _spec(item, 'candidate')
    assert {k:v for k,v in learned.items() if k not in ('robust', 'evidence')} == dict(
        fixed_support(old), name='previous--candidate')
    assert inventory.trial_input(item, 'D2') == dict(old, name='previous--D2')
    for role in ('CTS', 'D0', 'MPPI', 'D2'):
        assert 'guarded_landing' not in inventory.trial_input(item, role)
        with pytest.raises(ValueError):
            _spec(item, role)


def test_all_external_masks_use_same_d2_braking_configuration():
    c = dict(suite='E2', group='2', key='DE', dynamic=True, pose='home', n=350,
             physical={'leg_gain': [.95, 1., .95, 1.]})
    item = inventory._item('mock', 'E2', c, ['candidate', 'off', 'D2', *registry.PHASES])
    active = _spec(item, 'candidate')
    for mask in ('off', *registry.PHASES):
        other = _spec(item, mask)
        assert other == dict(active, name='mock--'+mask, ablate=mask,
                             evidence=dict(active['evidence'], role=mask))
    assert active['release_arm_servo'] and active['joint_response']['reverse_pivot'] == 'history'
    assert 'guarded_landing' not in inventory.trial_input(item, 'D2')


def test_dedicated_paths_stay_separate_and_transfer_uses_command_edges():
    c = dict(key='WQ', group='transfer', n=410, edges=[210, 310])
    item = inventory._item('g', 'G', c, ['candidate', 'hybrid'])
    out = _spec(item, 'candidate')
    assert out['switch'] == [[210, [.8, 0., 0.]], [310, [.8, 0., .8]]]
    assert out['command_history'] and out['guarded_landing'] and out['mirror_slow']
    for split, group in [('G', 'pivot_new'), ('G', 'auto'), ('D', 'manual_new')]:
        separate = deepcopy(item)
        separate.update(split=split, group=group)
        with pytest.raises(ValueError):
            _spec(separate, 'candidate')
    with pytest.raises(ValueError):
        _spec(item, 'hybrid')
