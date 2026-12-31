from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_straight_landing as module
from workbench.research.experiments.go2_robust_straight_landing_trials import landing


def test_pair_projection_respects_loaded_foot_and_split_between_flyers():
    candidate = np.array([[.08, 0.], [0., 0.], [0., 0.], [-.08, 0.]])
    visible = np.array([1., 0., 0., 1.])
    one = np.array([True, True, True, False])
    shift, priority = module.pair_projection(candidate, one, visible)
    assert shift[0, 0] == pytest.approx(-.14)
    assert priority[0] == pytest.approx(.14)
    assert not shift[1:].any()
    both = np.ones(4, dtype=bool)
    pair, _ = module.pair_projection(candidate+[7., 2.], both, visible)
    np.testing.assert_allclose(pair[:, 0], [-.07, 0., 0., .07])
    assert not module.pair_projection(candidate*.1, both, visible)[0].any()


def test_reflected_pair_and_ik_are_reflected_commands():
    # Two equally bad pairs must stay symmetric even on a tie.
    centers = np.array([[.07, 0.], [0., .04], [0., -.04], [.02, .01]])
    free = np.array([True, True, True, False])
    mirror = np.array([1, 0, 3, 2])
    dq = np.array([[.2,-.1,.2,-.2], [.8,.9,.8,.9], [-1.8,-1.9,-1.7,-1.6]])
    shift, _ = module.pair_projection(centers, free, np.ones(4))
    other, _ = module.pair_projection(centers[mirror]*[1.,-1.], free[mirror], np.ones(4))
    np.testing.assert_allclose(shift[mirror]*[1.,-1.], other, atol=1.e-12)
    q_mirror = dq[:, mirror] * np.array([[-1.],[1.],[1.]])
    delta = module.swing_ik(dq.ravel(), Rotation.identity(), shift)
    mirrored = module.swing_ik(q_mirror.ravel(), Rotation.identity(), other)
    np.testing.assert_allclose(mirrored.reshape(3,4),
                               delta.reshape(3,4)[:,mirror]*[[-1.],[1.],[1.]], atol=1.e-12)


def setup():
    feet = np.array([[.2,.19,-.28],[.2,-.19,-.28],[-.26,.19,-.28],[-.26,-.19,-.28]])
    ref = dict(feet=feet, rpy=np.zeros(3), kp=np.full(12, 90.), kd=np.full(12, 6.))
    sample = SimpleNamespace(q=np.array([[0.]*4+[.9]*4+[-1.8]*4]),
                             dq=np.zeros((1,12)), pos=np.array([[0.,0.,.3]]),
                             feet=(feet+[0.,0.,.30])[None], loads=np.full((1,4), 50.),
                             rot=Rotation.identity(1), world_velocity=np.array([[.8,0.,0.]]))
    return sample, SimpleNamespace(ref=ref,policy=SimpleNamespace(bounds=np.array([[-3.]*12,[3.]*12])))


@pytest.mark.parametrize('sign',[1,-1])
def test_receive_uses_current_free_legs_and_withdraws_on_odd_tick(sign):
    s, gait = setup()
    s.world_velocity *= sign
    controls = [module.Landing(g, 0., s, gait.ref) for g in (1,-1,0)]
    native = s.q[0, module.LEG].copy()
    for i in range(44):
        if i == 40:
            s.loads[0,[0,3]] = 0.
            s.feet[0,[0,3],2] += .015
            s.feet[0,[0,3],0] += sign*np.array([.426,.348])
            s.pos[0,0] = .35*sign
            s.world_velocity *= .1
        if i == 43:
            s.loads[0,[0,3]] = 1.01
        plus, minus, zero = [x.command(i, s, gait, native, True) for x in controls]
        assert zero is native
        np.testing.assert_allclose(plus+minus, 2.*native, atol=1.e-13)
        if i == 42:
            assert np.max(abs(plus-native)) > 1.e-4
            assert np.max(abs(plus-native)) <= .01
            np.testing.assert_array_equal(plus[3:9],native[3:9])
        if i < 40 or i == 43:
            assert plus is minus is native
    info = controls[0].export()
    assert info['r_touch_leg'].shape == (44,4,8)
    assert info['r_touch_tick'].shape == (44,9)
    change = info['r_touch_axis'][:,5]
    assert abs(change[2:]-change[:-2]).max() < .01


def test_landings_are_separate_physics_with_identical_starts_and_no_stance_probe():
    source = [dict(key=k, name=f'full-R-RFixed-{k}-{i:03d}', path='RFixed', n=220, boot=True,
                   r_home=True, repair_home=True, r_research_arm=False, r_research_samples=False,
                   r_receive_mm=40., source=i%2+1, wait=i)
              for k, count in [('W',160), ('S',5)] for i in range(count)]
    plan = landing(source)
    assert len(plan) == len({p['name'] for p in plan}) == 15
    for p in plan:
        assert 'r_robust_straight' not in p
        assert p['r_robust_landing'] in (1,-1,0)
        base = next(x for x in source if p['name'].endswith(x['name']))
        assert p == dict(base, name=p['name'], r_robust_landing=p['r_robust_landing'])
