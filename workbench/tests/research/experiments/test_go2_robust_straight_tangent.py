from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_straight_tangent as tangent
from workbench.research.experiments.go2_robust_straight_tangent_trials import tangent as plan


def test_only_an_outward_tangent_is_reduced():
    jac = np.repeat(np.eye(3)[None],4,axis=0)
    tau = np.array([10., -2., 3., 6.] + [0.]*4 + [-14.]*4)
    travel = np.array([[.009,0.], [.009,0.], [0.,0.], [.009,0.]])
    loads = np.array([55.,60.,70.,4.])
    request, report = tangent.proposal(jac,tau,travel,np.zeros((4,2)),loads)
    assert request[0] == pytest.approx(-6.)
    assert np.count_nonzero(request) == 1
    assert report[0,9] > 9.
    assert report[1,9] == 0.
    assert report[3,10] > 0.


def test_scaling_never_rotates_the_applied_leg_torque():
    raw = np.arange(1.,13.)
    ceiling = np.full(12,15.)
    ceiling[[0,10]] = [.25,0.]
    result = tangent.scale_leg(raw,ceiling)
    np.testing.assert_allclose((result/raw).reshape(3,4), np.tile([.25,1.,0.,1.],(3,1)))
    assert (abs(result)<=ceiling).all()


def test_signed_arms_only_act_on_real_continuous_support():
    sample = SimpleNamespace(q=np.array([[0.]*4+[.8]*4+[-1.8]*4]), dq=np.zeros((1,12)),
                             rot=Rotation.identity(1), feet=np.zeros((1,4,3)),
                             loads=np.array([[70.,30.,0.,17.]]))
    gait = SimpleNamespace(policy=SimpleNamespace(bounds=np.array([[-3.]*12,[3.]*12]),kp=50.,kd=.79),
                           ref={'kp':np.full(12,90.),'kd':np.full(12,6.)})
    controls = [tangent.Tangent(g,sample) for g in (0,1,-1)]
    jac = tangent.leg_jacobians(sample.q[0])
    tau = np.einsum('fij,i->fj',jac,[16.,0.,-20.]).ravel()
    for t in range(7):
        if t==2:
            sample.feet[0,:,0] += .007
            sample.loads[0,2] = 20.
        if t==3:
            sample.loads[0,0] = 1.
        position = t>=3
        base = sample.q[0,tangent.LEG]+tau/90. if position else tau
        zero, plus, minus = [ctl.command(t,sample,gait,base,position) for ctl in controls]
        assert zero is base
        np.testing.assert_allclose(plus+minus, 2.*base, atol=1.e-12)
        if t<2:
            assert plus is base
        if t==2:
            assert np.max(abs(plus[:3]-base[:3])) > 1.e-6
            np.testing.assert_array_equal(plus[6:9], base[6:9])
        if t>=3:
            np.testing.assert_array_equal(plus[:3], base[:3])
    records = controls[1].export()
    assert records['r_tan_leg'].shape == (7,4,13)
    delta = records['r_tan_axis'][:,8]
    assert np.max(abs(delta[2:]-delta[:-2])) <= .01
    assert np.max(abs(delta)) <= .04


def test_cached_contact_vectors_include_multiple_contacts_and_both_signs():
    raw = dict(valid_mask=np.array([[1,1,0,1]],dtype=bool),
               link_a=np.array([1,9,4,2]), link_b=np.array([9,1,9,9]),
               force_a=np.array([[1.,2.,8.], [-2.,1.,-4.],[1.,2.,6.],[1.,4.,9.]]))
    observer = tangent._ReadContacts(SimpleNamespace(get_contacts=lambda **kw: raw))
    assert observer.get_contacts(with_entity=object(),is_padded=True) is raw
    result = tangent.pad_measurement(observer.raw,[1,2,3,4])
    np.testing.assert_array_equal(result[0],[2, -1.,3.,4., 3.,1.,12.])
    np.testing.assert_array_equal(result[1],[1, 1.,4.,9., 1.,4.,9.])
    np.testing.assert_array_equal(result[2:],0.)


def test_signed_tangent_has_six_unmodified_controls():
    source = [dict(key=k,name=f'full-R-RFixed-{k}-{i:03d}',path='RFixed',n=222,boot=True,
                   r_home=True,repair_home=True,r_research_arm=False,r_research_samples=False,
                   r_receive_mm=40.,source=i%2 + 1,wait=i)
              for k,count in [('W',160),('S',5)] for i in range(count)]
    generated = plan(source)
    assert len(generated) == len({d['name'] for d in generated}) == 18
    assert sum(d['r_robust_tangent']==0 for d in generated) == 6
    assert sum(d['name'].endswith('W-041') for d in generated)==3
    for d in generated:
        before = next(entry for entry in source if d['name'].endswith(entry['name']))
        assert d==dict(before,name=d['name'],r_robust_tangent=d['r_robust_tangent'])
