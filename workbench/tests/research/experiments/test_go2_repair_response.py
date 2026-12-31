from types import SimpleNamespace

import numpy as np

from workbench.research.experiments.go2_repair_response import JointResponse, horizontal, thrust
from workbench.research.experiments.go2_repair_registry import make
from workbench.research.experiments.go2_compound_matrix import KEYS, transitions, variable, reversals
from workbench.research.experiments.go2_compound_regression import MODES


def test_registered_sets_have_distinct_measurements():
    rows=[dict(key=k,path='RHome',group='R',name='R-'+k) for k in MODES]
    rows.extend(dict(key=k,path='D0',group='boot',name='boot-D0-'+k) for k in KEYS)
    for group,events in [('T',transitions),('flip',reversals),('V',variable)]:
        rows.extend(dict(r,group=group) for r in events('D0'))
    for domain in ('H1','H2','H3','H4','P1','P2','P3','P4','P5','P6','X1','X2'):
        rows.extend(dict(key=k,path='D0',group=domain[0],domain=domain,name=domain+'-D0-'+k,
                         seed=1,noise_seed=2,mu=1.) for k in KEYS)
    novel=make(rows)
    assert len(novel['conditions'])==150
    assert len({(c['key'],c['mu'],c['n']) for c in novel['conditions'] if c['group']=='F'})==40
    assert all(c['switch'][0][0]%2==1 for c in novel['conditions'] if c['group']=='T')


def sample():
    return SimpleNamespace(world_velocity=np.array([[-.21,0.,0.]]),rpy=np.array([[0.,0.,np.pi/2]]),
                           loads=np.array([[0.,80.,60.,0.]]),q=np.array([[0.]*4+[.8]*4+[-1.6]*4]))


def test_thrust_supported_and_sign():
    s=sample()
    np.testing.assert_allclose(horizontal(s),[0.,.21],atol=1e-9)
    result=thrust(s,4.).reshape(3,4)
    assert (result[:,[0,3]]==0).all()
    assert (result[0,[1,2]]<0).all()
    np.testing.assert_allclose(thrust(s,-4.),-result.ravel())
    s.loads[:]=0
    assert not thrust(s,100.).any()


def test_braking_release_and_joint_limits():
    s=sample()
    gait=SimpleNamespace(action=np.zeros((1,12)))
    controller=JointResponse(dict(force=20.),False)
    prev=np.zeros(12)
    for v in [.35]*10+[0.]*6:
        new=controller.step(s,gait,[0,v,0],np.zeros(12))
        assert abs(new).max()<=.04 and abs(new-prev).max()<=.010000001
        prev=new
    assert abs(new).max()<1e-8


def test_derivative_without_mutating_frames():
    # A linear actor maps the current lateral channel to every output.
    actor=SimpleNamespace(student_encoder=lambda x: x[:,:0], actor=lambda x: x[:,7:8].repeat(1,12))
    frames=np.zeros((1,5,45),np.float32)
    frames[:,:,7]=.77
    gait=SimpleNamespace(frames=frames,action=np.full((1,12),.77,np.float32),diagonal_actor=actor)
    controller=JointResponse(dict(response=1.),False)
    before=frames.copy()
    np.testing.assert_allclose(controller.direction(gait,1),.01,atol=1e-7)
    np.testing.assert_array_equal(frames,before)
