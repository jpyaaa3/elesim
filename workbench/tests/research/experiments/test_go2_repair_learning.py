from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_repair_reward import command_score, returns, descriptor
from workbench.research.experiments.go2_repair_routes import fixed


def reference():
    r=np.zeros((301,59))
    r[:,0]=np.arange(len(r))
    r[:40,56]=.8
    r[40:80,56]=-.8
    r[1:,1]=np.cumsum(r[:-1,56])*.01
    r[:,10:14]=50.
    r[:,44:56]=np.arange(12)*.012
    r[81:,9]=1.
    return r


def score(rows,fault=False):
    starts=np.arange(0,min(len(rows)-1,80),20)
    return returns(rows,starts,np.zeros((len(starts),3)),80,fault)[0].sum()


def test_speed_and_zeros():
    u=[0.,.35,.8]
    assert command_score([u],u)==1
    assert command_score([0.,0.,0.],u)==pytest.approx(0.)
    assert command_score([0.,.35,0.],u)==pytest.approx(.4)
    assert command_score([0.,.35,-.8],u)==pytest.approx(-.2)
    assert command_score([.3,.35,.8],u)<1
    assert command_score([0,0,.8],[0,0,0])<command_score([0,0,0],[0,0,0])


def test_reversal_release_early_fault_drag():
    good=reference()
    assert score(good)==pytest.approx(14.)
    for factor in (0.,.84,-1.):
        bad=reference()
        bad[:,1]*=factor
        assert score(bad)<score(good)
    slide=reference()
    slide[5,44]+=.03
    slide[6,10]=0.
    assert score(slide)<score(good)
    assert score(good[:37],True)<score(slide)
    short=good.copy()
    short[210,9]=0.
    assert score(short)<0
    assert descriptor(good).shape==(7,)
    with pytest.raises(ValueError):
        score(good[:-1])


def test_direction_uses_current_request():
    assert fixed({'key':'D','cmd':[0.,-.35,0.]})['reflect']
    assert not fixed({'key':'A','cmd':[0.,.35,0.]})['reflect']
    assert fixed({'key':'S','cmd':[-.8,0.,0.]})['event_stop']['power']==4.5


def test_zero_action_checkpoint_and_update(tmp_path):
    torch=pytest.importorskip('torch')
    from workbench.research.experiments.go2_repair_learning import CorrectionPPO,OnlineCorrection,rollout
    from workbench.research.experiments.go2_repair_learning import measured_arm
    torch.set_num_threads(1)
    np.testing.assert_array_equal(measured_arm(np.arange(12),np.arange(12)),[0,1,4,9,0,1,4,9])
    dummy=SimpleNamespace(diagonal_actor=SimpleNamespace(student_encoder=torch.nn.Linear(225,32)),
                          frames=np.zeros((1,5,45),np.float32))
    s=SimpleNamespace(rot=Rotation.identity(1),world_velocity=np.ones((1,3)),loads=np.ones((1,4))*40)
    shape=SimpleNamespace(power=4.5)
    output=SimpleNamespace()
    u=np.array([0.,-.35,0.])
    cfg=fixed(dict(key='D',correction=dict(seed=12)))
    c=OnlineCorrection(cfg)
    c.history.append(np.ones(8))
    c.step(0,s,dummy,u,output,shape)
    np.testing.assert_array_equal(output.adjust,np.zeros(2))
    assert shape.power==4.5
    cfg['correction']['explore']=True
    c=OnlineCorrection(cfg)
    c.history.append(np.ones(8))
    for k in range(0,80,2):
        c.step(k,s,dummy,u if k<40 else -u,output,shape)
    log=c.export()
    assert len(log['draw_obs'])==4
    assert np.max(abs(output.adjust))>0.
    ep,_=rollout(dict(log,rows=reference(),fault=''),80,{})
    report=c.agent.update([ep])
    assert report['max_ratio_error']<1e-4
    path=tmp_path/'saved.pt'
    c.agent.save(path)
    restored=CorrectionPPO.load(path)
    assert restored.version==1
    assert all(torch.equal(x,y) for x,y in zip(c.agent.params,restored.params))
    with pytest.raises(ValueError):
        restored.update([ep])


def test_training_partitions_and_delivery():
    from workbench.research.experiments.go2_repair_training_plan import common, training
    cert={'accepted':True}
    for block in range(1,5):
        cases=list(training(block,cert))
        assert len(cases)==len({c['name'] for c in cases})==32
        assert len({c['mu'] for c in cases})==8
        assert {c['split'] for c in cases}=={'train'}
        for a,b in zip(cases[::2],cases[1::2]):
            assert a['correction']['draw']==b['correction']['draw']
            for field in ('cmd','switch','mu','event_stop','dynamic','push','gain','noise_seed'):
                assert a.get(field)==b.get(field)
        assert all(c['correction']['version']==block-1 for c in cases)
    assert common(2,2,cert)['domain']=='H3'
    assert common(2,3,cert)['domain']=='H4'
    assert fixed(common(3,4,cert))['release_arm_servo']


def test_teacher_rejects_saturated_and_recovery(tmp_path):
    import json
    from workbench.research.experiments.go2_repair_teacher import windows
    path=tmp_path/'teach-synthetic.npz'
    r=np.zeros((421,59))
    r[:,0]=np.arange(len(r))
    r[:200,56]=.8
    r[:,1]=.008*r[:,0]
    r[:,10:14]=40.
    motor=np.zeros((420,36))
    motor[:,24:]=20.
    w=np.zeros((420,19))
    w[:,0]=1
    w[:,5]=np.arange(420)//2
    src=np.zeros((420,7))
    src[:,0]=1
    def run():
        np.savez(path,rows=r,source=src,write=w,motor=motor,fault='',
                 case=json.dumps(dict(path='A',name='teach-synthetic',n=200)),
                 solver_meta=json.dumps(dict(samples=4096,iterations=4,horizon=12,dt=.02)))
        return [k for _,k in windows(path)]
    assert set(run())=={'pass'}
    motor[:,0]=21.
    assert set(run())=={'saturation'}
    r[1,7]=1
    assert run()==['episode_failure']


def test_auxiliary_uses_matching_command_only():
    from workbench.research.experiments.go2_repair_reward import guidance
    assert guidance(reference(),[0,.35,0],{'0.8000,0,0':[0.]*7})==0
    assert guidance(reference(),[.8,0,0],{'0.8000,0,0':[0.]*7})>0
