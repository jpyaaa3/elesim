"""Physical history and limiter contracts for the optional reversal response."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def fixture(monkeypatch):
    payload = Path(__file__).resolve().parents[4]/'payload'/'runtime'
    monkeypatch.syspath_prepend(str(payload/'docker'/'sim'/'app'))
    monkeypatch.syspath_prepend(str(payload/'common'/'protocol'))
    torch = pytest.importorskip('torch')
    from elesim_sim.robot.go2.home_gait.controller import ROOT
    from elesim_sim.robot.go2.home_gait import diagonal, equations
    from workbench.research.experiments.go2_reverse_pivot import ReversePivotResponse
    torch.set_num_threads(1)
    actor = torch.jit.load(str(ROOT/'diagonal_cts.pt'),map_location='cpu').eval()

    def make(variant):
        gait = SimpleNamespace(frames=np.zeros((1,5,45),np.float32),action=np.zeros((1,12)),
                               diagonal_actor=actor)
        response = ReversePivotResponse(dict(variable=True,reverse_pivot=variant),False)
        return gait,response
    return make,diagonal.predict,equations


def sample(heading,rate,stand):
    return SimpleNamespace(rpy=np.array([[0.,0.,heading]]),omega=np.array([[0.,0.,rate]]),
                           rot=Rotation.from_euler('z',[-heading]),
                           q=stand[None].copy(),dq=np.zeros((1,12)),world_velocity=np.zeros((1,3)))


@pytest.mark.parametrize('variant',['history','rate'])
def test_symmetric_turn_changes_joint_targets_only_after_reversal(fixture,variant):
    make,predict,eq = fixture
    systems = [make(variant),make(variant)]
    headings = 3.1
    previous = np.zeros((2,12))
    seen = False
    for k in range(66):
        target = .8 if k<15 else -.8 if k<57 else 0.
        headings += .02*.82*target
        for j,(gait,response) in enumerate(systems):
            sign = [1.,-1.][j]
            angle = np.arctan2(np.sin(sign*headings),np.cos(sign*headings))
            s = sample(angle,sign*target*.82,eq.STAND_Q)
            u = np.array([0.,0.,sign*target])
            delivered = u.copy()
            response.reflected = u[2]<0
            predict(gait,s,u[None],response.reflected)
            frames,action = gait.frames.copy(),gait.action.copy()
            delta = response.step(s,gait,u,np.zeros(12))
            np.testing.assert_array_equal(u,delivered)
            np.testing.assert_array_equal(gait.frames,frames)
            np.testing.assert_allclose(gait.action-action,4.*delta[None,eq.LEG_ORDER],atol=5.e-7)
            assert abs(delta).max()<=.04+1e-12
            assert abs(delta-previous[j]).max()<=.01+1e-12
            if k<15 or k>=61:
                np.testing.assert_array_equal(delta,np.zeros(12))
            elif abs(delta).max()>1.e-5:
                seen = True
            previous[j] = delta
        left,right = previous[:,eq.LEG_ORDER]
        np.testing.assert_allclose(eq.mirror(left),right,atol=5.e-6)
    assert seen


def test_no_latched_reversal_after_translation_or_zero(fixture):
    make,_,eq = fixture
    gait,response = make('rate')
    s = sample(3.,.6,eq.STAND_Q)
    for req in ([0.,0.,.8],[.8,0.,-.8],[0.,0.,-.8],[0.,0.,0.],[0.,0.,.8]):
        response.step(s,gait,np.array(req),np.zeros(12))
        assert not response.reversed
    with pytest.raises(ValueError,match='unregistered'):
        make('override')


@pytest.mark.parametrize('direction',[-1.,1.])
def test_rate_probe_respects_the_yaw_seam_and_unwinds(fixture,direction):
    make,_,eq = fixture
    _,response = make('rate')
    heading = direction*3.09
    for k in range(50):
        speed = .62 if k<17 else 1.08
        heading += direction*speed*.02
        angle = np.arctan2(np.sin(heading),np.cos(heading))
        amount = response.rate_probe(sample(angle,speed*direction,eq.STAND_Q),direction*.8)
        assert 0.<=amount<=4.
        if k==15:
            assert amount>3.
    assert amount<.001


def test_limiter_replay_includes_odd_switch_and_zero_release():
    from workbench.research.analysis.go2_reverse_pivot import corrections,reversal
    case = dict(path='D2',key='Q',switch=[[219,[0.,0.,-.8]]],n=419)
    k,n,sign = reversal(case)
    assert (k,n,sign)==(219,419,-1)
    count = 216
    stride = np.zeros((count,21))
    stride[:,0] = np.arange(count)*2
    log = np.zeros((count,28))
    log[110:210,4] = .1
    log[110:113,16] = [.01,.02,.03]
    log[113:210,16] = .04
    log[210:213,16] = [.03,.02,.01]
    stride[:,1:13] = log[:,16:28]
    data = dict(stride_trace=stride,response_log=log)
    np.testing.assert_array_equal(corrections(data,k,n,case),stride[:,1:13])
    for tick,value in [(109,.01),(110,.02),(145,.041),(210,0.)]:
        saved = log[tick,16]
        log[tick,16] = stride[tick,1] = value
        with pytest.raises(ValueError,match='limiter'):
            corrections(data,k,n,case)
        log[tick,16] = stride[tick,1] = saved
    with pytest.raises(ValueError,match='opposite'):
        reversal(dict(case,switch=[[219,[0.,0.,-.82]]]))
