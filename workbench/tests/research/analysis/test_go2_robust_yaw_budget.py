from dataclasses import dataclass
from types import SimpleNamespace as NS
import numpy as np
import pytest

from elesim_sim.robot.go2.locomotion.command import Go2Command, Go2CommandShaper
from workbench.research.analysis.go2_robust_yaw_budget import budget, ramp
from workbench.research.experiments.go2_robust_handover_yaw import forecast


@dataclass(frozen=True)
class Packet:
    desired_rpy: np.ndarray
    rpy: np.ndarray
    desired_angular_velocity_body: np.ndarray


def scene(now, target):
    shape = Go2CommandShaper(current=Go2Command(vx=.8,yaw_rate=now),
                             target=Go2Command(vx=.8,yaw_rate=target))
    c = NS(_command_shaper=shape,_cmd=shape.current,_solver=NS(horizon=12,dt=.02),
           _contact_gait=NS(blocked=False),_brake_step=None,_settling=False,_walking_recovery=False)
    return c, Packet(np.array([0.,0.,1.+.12*now]),np.array([0.,0.,1.]),np.array([0.,0.,now]))


@pytest.mark.parametrize('now,target,angle,rate',[(0.,.8,.0216,.36),(.2,0.,.02/3.,0.),
                                                  (-.7,0.,-.0624,-.34),(0.,-.8,-.0216,-.36)])
def test_forecast(now,target,angle,rate):
    c,p=scene(now,target)
    history=[]
    q=forecast(c,p,5,history)
    np.testing.assert_allclose(history,[[5,now,target,.12,3.,angle,rate]],atol=1.e-12)
    np.testing.assert_allclose(q.desired_rpy,[0,0,1+angle])
    np.testing.assert_allclose(q.desired_angular_velocity_body,[0,0,rate])
    assert c._command_shaper.current.yaw_rate == now and p.desired_angular_velocity_body[2]==now


@pytest.mark.parametrize('gate',['blocked','posture_hold','_walking_recovery','_settling','_brake_step'])
def test_unchanged_on_hold(gate):
    c,p=scene(.7,0.)
    setattr(c if gate.startswith('_') else c._contact_gait,gate,True)
    assert forecast(c,p,0,[]) is p


def test_absolute_budget_before_switch_and_signed_loss():
    a=dict(v=np.zeros((50,3)),u=np.zeros((50,3)),owner=np.r_[np.ones(10),np.full(40,2)],
           change=np.arange(50)==10)
    a['v'][:6,2]=[.8,-.8]*3
    r=budget(a,0,50)
    assert r['exhausted_by_mppi'] and r['first_excess_end']==6
    a['owner']=3-a['owner']
    a['u'][:,2]=-.8
    a['v'][10:,2]=ramp(-.8,40)
    r=budget(a,0,50)
    assert r['reference_ramp_pp']==pytest.approx(25.675)
    assert r['post_reference_gap_pp']==pytest.approx(0.)


def test_replay_rejects_unshaped_angle_or_wrong_owner():
    from workbench.research.analysis.go2_robust_yaw_replay import check_trace
    c,p=scene(.2,0.)
    history=[]
    forecast(c,p,5,history)
    a=dict(k=6,owner=np.ones(6),u=np.zeros((6,3)),yaw_preview=np.array(history))
    np.testing.assert_array_equal(check_trace(a),[5])
    a['owner'][5]=2
    with pytest.raises(AssertionError):
        check_trace(a)
    a['owner'][5]=1
    a['yaw_preview'][0,5]=.12*.2
    with pytest.raises(AssertionError):
        check_trace(a)
