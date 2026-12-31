from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.experiments.go2_robust_front_arc import FrontArc, LoadedFinish, outward, bump
from workbench.research.analysis.go2_robust_front_arc import compare


def test_mirror_and_yaw_invariant_outward():
    for leg in (0,1):
        for yaw in (-2.,0.,1.):
            lift=np.array([.12,.06,0.])
            target=lift+np.array([-np.sin(yaw),np.cos(yaw),0.])*(1-2*leg)*.14
            assert outward(leg,lift,target,yaw)==pytest.approx(.14)
            assert outward(leg,target,lift,yaw)==pytest.approx(-.14)


def test_no_endpoint_change_and_bounded_arc():
    for ticks in (10,12):
        assert bump(.1,5,ticks)==0
        assert bump(.15,0,ticks)==bump(.15,ticks,ticks)==bump(.15,ticks+1,ticks)==0
        assert bump(.19,ticks//2,ticks)==pytest.approx(.008)
        assert bump(.125,ticks//2,ticks)==pytest.approx(.004)


def test_recontact_cannot_rearm_and_anchor_keeps_landing_pending():
    ref=dict(kp=np.ones(12),kd=np.ones(12),joints=np.zeros(12),
             feet=np.array([[.2,.15,-.28],[.2,-.15,-.28],[-.2,.15,-.28],[-.2,-.15,-.28]]))
    obj=FrontArc(ref,np.zeros(12),'both')
    obj.level=np.zeros(3)
    obj.lift=np.zeros(3)
    obj.leg=0
    obj.anchors=np.zeros((4,3))
    obj.targets=ref['feet']
    with patch.object(LoadedFinish,'_place',return_value=None):
        for k,load in enumerate([30,20,0,0,40,0,0,0,0,0,0,0]):
            obj.step=k
            obj._place(SimpleNamespace(loads=np.full((1,4),load)))
            assert obj.arc==(k<4)
            assert bool(obj.anchors.any())==(k==11)
            assert not obj.done and obj.leg==0 and not obj.bearing


def test_check_next_physical_effect():
    a={k:np.zeros((5,50)) for k in ('robust_feedback','write','robust_targets',
                                     'arm_target','domain_gyro_noise','rl_clock','rows')}
    a['write'][:,1]=1
    b={k:x.copy() for k,x in a.items()}
    compare(a,b,None)
    b['write'][2,5]=.1
    b['robust_targets'][2,26:]=.1
    b['rows'][3,2]=.1
    effect=dict(tick=2,delta=np.full(12,.1))
    compare(a,b,effect)
    b['rows'][2,2]=.1
    with pytest.raises(ValueError):
        compare(a,b,effect)
