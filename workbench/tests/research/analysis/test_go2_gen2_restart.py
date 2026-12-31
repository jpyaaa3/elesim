import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_restart import dispatch_metrics
from workbench.research.experiments.go2_compound_trial import resume_before_placement
from workbench.research.experiments.go2_gen2_landing import can_retarget


def test_retarget_requires_clearance_and_two_unloaded_samples():
    displacement=np.array([.06,-.02,0.])
    assert can_retarget(0.,5.,.006,displacement)
    for previous,current,gap in [(None,0.,.015),(6.,0.,.010),(0.,5.01,.010),(0.,0.,.005)]:
        assert not can_retarget(previous,current,gap,displacement)
    assert not can_retarget(0.,0.,.020,np.array([.05,.05,.09]))


def test_resume_has_no_authority_over_placement_or_expired_commands():
    move=[-.8,0,-.8]
    for k in range(38,150):
        assert resume_before_placement("resume",39,None,k,move)==(40<=k<=62 and k%2==0)
        assert not resume_before_placement("repeat",39,None,k,move)
        assert not resume_before_placement("resume",39,40,k,move)
        assert not resume_before_placement("resume",39,None,k,[0,0,0])
    assert not resume_before_placement("resume",40,None,64,move)


def test_cts_ramp_is_not_fresh_input():
    u=np.zeros((10,3))
    u[:2,0]=.8
    u[4:6,2]=.8
    u[7:,1]=-.35
    trace=np.column_stack((np.arange(10),[-1,-1,0,1,2,3,4,5,-1,-1],[1,0]*5,u))
    trace[2:8,3:]=[.1,0,0]
    result=dispatch_metrics(u,trace,np.ones(3))
    assert result["missed"]==1 and result["blocked"]==3
    assert [seg["first"] for seg in result["segments"]]==[0,None,8]
    trace[8,3]=.2
    with pytest.raises(AssertionError):
        dispatch_metrics(u,trace,np.ones(3))


def test_glide_requires_consecutive_quiet_rotation_and_four_feet():
    from workbench.research.experiments.go2_gen2_landing import ResidualSpeed
    brake=ResidualSpeed()
    def read(speed=.06,gyro=0.,load=30.,phase="hold"):
        return brake.observe(phase,[load,40.,50.,60.],np.array([speed,0.,.17]),np.array([gyro,0.,0.]))
    assert read(phase="settle") is None
    assert read() is None
    assert read(gyro=.1) is None
    assert read() is None
    assert read(load=5.) is None
    assert read() is None
    assert read(-.06) is None
    kind,rate=read(-.045)
    assert kind==1
    np.testing.assert_allclose(rate,[-.015,0.,0.])
    assert read(load=4.) is None
    assert all(read() is None for _ in range(25))


def test_glide_has_no_vertical_force_and_fades_before_16_ticks():
    from workbench.research.experiments.go2_gen2_landing import ResidualSpeed
    brake=ResidualSpeed()
    def read(v):
        return brake.observe("hold",np.full(4,30.),np.array([.05,v,.06]),np.zeros(3))
    assert read(.04) is None
    rates=np.array([read(.01)[1] for _ in range(16)])
    assert rates[0,1]==0 and not rates[:,2].any()
    assert rates[0,0]==.05 and not rates[-1].any() and np.all(np.diff(rates[:,0])<=0.)
    assert read(.01) is None
