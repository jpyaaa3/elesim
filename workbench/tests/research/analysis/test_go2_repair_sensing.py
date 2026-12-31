"""Synthetic checks for independent arm and force verification."""
import numpy as np
import pytest

from workbench.research.analysis.go2_repair_sensing import arm_metrics, force_effect


def arm_sample(delay):
    names = ['j_plate_housing','j_housing_wedge','j_wedge_node0',
             *[f'j_node{i}_node{i+1}' for i in range(9)],
             'j_gripper_base_claw_left','j_gripper_base_claw_right']
    obs = np.zeros((5,94))
    t = np.arange(80.)
    arm = np.zeros((80,3,14))
    arm[:,0,1] = t
    arm[:,2,0] = 72.
    arm[:,2,3] = 4.2
    arm[:,2,12] = 128.
    ticks = np.arange(0,81,20)
    obs[:,-3] = np.maximum(ticks-delay-1,0)
    return dict(arm_joint_names=np.array(names),arm_log=arm,rows=np.zeros((81,59)),
                draw_tick=ticks,draw_obs=obs,arm0=np.zeros(14),arm_dq0=np.zeros(12),
                arm_measured=np.zeros((80,12)))


@pytest.mark.parametrize('delay',[0,1,2])
def test_physical_arm_velocity_and_units(delay):
    z=arm_sample(delay)
    case=dict(release_arm_servo=True,correction={},delay=delay)
    result=arm_metrics(z,case)
    assert result['arm_moving_observations']==4
    assert result['arm_hinges_generalized_nm']==4.2
    assert result['arm_slide_generalized_n']==72.
    assert result['arm_claws_generalized_n']==128.
    z['draw_obs'][:,-4:]=0.
    with pytest.raises(AssertionError):
        arm_metrics(z,case)


def test_force_pairs_require_same_unperturbed_motion_and_first_action():
    ctrl=dict(rows=np.zeros((111,59)),write=np.zeros((110,19)),domain_force=np.empty((0,4)))
    for k in ('arm0','stand','mu','history0','servo_gain','domain_gyro_noise'):
        ctrl[k]=np.zeros(1)
    test={k:v.copy() for k,v in ctrl.items()}
    test['domain_force']=np.c_[np.arange(100,110),np.zeros(10),np.full(10,-4.),np.zeros(10)]
    test['rows'][101,15]=-.002
    result=force_effect(ctrl,test)
    assert result['first_step_projected_m_s']==.002
    assert result['requested_impulse_ns']==pytest.approx(.4)
    assert result['response_in_requested_direction']
    test['write'][100,5]=1
    with pytest.raises(AssertionError):
        force_effect(ctrl,test)
