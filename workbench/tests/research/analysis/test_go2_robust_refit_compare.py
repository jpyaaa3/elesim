import numpy as np
import pytest

from workbench.research.analysis.go2_robust_refit_compare import response


def packet():
    blank = {key: np.zeros(1) for key in ("stand","arm0","history0","mu","servo_gain")}
    return dict(**blank, rows=np.zeros((7,59)),write=np.zeros((6,19)),rl_clock=np.zeros((6,4)),
                robust_feedback=np.zeros((6,52)),robust_targets=np.zeros((6,50)),
                rl_sensors=np.zeros((6,26)),robust_phase=np.array(["walk"]*4+["decel"]*2),
                robust_policy_raw=np.zeros((6,12)),fault=np.array(""))


def changed():
    z = packet()
    z["robust_policy_raw"][4:,0] = .001
    z["robust_targets"][4:,[2,14,38]] = .001
    z["write"][4:,7] = .02
    z["rows"][5:,10] = 5.
    return z


def test_braking_change_only():
    d = response(packet(),changed(),4)
    assert d["first_write"] == 4 and d["first_response"] == 5 and d["phase"]=="decel"


def test_same_braking_without_learning_credit():
    d = response(packet(),packet(),4)
    assert d["first_write"] is None and not d["load_changed"]


@pytest.mark.parametrize("field", ["rows","write","robust_targets","rl_clock","robust_policy_raw"])
def test_different_walking_is_not_brake_effect(field):
    z = changed()
    z[field][3,0] = 1.
    with pytest.raises(AssertionError):
        response(packet(),z,4)


def test_fixed_target_must_match_on_divergence():
    z = changed()
    z["robust_targets"][4,26] = .1
    with pytest.raises(ValueError):
        response(packet(),z,4)


def test_terminal_update_requires_actual_choice_at_identical_state():
    from workbench.research.analysis.go2_robust_refit_compare import verify_terminal
    old,new=packet(),changed()
    for j,r in enumerate((old,new)):
        r['robust_phase']=np.array(['walk']*4+['settle']*2)
        r['rl_options']=np.array([[4,5,j,.1,1,0,0,.3,.2]])
        r['rl_index']=np.zeros((3,7),dtype=int)
    effect=response(old,new,4)
    verify_terminal(old,new,effect)
    new['rl_options'][0,2]=0
    with pytest.raises(ValueError,match='unchanged action'):
        verify_terminal(old,new,effect)
    new['rl_options'][0,2]=1
    new['rl_options'][0,-1]=.4
    with pytest.raises(AssertionError):
        verify_terminal(old,new,effect)
    new['robust_phase'][4]='decel'
    with pytest.raises(ValueError,match='before settlement'):
        verify_terminal(old,new,effect)


def test_training_and_evaluation_pairs_have_same_seed_and_disjoint_rosters():
    from workbench.research.analysis.go2_robust_refit_compare import GROUPS,PARENT,TRAINING
    assert set(TRAINING)==set(GROUPS)-{"legacy"}
    assert len({j for group in TRAINING for j in GROUPS[group]})==4*len(TRAINING)
    for group,parent in PARENT.items():
        assert TRAINING[group][-1]==TRAINING[parent][-1]
        assert TRAINING[group][:2]!=TRAINING[parent][:2]


def test_prefix_only_counts_actual_target_and_rejects_changed_walk():
    from workbench.research.analysis.go2_robust_refit_prefix import check_change
    x=packet()
    x['rl_options']=np.array([[4.,5.,0.,-.1,1.,0.,0.,.4]])
    y={key:value.copy() for key,value in x.items()}
    y['rl_options'][0,2]=1
    assert check_change(x,y,(5,),4) is None
    y['robust_targets'][5,38]=.001
    assert check_change(x,y,(5,),4)==5
    with pytest.raises(ValueError,match='unexpected decision'):
        check_change(x,y,(3,4),4)
    y['robust_targets'][3,38]=.001
    with pytest.raises(AssertionError):
        check_change(x,y,(5,),4)


def test_joint_target_is_not_automatically_a_motor_effect():
    from workbench.research.analysis.go2_robust_refit_compare import verify_prefix
    x,y=packet(),changed()
    assert verify_prefix(x,y,dict(first_write=None),4)['masked']
    assert verify_prefix(x,y,dict(first_write=5),4)['write_delay']==1
    with pytest.raises(ValueError,match='motor changed before'):
        verify_prefix(x,y,dict(first_write=3),4)
    with pytest.raises(ValueError,match='unexpected first'):
        verify_prefix(x,y,dict(first_write=4),None)
    assert not verify_prefix(x,x,dict(first_write=None),None)['masked']
