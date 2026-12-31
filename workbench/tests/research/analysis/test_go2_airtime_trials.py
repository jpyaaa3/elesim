"""Independent limits and prefix checks for non-intrusive rear-toe descent."""
import numpy as np
import pytest

from workbench.research.analysis.go2_airtime_trials import (
    differences, log_check, run_length, support,
)


def example(last=73):
    ticks = np.arange(21,min(73,last))
    log = np.zeros((len(ticks),15))
    log[:,0] = ticks
    log[:,1] = 2
    if len(ticks) > 3:
        log[1:4,2] = 1
        log[1:4,5] = [.005,.01,.005]
    return log


def test_recorded_age_stride_and_cutoff():
    d = log_check(example(),220)
    assert d['first_active']==22 and d['last_active']==24 and d['active_ticks']==3
    assert d['peak_rad']==.01 and d['slew_rad']==.005
    assert log_check(example(62),62)==d
    assert log_check(example(21),21)['first_active'] is None
    with pytest.raises(ValueError):
        log_check(example(62),220)


@pytest.mark.parametrize('i,j,v', [(0,0,22),(2,1,0),(2,2,0),(2,5,.01001),
                                  (2,5,np.nan),(2,4,.001),(2,5,.042)])
def test_corrupt_or_unsafe_trace(i,j,v):
    log = example()
    log[i,j] = v
    with pytest.raises(ValueError):
        log_check(log,220)


def test_trajectory_ends_or_returns_to_zero():
    log = example()
    log[-2:,2] = 1
    log[-2:,5] = [.005,.010]
    with pytest.raises(ValueError):
        log_check(log,220)
    assert log_check(log,73)['last_active']==72


def test_air_and_stand_are_separate_clocks():
    rows = np.zeros((100,59))
    rows[:90,10:14] = 10.
    rows[85:90,10:14] = .30
    rows[72:82,9] = 1
    d = support(rows,10)
    assert d['max_air_ms']==100 and d['max_all_below_1N_ms']==150
    assert d['first_air']==80 and d['first_stand']==62 and d['revoked']==72
    assert d['stand_tail_ticks']==0
    assert run_length([True,False,True,True])==2 and run_length([])==0


def archives():
    a={k:np.zeros(1) for k in ('arm0','stand','history0','r_heading','r_ref_body',
          'r_ref_feet','r_ref_joints','r_ref_rpy','r_base_table','r_brake_signature',
          'r_distances','mu','prep','boundary')}
    a.update(rows=np.zeros((55,59)),write=np.zeros((54,19)))
    return a,{k:v.copy() for k,v in a.items()}


def test_first_changed_write_is_causal_and_noop_compares_complete_run():
    a,b=archives()
    assert differences(a,b,10,None)['no_intervention']
    b['rows'][41:,10]=10.
    b['write'][40:,7]=.01
    details=differences(a,b,10,30)
    assert details['different_rows']==31 and details['different_write']==30
    assert not details['identical']
    with pytest.raises(ValueError):
        differences(a,b,10,None)
    for key,t in [('rows',40),('write',39)]:
        b[key][t,0]=1.e-12
        with pytest.raises(ValueError):
            differences(a,b,10,30)
        b[key][t,0]=0.
    b['arm0'][0]=1.
    with pytest.raises(ValueError):
        differences(a,b,10,30)
