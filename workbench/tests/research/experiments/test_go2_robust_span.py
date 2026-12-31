import numpy as np
import pytest

from workbench.research.analysis.go2_robust_span import first_front, spacing, summary


def example():
    ref=dict(feet=np.array([[.2,.15,-.28],[.2,-.15,-.28],[-.2,.15,-.28],[-.2,-.15,-.28]]),
             rpy=np.zeros(3),body=np.array([0.,0.,.3]),joints=np.zeros(12),
             kp=np.full(12,90.),kd=np.full(12,6.))
    rows=np.zeros((221,59))
    rows[:,3]=.3
    rows[:,10:14]=50.
    rows[:,44:56]=ref['feet'].flatten()
    phases=np.full(220,'transfer',dtype='U12')
    phases[26]='place_FR'
    phases[32:44]='place_FL'
    phases[45:60]='place_FR'
    phases[60:]='hold'
    rows[34:40,10]=0.
    rows[40:,45]-=.025
    rows[44:,45]+=.003
    z=dict(rows=rows,robust_phase=phases,rl_clock=np.tile(np.arange(220)[:,None],(1,4)),
           robust_feedback=np.zeros((220,52)),write=np.zeros((220,2)))
    z['write'][24:,1]=1
    return z,ref


def test_touchdown_separate_from_placement_end():
    z,ref=example()
    d=first_front(z,0,ref)
    assert (d['start'],d['return_tick'],d['end'])==(32,40,44)
    assert d['return_mm']==pytest.approx(25)
    assert d['end_mm']==pytest.approx(22)
    z['rows'][:,10]=55
    assert first_front(z,0,ref)['return_tick'] is None


def test_ignore_veto_and_keep_incomplete_separate():
    z,ref=example()
    d=spacing(z['rows'],z['robust_phase'],ref)
    assert d['finish']==60 and d['end_mm']==pytest.approx(-22)
    assert summary([dict(span=d,deadline={'footprint_mm':11.})])['narrow_width']==1
    assert spacing(z['rows'][:56],z['robust_phase'][:55],ref) is None
    assert summary([dict(span=None)])['incomplete_or_late']==1


def test_sensor_gate_needs_fresh_unloaded_samples_and_clearance():
    from workbench.research.analysis.go2_robust_span import flight_observation
    z,_=example()
    f,c=z['robust_feedback'],z['rl_clock']
    f[32:34,12]=40.
    f[35:37,42]=.005
    c[35,1]=34
    assert flight_observation(f,c,0,32,44)==36
    assert flight_observation(f,c,1,32,44) is None
