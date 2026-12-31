"""A synchronized replay must not relax ordinary policy matching."""
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_delay_movie import (
    delay_match, delay_only, direct_scores, sensor_error,
)
from workbench.research.experiments.go2_delay_pairs import opposite


def source():
    return dict(boot=True, split='blind', path='D2', group='X', pose='home',
                domain='X2', key='WQ', name='N-random-X2-D2-WQ', condition='N-random-X2-WQ',
                delay=1, n=362, noise_seed=172, gyro_sigma=.008, mu=.97,
                gain=.99, push=0., event_stop=dict(mode='transfer'))


def stubs():
    c = source()
    samples = c['n']+221
    keys = ('arm0','arm_dq0','arm_joint_names','stand','history0','links','boot','prep',
            'boundary','mu','domain_mass','domain_live_links','servo_gain','arm_target')
    def data(case):
        z = {k:np.zeros(1) for k in keys}
        r = np.zeros((samples,59))
        r[:,0] = np.arange(samples)
        r[:,1] = r[:,0]*.01
        if case['delay']==2:
            r[3:,1] *= 1.01
        noise = np.random.default_rng(c['noise_seed']).normal(0.,c['gyro_sigma'],(samples,3))
        sensed = np.zeros((samples,52))
        sensed[:,0] = r[np.maximum(0,np.arange(samples)-case['delay']),1]
        sensed[:,13:16] = noise
        write = np.zeros((samples-1,19))
        write[2:,7] = case['delay']
        z.update(case=json.dumps(case),rows=r,domain_gyro_noise=noise,domain_sensed=sensed,
                 domain_force=np.empty((0,4)),write=write)
        return z
    return data(c),data(opposite(c))


@pytest.mark.parametrize('patch',[{'mu':.98},{'gain':.98},{'noise_seed':173},
                                  {'n':363},{'delay':1},{'delay':2.0},
                                  {'event_stop':dict(mode='ramp')},{'boot':False}])
def test_only_delay_and_registered_name(patch):
    c = source()
    delay_only(c,opposite(c))
    with pytest.raises(ValueError):
        delay_only(c,dict(opposite(c),**patch))


def test_actual_noise_delivery_and_causal_motor_timing():
    a,b = stubs()
    out = delay_match(a,b)
    assert [out[key] for key in ('first_sensor','first_write','first_state')]==[2,2,3]
    b['write'][1,7]=.03
    with pytest.raises(ValueError):
        delay_match(a,b)


@pytest.mark.parametrize('field',['arm0','arm_target','mu','domain_mass','domain_gyro_noise',
                                  'servo_gain','history0','domain_sensed','rows'])
def test_reject_other_inputs_or_invalid_stream(field):
    a,b = stubs()
    b[field].flat[0]+=1
    with pytest.raises(ValueError):
        delay_match(a,b)


def test_different_delay_must_be_observed_as_such():
    a,b = stubs()
    with pytest.raises(ValueError):
        sensor_error(a['rows'],a['domain_sensed'],a['domain_gyro_noise'],opposite(source()))


def test_reentry_remains_failure_even_after_last_second_recovers():
    n=358
    rows = np.zeros((n+221,59))
    yaw = np.arange(len(rows))*.008
    delta = .008*np.exp(1j*(yaw[1:]-.004))
    xy = np.r_[0.,np.cumsum(delta)]
    rows[:,1],rows[:,2],rows[:,6] = xy.real,xy.imag,np.rad2deg(yaw)
    rows[:n,56]=.8
    rows[:n,58]=.8
    rows[n+89:,9]=1.
    rows[n+91:n+95,9]=0.
    d = direct_scores(rows,n)
    assert d['speed_pct']==pytest.approx(100.) and d['yaw_pct']==pytest.approx(100.)
    assert d['home'] and not d['stand'] and not d['passed']
    assert d['first_tick']==n+91 and d['tail_ticks']==126 and d['revoked_ticks']==4
    rows[n+1:n+124,9]=0.
    d = direct_scores(rows,n)
    assert d['first_cause']=='home100' and d['first_tick']==n+121 and d['tail_ticks']==97
    rows[:n,58]=.69
    d = direct_scores(rows,n)
    assert d['first_cause']=='rw' and d['first_tick']==350 and not d['home']
