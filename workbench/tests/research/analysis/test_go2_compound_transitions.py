"""Synthetic trials isolate transitions from jitter and hardware dependencies."""
import csv
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_transitions import report, schedule, score
from workbench.research.experiments.go2_compound_matrix import transitions, reversals


def trial(case,cut=None):
    _,ticks,commands = schedule(case)
    n = ticks[-1]
    k = cut if cut is not None else n+220
    r,w,tr = np.zeros((k+1,59)),np.zeros((k,19)),np.zeros((k,39))
    r[:,0] = np.arange(k+1)
    for t,stop,u in zip(ticks,ticks[1:],commands):
        r[t:stop,56:59] = u
        if not u.any():
            r[t+1:stop+1,9] = 1
    r[0,9] = 1
    r[n+1:,9] = 1
    r[:,10:14] = [25,5,0,40]
    r[ticks[1]+1:,10:14] = [0,25,40,0]
    w[:,0] = 1
    w[ticks[1]:,7] = 8
    tr[ticks[1]:,15] = 8
    tr[:,3:15] = tr[:,15:27]
    return dict(case=json.dumps(case),fault='body' if cut else '',boot=True,attempts=[],
                source=np.tile([2,0,-1,-1,-1,0,0],(k,1)),boundary=np.zeros(3),prep=np.zeros(5),
                rows=r,write=w,trace=tr),r[:-1,56:59].copy()


def save(tmp,data,speed):
    case = json.loads(data['case'])
    path = tmp/(case['name']+'.npz')
    r = data['rows']
    yaw = np.r_[0,np.cumsum(speed[:,2]/100)]
    mid = (yaw[:-1]+yaw[1:])*.5
    vx,vy = speed[:,:2].T
    world = np.column_stack((vx*np.cos(mid)-vy*np.sin(mid),vx*np.sin(mid)+vy*np.cos(mid)))
    r[1:,1:3] = np.cumsum(world/100,axis=0)
    r[:,6] = (np.rad2deg(yaw)+180)%360-180
    r[1:,14:16] = world
    r[1:,19] = speed[:,2]
    np.savez(path,**data)
    return path


def test_matrix_shapes_and_peak_torque(tmp_path):
    cases = list(transitions('C'))
    assert len(cases)==384
    for case in cases:
        _,ticks,_ = schedule(case)
        assert ticks[1]%2==0
    for case in [cases[0],cases[-1],next(transitions('C',dev=True))]:
        data,v = trial(case)
        out,segments,edges = score(save(tmp_path,data,v))
        assert out['combined'] and out['home']
        assert all(s['tracking'] for s in segments)
        assert all(e['response_ms']==50 and e['trough_mps']>0 for e in edges)
        assert edges[0]['support']=='FL+RR'
        assert edges[1]['support']=='FR+RL'
        assert edges[0]['contact_sequence']=='-10:FL+RR|+1:FR+RL'
        assert edges[0]['tau_step_nm']==edges[0]['tau_peak_delta_nm']==8
        assert edges[0]['saturated_pct']==0


@pytest.mark.parametrize('offset,cut',[(-11,False),(-10,True),(29,True),(30,False)])
def test_exact_trough_window(tmp_path,offset,cut):
    data,v = trial(next(transitions('D1')))
    v[210+offset,0] = 0
    out,_,edges = score(save(tmp_path,data,v))
    assert edges[0]['interruption'] is cut
    assert out['interruptions']==int(cut)


def test_missing_yaw_leakage_midstand_and_solver(tmp_path):
    data,v = trial(next(transitions('D1')))
    v[210:390,2] = 0
    v[390:590,2] = .12*np.tile([1,-1],100)
    data['rows'][375,9] = 1
    data['write'][320:,5] = 1
    out,segments,edges = score(save(tmp_path,data,v))
    assert not out['combined'] and not out['solo']
    assert out['midstand_ticks']==1
    assert edges[0]['no_response'] and edges[0]['response_ms'] is None
    assert not segments[-1]['tracking']
    assert abs(segments[-1]['mean_w'])<1e-8
    assert segments[-1]['zero_w_abs_mean']==pytest.approx(.12)


def test_reversals_and_intentional_stop(tmp_path):
    for i,case in enumerate(reversals('C')):
        data,v = trial(case)
        v[210] = 0
        out,segments,edges = score(save(tmp_path,data,v))
        assert out['interruptions']==0 and out['physical']
        if i<6:
            assert edges[0]['kind']=='reversal'
            assert out['stop_stand50'] is None
        else:
            assert [e['kind'] for e in edges]==['stop','restart']
            assert segments[1]['stand50'] and out['stop_quiet50']
            assert out['stop_stand50'] and out['midstand_ticks']==0


def test_short_trial_retained_and_missing_rows_reported(tmp_path):
    cases = list(transitions('C'))[:2]
    data,v = trial(cases[0],cut=211)
    data['write'][210,1] = 1
    data['write'][210,7] = -99
    path = save(tmp_path,data,v)
    out,_,edges = score(path)
    assert not out['physical'] and not out['tracking']
    assert edges[0]['tau_step_nm'] is None
    assert edges[0]['tau_peak_delta_nm']==0
    assert not edges[1]['reached'] and out['unmeasured']==2
    plan = tmp_path/'plan.json'
    plan.write_text(json.dumps(cases))
    assert report(tmp_path,tmp_path,plan)==2
    with (tmp_path/'transition_cases.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==2 and rows[1]['missing']=='True'
    assert (tmp_path/'transition_support.csv').exists()


def test_bad_trace_and_wrong_command(tmp_path):
    data,v = trial(next(transitions('C')))
    data['trace'][210,15] = -1
    with pytest.raises(ValueError,match='torque'):
        score(save(tmp_path,data,v))
    data['rows'][210,58] = 0
    with pytest.raises(ValueError,match='timeline'):
        score(save(tmp_path,data,v))


def test_previous_force_and_missing_audit_are_not_proof(tmp_path):
    data,v = trial(next(transitions('C')))
    data['source'][210,4] = 200
    out,_,_ = score(save(tmp_path,data,v))
    assert out['audited'] and not out['solo'] and not out['combined']
    del data['source']
    out,_,_ = score(save(tmp_path,data,v))
    assert not out['audited'] and not out['solo'] and not out['combined']
