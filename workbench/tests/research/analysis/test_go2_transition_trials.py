"""Post-freeze T pairing, gated release and exact-output checks."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis.go2_compound_transitions import schedule, target
from workbench.research.analysis.go2_transition_trials import (
    branch, gate, history_check, selected, verify_pair,
)
from workbench.research.experiments.go2_transition_trials import reserved, variant


def original(phase, reverse, key):
    a, b = (key, 'W') if reverse else ('W', key)
    k = 210+2*phase
    return dict(name=f'T{phase:02d}r{reverse}-D2-{key}', key=key, path='D2',
                group='T', n=k+380, cmd=target(a).tolist(),
                switch=[[k,target(b).tolist()],[k+180,target(a).tolist()]],
                event_stop={'mode':'transfer','power':4.5})


def test_original_inputs_and_eight_distinct_paired_draws():
    cases = [original(p,r,k) for p in (0,12) for r in (0,1) for k in ('WE','WQ')]
    initial = deepcopy(cases)
    pairs = list(reserved(cases))
    assert len(pairs)==16 and len({c['mu'] for c in pairs})==8
    assert cases == initial
    assert len({branch(c) for c in cases+pairs}) == 8
    for c in pairs:
        assert schedule(c,c)[1][1] in (211,235) and c['n'] in (591,615)
    for idx in range(0,16,2):
        old, new = sorted(pairs[idx:idx+2], key=lambda c: 'transition_finish' in c['event_stop'])
        assert dict(variant(old),name=new['name'],condition=new['condition']) == new
        with pytest.raises(ValueError):
            variant(new)


def test_select_changes_ambiguous_and_one_repeat_for_each_branch():
    records = [dict(name=n, branch=b, intervention=i) for n,b,i in
               [('b','old','none'),('a','old','none'),('c','other','none'),
                ('d','old','order'),('e','old','shape'),('f','old','ambiguous')]]
    assert selected(records)=={'a','c','d','e','f'}


def test_validation_only_after_complete_no_loss_and_actual_gain():
    cases = [dict(name='a',evidence='physical',before=False,after=True,gained=True,lost=False),
             dict(name='b',evidence='unchanged_replay',before=True,after=True,gained=False,lost=False)]
    assert gate(cases,2)['eligible']
    assert not gate(cases,3)['eligible']
    for change in [dict(evidence='pending'),dict(lost=True,after=False),dict(name='a')]:
        assert not gate([cases[0],dict(cases[1],**change)],2)['eligible']
    assert not gate([cases[1]],1)['eligible']


def test_historical_first_failure_must_match():
    d = dict(name='test',sha256='a',first_cause='stand_revoked',first_violation=789,task_pass=False)
    history_check(d,dict(d,first_violation='789',task_pass='False'))
    with pytest.raises(ValueError):
        history_check(d,dict(d,first_violation='790',task_pass='False'))


def test_prefix_must_match_including_sensors_and_arm(tmp_path):
    n, t = 10, 39
    c = dict(n=n,key='WQ')
    data = {k:np.zeros(1) for k in ('boot','prep','boundary','stand','history0','mu','arm0',
        'arm_dq0','links','arm_joint_names','arm_log','release_offset','servo_gain',
        'stride_trace','response_log')}
    data.update(case=json.dumps(c), rows=np.zeros((51,59)), write=np.zeros((50,19)))
    for k in ('knee_z','trace','source','stages','pos','quat'):
        data[k] = np.zeros(51)
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    np.savez(a,**data)
    change = dict(intervention='order',after_release=t-n)
    noop = dict(intervention='none',after_release=None)
    np.savez(b,**data)
    assert verify_pair(a,b,n,noop)['first_write'] is None
    with pytest.raises(ValueError):
        verify_pair(a,b,n,change)
    data['write'][t,8] = .01
    data['rows'][t+1,4] = .03
    np.savez(b,**data)
    assert verify_pair(a,b,n,change)['first_write']==t-n
    with pytest.raises(ValueError):
        verify_pair(a,b,n,noop)
    for key, i in [('rows',(t,4)),('write',(t-1,9)),('arm0',0),('arm_dq0',0),('trace',n)]:
        altered = data[key].copy()
        altered[i] += 1.e-14
        np.savez(b,**dict(data,**{key:altered}))
        with pytest.raises(ValueError):
            verify_pair(a,b,n,change)
