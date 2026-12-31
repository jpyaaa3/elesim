"""The endpoint, mirror, timing, heading and the legacy D links need real samples."""
from copy import deepcopy
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance_directional as check
from workbench.research.analysis.go2_robust_acceptance_special import manual_schedule
from workbench.research.experiments.go2_compound_regression import SHIFTS, MODES, JOINT, mirror
from workbench.research.experiments.go2_repair_home_manual import Request


def plant(key):
    c = dict(key=key, n=900, tail=220, displacement=SHIFTS[key], r_mode=MODES[key])
    write = np.zeros((1120,19))
    write[:,:2] = 1
    return dict(case=json.dumps(c), rows=np.zeros((1121,59)), write=write, fault='',
                mu=np.full(4,.8), stand=np.zeros(12), arm0=np.zeros(14),
                history0=np.zeros(237), r_heading=0.)


def test_match_both_halves_of_each_position_interval_and_exclude_return():
    left,right = plant('PA'), plant('PD')
    ref = np.linspace(-1.,1.,12)[None,:]
    left['write'][:900,7:] = ref
    right['write'][:900,7:] = mirror(ref[:,JOINT])[:,np.argsort(JOINT)]
    right['write'][900,7:] = 1.
    assert check.planted_mirror(left,right)['exact'] == 450
    right['write'][899,12] += 1.e-12
    d = check.planted_mirror(left,right)
    assert d['exact']==449 and d['first_miss']==899 and not d['passed']
    right['rows'][0,11] = 2.
    with pytest.raises(ValueError,match='unmatched'):
        check.planted_mirror(left,right)
    right['fault'] = 'early'
    assert not check.planted_mirror(left,right)['passed']


def test_planted_hold_cannot_be_a_standstill_with_a_correct_last_sample():
    z = plant('PA')
    c = json.loads(z['case'])
    z['rows'][900,2] = .025
    assert check.additional_home(z,c,900,{})==[(800,'shift_wrong_direction')]
    z['rows'][800:901,2] = .025
    info = {}
    assert not check.additional_home(z,c,900,info)
    assert info['held_min_progress_mm']==25.


def test_immobile_pivot_and_missing_diagonal_axis_do_not_pass():
    z = dict(rows=np.zeros((821,59)))
    info = dict(cruise_vx=.81,cruise_vy=.1,cruise_rad_s=0.)
    for key, cmd, reason in [('WA',[.8,.35,0.],'diagonal_tracking'),('Q',[0.,0.,.8],'direction')]:
        c = dict(key=key,cmd=cmd,r_mode=MODES[key])
        assert check.additional_home(z,c,600,info)==[(600,reason)]


def test_first_front_loss_and_contact_drift_are_scored_before_stand():
    n = 312
    c = dict(key='S',cmd=[-.8,0.,0.],r_mode='backward')
    k = n+221
    z = dict(rows=np.zeros((k,59)),r_knee=np.zeros(k),r_peak=np.zeros(k),
             r_points=np.zeros(k),r_sole=np.zeros((k,2)),r_target=np.zeros((k-1,12)),
             r_base_table=np.zeros((24,12)))
    r = z['rows']
    r[:,10:14] = 25.
    r[n+1,10:12] = 0.
    r[n+18:,50] = .011
    i = dict(cruise_vx=-.8,slip_mm=11.,stop_error_m=.01,equivalent_mirror_max_rad=.01,
             target_mirror_max_rad=.01,diagonal_fraction=.5,peak_bob_mm=13.)
    assert check.additional_home(z,c,n,i)==[(n+1,'both_front_unloaded')]
    assert i['first_slip_tick']==n+18 and i['max_slip_per_foot_mm']==[0.,0.,11.,0.]
    i['slip_mm']=10.
    with pytest.raises(ValueError,match='displacement'):
        check.additional_home(z,c,n,i)


def manual_chain():
    c = dict(profile='chain',segments=[['WA',350],['WD',350]],novel=False)
    r = np.zeros((1241,59))
    r[:,9] = 1
    sample = np.zeros((1240,9))
    stage = np.array(['stand']*1241)
    phase = np.array(['mpc']*1241)
    trace = [[0,'WA'],[350,'Stand'],[570,'WD'],[920,'Stand']]
    packet = Request()
    for start, key in trace:
        if key == 'Stand':
            continue
        for j in range(start, start+350):
            seq,_,u = packet.receive(key,j-start)
            sample[j,:2] = [seq,1+(j-start)%5]
            r[j,56:] = u
        seq,_,_ = packet.receive('Stand',0)
        for j in range(start+350, 570 if start==0 else 1240):
            sample[j,:2] = [seq, j-(start+350)+1]
    return c,r,sample,stage,phase,trace,''


def test_manual_chain_uses_one_sequence_and_earliest_closed_stand_window():
    args = manual_chain()
    manual_schedule(*args)
    for i,at,value in [(1,(569,9),0.), (1,(919,56),0.), (2,(570,0),1), (3,570,'wait')]:
        damaged = deepcopy(args)
        damaged[i][at] = value
        with pytest.raises(ValueError):
            manual_schedule(*damaged)
    args[5][2][0] = 571
    with pytest.raises(ValueError,match='request'):
        manual_schedule(*args)


def test_d_registration_does_not_trust_counts_alone(monkeypatch):
    from workbench.research.experiments import go2_robust_inventory_followup as lineage
    rows = [dict(id=f'{g}-{i}',group=g,split='D',condition={'n':350})
            for g,k in check.reg.D.items() for i in range(k)]
    monkeypatch.setattr(check.reg,'prior_cases',lambda _: {})
    monkeypatch.setattr(lineage,'followups',lambda *args:(rows,{'sha256':'ok'}))
    assert check.validate_d(None,rows)=={'sha256':'ok'}
    changed = deepcopy(rows)
    changed[-1]['condition']['n']+=1
    with pytest.raises(ValueError,match='changed D'):
        check.validate_d(None,changed)
    with pytest.raises(ValueError,match='count'):
        check.validate_d(None,rows[:-1])
