"""Integration checks reject stale dispatch, uncalled gait and censored control evidence."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance_integration as integration
from workbench.research.analysis import go2_robust_acceptance_live as live
from workbench.research.analysis.go2_robust_acceptance_registry import PHASES
from workbench.research.analysis.go2_robust_acceptance_trials import masked_requests
from workbench.research.experiments import go2_robust_integration as plan
from workbench.research.experiments.go2_robust_control import Intervention


def test_integrated_plan_preserves_exact_roles_and_source_hashes(monkeypatch):
    docs = {'solo_manual':[], 'solo_novel':[]}
    monkeypatch.setattr(plan,'checked_path',lambda root,name,sha:Path(name))
    monkeypatch.setattr(plan,'read',lambda p:docs[p.stem])
    for name, count in [('solo_manual',12),('solo_novel',4)]:
        for i in range(count):
            docs[name].append(dict(profile=name,key='WQ',seed=i,mu=1.,n=410,
                                   edges=[210,310],tail=220))
    rows = plan.cases(Path('.'))
    diagnostics = plan.handover_faults()
    assert len(rows)==31 and sum(len(c['roles']) for c in rows)==125
    assert len(diagnostics)==6
    plan.validate_registration(Path('.'),rows,diagnostics)
    for item in rows+diagnostics:
        for role in item['roles']:
            output = plan.trial_input(item,role)
            assert output['key']==item['key']
            if item['group'].startswith('transfer'):
                assert output['edges']==item['condition']['edges']
                if role=='candidate':
                    assert output['boot'] and output['path']=='D2' and 'event_stop' in output
    with pytest.raises(ValueError):
        plan.validate_registration(Path('.'),rows,diagnostics[:-1])
    rows[15]['condition']['mu']=1.013
    with pytest.raises(ValueError):
        plan.validate_registration(Path('.'),rows,diagnostics)


@pytest.mark.parametrize('role', ['candidate','off',*PHASES])
def test_external_phase_masks_even_ticks_preserve_odd_ticks(role):
    k,n,first_position=200,111,135
    w=np.zeros((k,19)); w[first_position:,1]=1.
    proposals=np.repeat(np.arange(1,k//2+1)[:,None]*np.ones((1,12)),2,axis=0)
    after,affected=masked_requests(proposals,w,n,role)
    expected=proposals.copy()
    if role!='candidate':
        op=Intervention(role,n)
        for tick in range(0,k,2):
            if op.suppress(tick,tick>=first_position):
                expected[tick:tick+2]=0.
    np.testing.assert_array_equal(expected,after)
    assert len(affected)==np.count_nonzero(~expected[::2].any(1))
    proposals[13,0]=-1.
    with pytest.raises(ValueError):
        masked_requests(proposals,w,n,role)


def test_solver_receipt_must_belong_to_new_contact_and_current_tick():
    src=np.zeros((5,7)); w=np.zeros((5,19))
    src[:,4]=-1;src[3:,4]=3;src[3:,3]=1
    w[:,0]=1;w[3:,5]=1
    a=dict(source=src,write=w,owner=np.array([1,2,2,1,1]),
           change=np.array([False,True,False,True,False]),case=dict(n=5),
           history=[],packet_error=[],extra_ms=[],solver_spec=[4096,4,.02,12])
    assert integration._solver(a)==[]
    src[3,4]=2
    assert integration._solver(a)==[3]
    src[3,4]=4
    with pytest.raises(ValueError):
        integration._solver(a)
    src[3,4]=3;w[3,0]=2
    with pytest.raises(ValueError):
        integration._solver(a)
    w[3,0]=1;a['solver_spec'][0]=2048
    with pytest.raises(ValueError):
        integration._solver(a)


def live_fixture():
    condition=dict(system_id='invhug14',fixture_asset='cylinder_100mm.obj',fixture_sim_placement_only=[.92,0.,.55])
    report=dict(condition,accepted=True,complete=True,reset_requests=[dict(before_epoch=0,after_epoch=1)],
                evaluation_mode='installed',check_kind='full_mobile',scan=dict(accepted_views=2),
                mobile=dict(phase='completed',scan_handoff=dict(accepted_views=2,mapped_views=2,
                            fresh=True,quality_ok=True),arm_return=dict(strategy='continuous_home',
                            duration_s=1.,goal_q=list(live.HOME)),verified_hold_tick=23,
                            hold_evaluation=dict(success=True,tick=23,hold_s=5.01,wrong_face=False,
                            forbidden=False,joint_bounds_fault=False,physical_fault=False),
                            grasp_admission=dict(reason='accepted',stage='stand',capture_margin_mm=6.),
                            events=[dict(phase=p) for p in ['scan','plan_grasp','move_grasp','hug','verify']]))
    rows=[]
    for t in range(155):
        active=3<=t<140
        rows.append(dict(tick=t,writes=1,sim_time_s=.01*t,base_yaw_rad=-.0015*min(t,140),
                         recovery=False,fault='',request='cw' if active else None,
                         phase='travel' if active else 'mpc',segment='turn' if active else None,
                         arm_home=True,arm=list(live.HOME),leg_target=[.1*np.sin(t)]*12,
                         output=t if active else 0,calls=0 if active else 1,
                         cmd=[0.,0.,-.15] if active else [.1,0.,-.05],target=-.05))
    forces=[[0.,0.,45.]]*4
    rows[3]['snapshot']=dict(last_mode='position',pending=False,contact=forces,foot_ids=[0,1,2,3],
                             contact_history=[dict(tick=t,forces=forces) for t in (1,2,3)])
    phases=[dict(request='cw',segment='turn',first_sim_s=.05,last_sim_s=.5,stage='turn_before_translation'),
            dict(request=None,stage='capture_reached')]
    return report,phases,rows,condition


def test_live_evidence_is_about_motion_and_verified_hold_not_completion_flag():
    report,phases,rows,c = live_fixture()
    run=lambda: live.installed(report,phases,rows,c,enabled=True)
    assert not run()[1]
    report['mobile']['hold_evaluation']['hold_s']=4.99
    assert run()[1]
    report['mobile']['hold_evaluation']['hold_s']=5.03
    report['mobile']['hold_evaluation']['forbidden']=True
    assert run()[1]
    report['mobile']['hold_evaluation']['forbidden']=False
    for row in rows:
        row['base_yaw_rad']=0.
    assert run()[1][0][1]=='missing_motor_or_turn_response'
    for row in rows:
        row['output']=0
    assert run()[1][0][1]=='rejected_or_no_output'
    for row in rows:
        row.update(request=None,calls=1,phase='mpc')
    with pytest.raises(ValueError,match='clockwise'):
        run()
    assert not live.installed(report,phases,rows,c,enabled=False)[1]


def test_no_favorable_reset_or_reused_unloaded_snapshot():
    report,phases,rows,c=live_fixture()
    original=deepcopy(rows)
    rows[7]['sim_time_s']=.05
    with pytest.raises(ValueError):
        live.installed(report,phases,rows,c,enabled=True)
    original[3]['snapshot']['contact_history'][0]['forces'][1][2]=0.
    with pytest.raises(ValueError):
        live.installed(report,phases,original,c,enabled=True)
    report['reset_requests'].append(dict(before_epoch=1,after_epoch=2))
    with pytest.raises(ValueError):
        live.installed(report,phases,rows,c,enabled=True)
