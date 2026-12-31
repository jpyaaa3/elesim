"""Synthetic installed-task clocks and command ownership. No Sim or device needed."""
import json
from types import SimpleNamespace

import pytest

from workbench.research.analysis import go2_robust_acceptance_live as live
from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.analysis import go2_robust_live_capture as capture
from workbench.research.experiments.go2_robust_pivot_overlay import SOURCES
from workbench.tests.research.analysis.test_go2_robust_acceptance_integration import live_fixture


SCAN = dict(sim_boot_id='synthetic-boot',sim_id='sim-readiness',job_id='test-job')


def telemetry(t, stage='turn_before_translation', *, phase='move_grasp',
              request='cw', segment='turn', cmd=(0.,0.,-.15)):
    execution = dict(stage=stage, segment=segment, home_gait_request=request,
                     pilot_command_body_vx_vy_yaw_rate=cmd)
    goal = dict(kind='grasp', path=[[0.,0.,0.]], pose=[.4,0.,-1.])
    return dict(scan=SCAN.copy(),host=dict(go2_base_sim_time_s=t, go2_base_pos=[0.,0.,.3], go2_base_rpy=[0.]*3),
                mobile=dict(phase=phase, base_goal=goal, base_execution=execution))


def parking(t):
    return telemetry(t,'capture_reached',phase='hug',request='brake',segment='trim',cmd=(0.,0.,0.))


def run(tmp_path, samples, *, simultaneous=True):
    report, _, rows, condition = live_fixture()
    condition.update(gpu_uuid='synthetic-gpu',seed=42)
    report['scan'].update(SCAN)
    files = {'model.npz':'b'*64, **{name+'.py':'c'*64 for name in SOURCES},
             'pivot_015_short.npz':capture.EXPECTED['pivot_015_short.npz']}
    policy = dict(id='a'*64, checkpoint='model.npz',files=list(files))
    ctx = SimpleNamespace(root=tmp_path,plan_hash='d'*64,
                          freeze=dict(policies={'candidate':policy},files=files))
    case = dict(id='G-D100-installed', condition=condition)
    evidence = capture.tag(ctx.freeze,ctx.plan_hash,'candidate')
    sources = capture.expected_sources(ctx.freeze,'candidate')
    (tmp_path/'evidence.json').write_text(json.dumps(evidence))
    setup = dict(evidence,enabled=True,seed=42,sim_boot_id='synthetic-boot',gpu_uuid=condition['gpu_uuid'],
                 sha={**sources,'evidence.json':fingerprint(tmp_path/'evidence.json')},shape=[4096,4,.02,12])
    for row in rows:
        row.update(time=row['sim_time_s'],ms=1.,submits=0,accepted=0,rejected=0,source=-1)
    for row in rows[140:]:
        row.update(request='brake',segment='trim')
    if not simultaneous:
        rows[140]['cmd'] = [0.,0.,-.05]
    devices = [dict(driver='nvidia',device_ids=[condition['gpu_uuid']],capabilities=['gpu'])]
    service = dict(deploy=dict(resources=dict(reservations=dict(devices=devices))))
    placement = dict(services={f'svc-invhug14-{r}-readiness-test':service for r in ('sim','pilot')})
    (tmp_path/'placement.yaml').write_text(json.dumps(placement))
    for name, entries in [('out/task/report.json',[report]),('out/task/telemetry.jsonl',samples),
                          ('d100-walk/trace-1.jsonl',[dict(setup=setup),*rows])]:
        path = tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(r)+'\n' for r in entries))
    index = capture.collect(tmp_path,tmp_path,evidence,sources,condition)
    path = tmp_path/'index.json'
    path.write_text(json.dumps(index))
    return live.trial(ctx,case,dict(role='candidate'),path)


@pytest.mark.parametrize('simultaneous',[True,False])
def test_pilot_motion_order_allows_combined_turn_and_approach(tmp_path, simultaneous):
    stage = 'turn_and_approach' if simultaneous else 'approach'
    approach = telemetry(1.42,stage,request='brake',segment='trim',cmd=(.1,0.,-.05))
    result = run(tmp_path,[telemetry(.25),approach,parking(1.5)],simultaneous=simultaneous)
    assert result['status']=='PASS'
    assert result['residual']==140 and result['approach']==(140 if simultaneous else 141)
    assert result['pilot_pivot_s']==.25 and result['pilot_park_s']==1.5


@pytest.mark.parametrize('samples',[
    [telemetry(.01),telemetry(1.45),parking(1.5)],  # gap spans the whole command
    [telemetry(.2,segment='another'),parking(1.5)],
    [telemetry(.2,stage='approach'),parking(1.5)],
    [telemetry(.2,phase='scan'),parking(1.5)],
    [telemetry(.2,cmd=(0.,0.,.15)),parking(1.5)],
    [telemetry(.2,cmd=None),parking(1.5)],
    [parking(1.5),telemetry(.2)],
    [telemetry(.2),parking(1.39)],
    [telemetry(.2),parking(2.)],
])
def test_real_ui_sample_must_support_the_segment_and_later_park(tmp_path, samples):
    with pytest.raises(ValueError,match='UI did not report|Pilot command|no parking'):
        run(tmp_path,samples)


def test_disabled_branch_cannot_reuse_the_enabled_pilot_request():
    off = list(live._pilot_samples([json.dumps(telemetry(.2,request=None,segment=None))],SCAN))
    live._pilot_order(off,[],{},False)
    on = list(live._pilot_samples([json.dumps(telemetry(.2))],SCAN))
    with pytest.raises(ValueError,match='disabled UI'):
        live._pilot_order(on,[],{},False)


def test_mixed_scan_and_swapped_sources_are_not_the_same_task(tmp_path):
    mark = parking(1.5)
    mark['scan']['job_id'] = 'unrelated'
    with pytest.raises(ValueError,match='another scan'):
        run(tmp_path,[telemetry(.2),mark])
    with pytest.raises(ValueError,match='unverified live input'):
        capture.validate(dict(sha={'a.py':'b','b.py':'a'}),{}, {'a.py':'a','b.py':'b'}, 'test')


@pytest.mark.parametrize('change,reason',[
    (dict(segment='different'),'request_not_continuous'),
    (dict(request='brake'),'request_not_continuous'),
    (dict(cmd=[0.,0.,.15]),'invalid_pivot_command_or_arm'),
    (dict(arm_home=False),'invalid_pivot_command_or_arm'),
    (dict(output=59),'discontinuous_home_output'),
])
def test_home_owns_one_continuous_command(change, reason):
    report,phases,rows,c = live_fixture()
    rows[60].update(change)
    _, errors = live.installed(report,phases,rows,c,enabled=True)
    assert (60,reason) in errors


def test_conflicting_writer_and_teleop_cannot_stand_in_for_automatic_motion():
    report,phases,rows,c = live_fixture()
    rows[60]['calls'] = 1
    with pytest.raises(ValueError,match='writer'):
        live.installed(report,phases,rows,c,enabled=True)
    rows[60]['calls'] = 0
    rows[3]['segment'] = 'teleop-cw'
    with pytest.raises(ValueError,match='pivot request'):
        live.installed(report,phases,rows,c,enabled=True)


@pytest.mark.parametrize('change',[
    dict(cmd=[.1,0.,0.]),dict(target=0.),dict(target=.05),dict(request='cw')
])
def test_stale_or_reversed_target_and_late_turn_do_not_count(change):
    report,phases,rows,c = live_fixture()
    rows[140].update(change)
    _, errors = live.installed(report,phases,rows,c,enabled=True)
    assert (140,'approach_before_residual') in errors
    for row in rows[141:]:
        row.update(change)
    _, errors = live.installed(report,phases,rows,c,enabled=True)
    assert (140,'missing_residual_or_approach') in errors
