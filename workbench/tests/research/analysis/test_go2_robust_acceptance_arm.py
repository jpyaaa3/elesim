"""Static, synthetic records only. No trial worker, physics, private draws or checkpoints."""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_acceptance_arm as arm
from workbench.research.analysis import go2_robust_acceptance_registry as reg


@pytest.fixture
def certificate(monkeypatch):
    # This fixture verifies the comparison. It does not certify a real path.
    cert = dict(accepted=True, home=list(arm.model.HOME), capture=list(arm.model.CAPTURE),
                tracking=list(arm.model.TRACKING), checker_hash='fixture')
    monkeypatch.setattr(arm, 'ARM_CERTIFICATE', reg.digest(cert))
    monkeypatch.setattr(arm.model, 'certify_arm', lambda: cert)
    return cert


def fixture(cert, mode='roundtrip', full=False):
    n = 100
    k = n+220
    moving = mode == 'roundtrip'
    capture = mode == 'capture'
    c = dict(key='WQ', cmd=[.8,0.,.8], n=n, tail=220, pose='capture' if capture else 'home',
             dynamic=moving, domain={'home':'H4','capture':'X1','roundtrip':'X2'}[mode],
             delay=2, release_arm_servo=moving, arm_diagnostics=moving, robust={'mode':'actor'})
    if mode!='home':
        c['arm_certificate'] = deepcopy(cert)
    if full:
        del c['domain']
        clocks = {s:[[0,2],[70,1],[91,2]] for s in ('arm','imu','joints','loads')}
        c.update(suite='E2', group='2' if moving else ('1' if capture else '3'),
                 physical={'delay_ticks':clocks},delay='dynamic',
                 events=[dict(type='arm',tick=0,end=n,path='home_capture_home')] if moving else [])
    target = np.stack([arm.model.arm_target(c,i) for i in range(k)])
    measured = np.repeat(target,[1,1,5,5],axis=1)
    pose = np.vstack((measured[0],measured))
    dq = np.zeros_like(pose)
    force = np.zeros((k,3,14)) if moving else np.empty(0)
    if moving:
        dq[1:] = np.diff(pose,axis=0)*100.
        force[:,0,:12] = dq[1:]
        force[:n,2,1] = 2.
    rows = np.zeros((k+1,59))
    rows[:,0] = np.arange(k+1)
    rows[:,3] = .30
    rows[:,9] = 1.
    rows[1:n+1,9] = 0.
    rows[1:n+1,14] = .4
    rows[:n,56:] = c['cmd']
    rows[:,10:14] = 45.
    feet = np.array([[.18,.1,-.30],[.18,-.1,-.30],[-.18,.1,-.30],[-.18,-.1,-.30]])
    rows[:,44:56] = (feet+rows[0,1:4]).ravel()
    ref = dict(body=rows[0,1:4].copy(), joints=np.zeros(12), feet=feet, rpy=np.zeros(3))
    z = dict(rows=rows, domain_ticks=np.array(k+1), case=np.array(json.dumps(c)),
             arm_joint_names=np.array([*arm._HINGES,*sorted(arm._CLAWS)]),
             arm0=np.r_[pose[0],0.,0.], arm_target=target, arm_measured=measured,
             arm_log=force, arm_dq0=dq[0], fault=np.array(''),
             domain_contacts=np.empty((0,3),int))
    if capture:
        z.update({'capture_'+key:v.copy() for key,v in ref.items()})
        z['capture_loads'] = rows[0,10:14].copy()
        # The Home joints would give the opposite verdict.
        ref['joints'][:] = .2
    truth = np.c_[pose,dq]
    stamps = np.maximum(0,np.arange(k+1)-2)
    if full:
        clock = arm.timestamps(c)
        stamps = clock[:,2]
        z.update(sensor_timestamp=clock,e2_arm_truth=truth,e2_arm_sensed=truth[stamps])
    z['rl_sensors'] = np.c_[np.arange(k),stamps[:-1],truth[stamps[:-1]]]
    return c,z,ref


@pytest.mark.parametrize('mode',['roundtrip','capture','home'])
@pytest.mark.parametrize('full',[True,False])
def test_measured_clock_and_loaded_reference(certificate,mode,full):
    c,z,ref = fixture(certificate,mode,full)
    result = arm.inspect_arm(z,c,ref)
    reg.digest(result)
    assert result['passed'] and result['final_hold']==220
    assert result['max_age_ticks']==2 and result['actor_samples']==320
    if mode=='roundtrip':
        assert result['capture_state']==result['capture_tick']+1
        assert result['home_state']==result['returned_home_tick']+1
        assert result['capture_state'] < result['home_state'] <= 101
        assert result['post_return_hold_start']==101
        assert result['moving_generalized_nm']==2.
    if mode=='capture':
        assert result['capture_reference_ok'] and result['capture_final100']


@pytest.mark.parametrize('field', ['arm_measured','arm_target','arm_log','domain_contacts',
                                   'arm_dq0','arm_joint_names','rl_sensors'])
def test_missing_evidence_cannot_be_scored(certificate,field):
    c,z,ref = fixture(certificate)
    del z[field]
    with pytest.raises((ValueError,KeyError)):
        arm.inspect_arm(z,c,ref)


@pytest.mark.parametrize('field', ['arm_log','sensor_timestamp','e2_arm_truth','e2_arm_sensed','rl_sensors'])
def test_stale_or_wrong_physics_boundary(certificate,field):
    c,z,ref = fixture(certificate,full=True)
    changed = z[field]
    if field=='arm_log':
        changed[47,0,1]+=1.
    elif field=='sensor_timestamp':
        changed[48,2]=49
    elif field=='rl_sensors':
        changed[48,1]=49
    else:
        changed[48,13]+=1.
    with pytest.raises(ValueError):
        arm.inspect_arm(z,c,ref)


def test_generalized_force_must_be_measured_while_the_arm_moves(certificate):
    c,z,ref = fixture(certificate)
    z['arm_log'][:,2,1] = 0.
    z['arm_log'][-1,2,1] = 12.
    with pytest.raises(ValueError,match='generalized force'):
        arm.inspect_arm(z,c,ref)
    z['arm_log'][25,2,1] = 12.
    z['arm_log'][25,1,1] = 1.e-8
    with pytest.raises(ValueError,match='servo interference'):
        arm.inspect_arm(z,c,ref)


def test_uncertified_path_and_changed_tolerance_do_not_pass(certificate):
    c,z,ref = fixture(certificate)
    c['arm_certificate']['tracking'][0] = .002
    z['case'] = np.array(json.dumps(c))
    with pytest.raises(ValueError,match='uncertified'):
        arm.inspect_arm(z,c,ref)
    c,z,ref = fixture(certificate,full=True)
    c['events'][0]['end'] += 1
    z['case'] = np.array(json.dumps(c))
    with pytest.raises(ValueError,match='event clock'):
        arm.inspect_arm(z,c,ref)


def test_capture_must_have_its_own_matching_reference(certificate):
    c,z,ref = fixture(certificate,'capture')
    z['capture_joints'] = ref['joints']
    with pytest.raises(ValueError,match='capture reference'):
        arm.inspect_arm(z,c,ref)
    c,z,ref = fixture(certificate,'capture')
    del z['capture_loads']
    with pytest.raises(ValueError,match='capture reference'):
        arm.inspect_arm(z,c,ref)


def test_tracking_and_contact_use_the_result_of_the_physical_step(certificate):
    c,z,ref = fixture(certificate,'capture')
    z['domain_contacts'] = np.array([[36,8,1]])
    z['arm_measured'][40,3] += .01501
    z['arm_tracking_ok'] = True
    x = arm.inspect_arm(z,c,ref)
    assert not x['passed']
    assert (37,'arm_contact_tick') in x['issues']
    assert (41,'arm_violation_tick') in x['issues']
    assert x['first_violation']==37


def test_delayed_reentry_can_meet_release_deadline_but_miss_arm_return(certificate):
    c,z,ref = fixture(certificate)
    # The arm reaches Home ahead of the release. Exactly 100 post-release
    # Stand samples can still leave fewer than 100 at return_state+220.
    z['rows'][101:221,9] = 0.
    z['rows'][101:221,14] = .10
    x = arm.inspect_arm(z,c,ref)
    assert x['final_hold']==100 and x['home_state']<100
    assert x['post_return_hold_start'] is None
    assert x['issues']==[(x['home_state']+220,'no_home100_after_arm_return')]


def test_late_loss_is_not_hidden_by_successful_final_hold(certificate):
    c,z,ref = fixture(certificate,'home')
    z['rows'][131,17] = .08
    z['rows'][131,9] = 0.
    x = arm.inspect_arm(z,c,ref)
    assert not x['passed'] and x['final_hold']>100
    assert x['issues']==[(131,'stand_revoked')]


def test_empty_and_duplicate_coverage_rejected():
    with pytest.raises(ValueError,match='coverage'):
        arm._tests([])
    item = dict(id='X',split='D',group='delay',roles=['candidate'],
                condition=dict(domain='X1',pose='capture',dynamic=False))
    with pytest.raises(ValueError,match='repeated'):
        arm._tests([item,item])
    with pytest.raises(ValueError,match='posture'):
        arm._tests([dict(item,condition=dict(item['condition'],dynamic=True))])


def test_authoritative_paths_and_frozen_candidate(tmp_path,monkeypatch,certificate):
    c,z,ref = fixture(certificate,mode='capture')
    name = 'case'
    item = dict(id=name,split='C_old',condition=c)
    monkeypatch.setattr(arm, '_tests', lambda _: {name:(item,'capture')})
    stand = tmp_path/'stand.npz'
    np.savez(stand,**ref)
    trial = tmp_path/'result.npz'
    z.update(case_id=name,role='candidate',freeze='a'*64,plan_hash='c'*64,policy_sha256='b'*64)
    np.savez(trial,**z)
    slot = name,'candidate'
    freeze = dict(stand=stand.name,files={stand.name:reg.fingerprint(stand),'actor.pt':'b'*64},
                  policies={'candidate':dict(id='a'*64,checkpoint='actor.pt')})
    entry = dict(status='PASS',path=trial.name,sha256=reg.fingerprint(trial))
    ctx = SimpleNamespace(root=tmp_path,freeze=freeze,plan={'cases':[item]},plan_hash='c'*64,
                          scores={slot:entry},paths={slot:trial})
    proof = arm.arm_motion(ctx)
    assert isinstance(proof,reg.Evidence) and proof.passed and len(proof.files)==2
    reg.digest(proof.measurements)
    entry['status']='INCOMPLETE'
    with pytest.raises(ValueError,match='missing'):
        arm.arm_motion(ctx)
    entry['status']='PASS'
    z['domain_contacts']=np.array([[45,1,2]])
    np.savez(trial,**z)
    with pytest.raises(ValueError,match='fingerprint'):
        arm.arm_motion(ctx)
    entry['sha256']=reg.fingerprint(trial)
    assert not arm.arm_motion(ctx).passed
    ctx.plan_hash='f'*64
    with pytest.raises(ValueError,match='wrong arm evidence'):
        arm.arm_motion(ctx)
