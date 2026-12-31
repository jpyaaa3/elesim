"""Reject evidence from a nominal, censored or wrongly delayed run."""
import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_domain as audit
from workbench.research.analysis.go2_robust_acceptance_trials import check_condition
from workbench.research.experiments import go2_compound_domains as old
from workbench.research.experiments import go2_robust_domain as sim


def sensor_stream():
    n=9
    t=np.arange(n)
    r=np.arange(n*59).reshape(n,59)*.001
    r[:,0]=t
    j=[[0,1],[3,2],[6,1]]
    imu=[[0,2],[3,1],[6,2]]
    clocks=dict(joints=j,loads=j,arm=j,imu=imu)
    case=dict(suite='E2',n=n,noise_seed=123,gyro_sigma=.006,
              physical=dict(delay_ticks=clocks))
    a=np.array([0,0,1,1,2,3,5,6,7])
    b=np.array([0,0,0,2,3,4,4,5,6])
    gyro=np.random.default_rng(123).normal(0.,.006,(n,3))
    q=r[:,12:36].copy()
    delivered=np.c_[r[b,1:4],np.deg2rad(r[b,4:7]),r[a,10:14],r[b,14:17],
                    r[b,17:20]+gyro,r[a,20:56]]
    data=dict(sensor_timestamp=np.c_[a,a,a,b],domain_gyro_noise=gyro,domain_ticks=n,
              domain_sensed=delivered,e2_arm_truth=q,e2_arm_sensed=q[a],
              rl_sensors=np.c_[t,a,q[a]][:-1],
              robust_feedback=np.c_[r[:,56:59],delivered[:,3:6],delivered[:,10:16],
                                     delivered[:,6:10],delivered[:,16:]][:-1])
    return data,case,r


@pytest.mark.parametrize('key',['domain_sensed','e2_arm_sensed','sensor_timestamp',
                                'domain_gyro_noise','rl_sensors','robust_feedback'])
def test_sensor_replay_includes_intermediate_writes(key):
    z,c,r=sensor_stream()
    out=audit._sensors(z,c,r)
    assert out['relative_imu_ticks']==7 and out['sensor_repeats']==[2,2,2,3]
    z[key][3,1]+=1
    with pytest.raises(ValueError):
        audit._sensors(z,c,r)


def test_force_trigger_uses_transition_and_world_impulse():
    r=np.zeros((30,59))
    r[10:,10]=5.001
    r[6:10,10]=5.
    r[:,6]=90.
    c=dict(suite='E2',events=[dict(type='push',trigger='transfer',reference='body_com',
                                  frame='world',tick=5,end_search=16,axis='-y',
                                  duration=10,impulse_ns=.71)])
    z=dict(domain_force=np.c_[np.arange(10,20),np.tile([0.,-7.1,0.],(10,1))])
    report,errors=audit._force(z,c,r)
    assert not errors and report['force_tick']==10
    with pytest.raises(ValueError,match='direction'):
        audit._force(z,c,np.roll(r,1,axis=0))
    z['domain_force']=np.empty((0,4))
    assert audit._force(z,c,np.zeros_like(r))[1]==[(16,'no_transfer')]


def test_boundary_requires_loaded_crossing_and_individual_friction_changes():
    r=np.zeros((7,59))
    r[1:,10:14]=30.
    r[3:5,44]=.6
    c=dict(physical=dict(foot_friction=[.75,.76,.78,.79]),events=[dict(
        type='boundary',trigger='measured_foot_projection',frame='start',
        distance_m=.42,axis='W',after_friction=[.85,.84,.82,.81])])
    mu=np.array(c['physical']['foot_friction'])
    z=dict(mu=mu,e2_ground=np.tile([0.,0.,30.],(6,4,1)),
           e2_material=np.array([[0,*mu],[3,.85,*mu[1:]],[5,*mu]]))
    report,fail=audit._materials(z,c,r)
    assert not fail and report['loaded_after']==[2,0,0,0]
    r[4:6,10]=z['e2_ground'][3:5,0,2]=0.
    assert audit._materials(z,c,r)[1]==[(6,'no_loaded_boundary')]
    z['e2_material'][1,1]=.75
    with pytest.raises(ValueError,match='readback'):
        audit._materials(z,c,r)


def test_motor_delay_never_affects_physical_pd_gain():
    g=[.95,1.025]*2
    k=10
    r=np.zeros((k+1,59))
    r[:-1,20:32]=.1
    w=np.zeros((k,19))
    t=np.zeros((k,50))
    r[:,0]=np.arange(k+1)
    t[:,0]=np.arange(k)
    tr=np.zeros((k,39))
    tr[:,3:15]=tr[:,15:27]=-2.*np.tile(g,3)
    w[:,7:]=-2.*np.repeat(g,3)
    servo=np.ones((4,12))
    servo[2:]=np.repeat(g,3)
    c=dict(physical=dict(leg_gain=g))
    z=dict(rows=r,servo_gain=servo,write=w,trace=tr,robust_targets=t,
           robust_feedback=np.zeros((k,52)),domain_sensed=np.zeros((k+1,52)))
    report=audit._actuators(z,c,r)
    assert report['max_pd_error_nm']==0.
    z['servo_gain'][2:]=np.tile(g,3)
    with pytest.raises(ValueError,match='leg-major'):
        audit._actuators(z,c,r)


def test_dynamic_arm_release_is_not_optional():
    c=dict(key='WQ',suite='E2',dynamic=True,physical={},n=350)
    check_condition(c,{**c,'release_arm_servo':True})
    with pytest.raises(ValueError):
        check_condition(c,{**c,'release_arm_servo':False})


@pytest.mark.parametrize('kg,offset',[(4.5,[-7.68,0.]),(4.625,[0.,0.])])
def test_changed_mass_and_center_recomputed_from_referenced_assembly(kg,offset,tmp_path):
    c=dict(suite='E2',physical=dict(upper_mass_kg=kg,com_mm=offset))
    ab=SimpleNamespace(MODEL=audit.ORIGIN,URDF_HASH=old._hash(audit.ORIGIN/'robot.physics.urdf'))
    try:
        meta=sim.prepare_models(ab,[c],tmp_path)
        robot=ET.parse(ab.MODEL/'robot.physics.urdf')
        arm=ET.parse(ab.MODEL/'arm.physics.urdf')
        names=sorted(old._masses(arm))
        m=old._masses(robot)
        missing=old.NOMINAL_LIVE_KG-meta['nominal_urdf_kg']
        m.update({name:missing/len(old.INFERRED) for name in old.INFERRED})
        links=[arm.find(f"./link[@name='{name}']") for name in names]
        tensors=np.array([old._tensor(link) for link in links])
        centers=np.array([np.fromstring(link.find('inertial/origin').get('xyz'),sep=' ') for link in links])
        z=dict(e2_model=json.dumps(meta),domain_mass=sum(m.values()),domain_live_links=json.dumps(m),
               e2_names=np.array(names),e2_tensors=tensors,e2_centers=centers,
               e2_principal=np.linalg.eigvalsh(tensors))
        assert audit._mass(z,c)['com_mm']==pytest.approx(offset)
        z['e2_principal'][names.index('plate'),1]+=.001
        with pytest.raises(ValueError,match='principal inertia'):
            audit._mass(z,c)
        z['e2_centers'][names.index('plate'),0]+=.001
        with pytest.raises(ValueError,match='effective upper COM'):
            audit._mass(z,c)
    finally:
        ab.robust_tmp.cleanup()
