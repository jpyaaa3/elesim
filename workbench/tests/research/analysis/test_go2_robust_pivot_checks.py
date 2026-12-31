"""Host-only D100 evidence tests. No physics instantiation or device access."""
from copy import deepcopy
from types import SimpleNamespace
import json

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_pivot as audit
from workbench.research.analysis import go2_robust_acceptance_live as live
from workbench.research.analysis.go2_robust_acceptance_special import _result
from workbench.research.experiments import go2_robust_pivot_trials as trials
from workbench.research.experiments import go2_robust_pivot_overlay as overlay
from workbench.research.experiments.go2_robust_pivot import restraint
from workbench.tests.research.analysis.test_go2_robust_acceptance_integration import live_fixture


def example():
    n,stop=340,120
    data=dict(first=1,tail=stop,blocked=-1,fault='',stand=np.zeros(n+1,dtype=bool),
              rpy=np.zeros((n+1,3)),pos=np.zeros((n+1,3)),out=np.zeros((n,12)),
              writer=np.full(n,'MPC',dtype='<U4'),kind=np.full(n,'force',dtype='<U8'),
              source_tick=np.arange(n),accepted_count=np.arange(n),submits=np.arange(n),
              no_finite=np.zeros(n),recovery=np.zeros(n,dtype=bool),
              home_request=np.full(n,'brake'),requested=np.zeros(n),shaped=np.zeros(n),
              pose=np.full(n,'to_stand'),loads=np.full((n+1,4),40.),
              observed=np.full((n,4),40.),shares=np.ones((n,4)),confirmed=np.ones((n,4),dtype=bool))
    data['stand'][stop+94:]=True
    data['kind'][0]='position'
    data['requested'][1:stop]=-.15
    data['yaw_target']=data['requested'].copy()
    data['rpy'][:,2]=-18.16+np.rad2deg(.15*.01*np.maximum(stop-np.arange(n+1),0.))
    return data


def test_motion_and_true_failure_time():
    d=example()
    assert audit.motion(d,101,120)==pytest.approx(100.)
    assert audit.residual_issues(d)==[]
    d['rpy'][120:,2]+=6.
    d['pos'][133,1]=.010001
    d['stand'][219]=False
    assert audit.residual_issues(d)==[(120,'residual_tracking'),(133,'brake_center'),
                                     (219,'stand_revoked'),(340,'final_yaw')]
    result=_result([(np.int64(133),'brake_center')],np.int64(340),'',peak=np.float32(.01))
    json.dumps(result,allow_nan=False)


def test_owner_must_be_mpc_until_actual_zero_and_loaded_on_return():
    d=example()
    assert audit.ownership(d)
    d['source_tick'][99]=100
    with pytest.raises(ValueError,match='solution'):
        audit.ownership(d)
    d=example()
    d['writer'][97]='Home'
    with pytest.raises(ValueError,match='owned'):
        audit.ownership(d)
    d=example()
    d['writer'][147]='Home'
    d['kind'][147]='position'
    assert audit.ownership(d)
    d['loads'][147,2]=5.
    with pytest.raises(ValueError,match='unsupported'):
        audit.ownership(d)


def test_the_damper_never_treats_a_landing_as_a_confirmed_contact():
    d=example()
    velocity=np.array([.055,-.01])
    weights=np.array([0.,35.,35.,0.])
    force=restraint(weights,velocity,np.zeros(2),1.)
    d['pivot_damping']=np.array([np.r_[120,1.,weights,velocity,0.,0.,force.ravel(),np.zeros(12)]])
    assert audit.damping_evidence(d)['damper_first']==120
    d['confirmed'][120,1]=False
    with pytest.raises(ValueError,match='unloaded'):
        audit.damping_evidence(d)
    d['confirmed'][120,1]=True
    d['pivot_damping'][0,-1]=1.
    with pytest.raises(ValueError,match='unloaded'):
        audit.damping_evidence(d)


def job():
    label='G-pivot-new1-45'
    return dict(name=label+'--handoff',key='E',seed=45,motion=809,mu=1.035,friction=.8*1.035,
                initial='d100/snapshot.npz',initial_sha256=trials.EXPECTED['snapshot.npz'],
                entry_digest=None,original_route=False,film=True,path='handoff',
                evidence=dict(case_id=label,role='handoff',freeze='a'*64,
                              plan_hash='b'*64,policy_sha256='c'*64))


def test_registration_and_raw_metadata(tmp_path):
    item=job()
    ((physical,pins),)=trials.unpack([item])
    path=tmp_path/'record.npz'
    np.savez(path,tick=np.arange(5))
    impl=SimpleNamespace(samples=4096,iterations=4,dt=.02,horizon=12)
    trials.stamp(path,physical,pins,impl)
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['tick'],np.arange(5))
        assert json.loads(str(z['case']))==physical and str(z['role'])=='handoff'
    with pytest.raises(ValueError,match='duplicate'):
        trials.stamp(path,physical,pins,impl)
    impl.iterations=2
    with pytest.raises(ValueError,match='quality|specification'):
        trials.stamp(path,physical,pins,impl)
    for wrong in ([item,item],[dict(item,friction=.8)],[dict(item,evidence={})],
                  [dict(item,path='repair')],[dict(item,film=False)]):
        with pytest.raises(ValueError):
            trials.unpack(wrong)


def test_live_instrumentation_preserves_all_gate_and_monitor_logic(monkeypatch):
    code=('from go2_repair_pivot_control import automatic_pivot as HomeGait\n'
          'from go2_repair_pivot_overlay import observe_d100\n'
          'observe_d100(a.sim_scene.go2, a.go2_locomotion_config.home_gait_enabled)\n'
          'if assembly_valid: enter()\n')
    actual=overlay.transform(code)
    assert 'from go2_robust_pivot import automatic_pivot as HomeGait' in actual
    assert actual.endswith('observe_d100(a)\nif assembly_valid: enter()\n')
    with pytest.raises(ValueError):
        overlay.transform(actual)
    assert overlay.heading([np.cos(.45),0.,0.,np.sin(.45)])==pytest.approx(.9)
    with pytest.raises(ValueError):
        overlay.heading([0.,0.,0.,0.])
    fake=SimpleNamespace(stdout='GPU-bad354e5-f275-d990-caab-8aa0025827d1\n')
    monkeypatch.setattr(overlay.subprocess,'run',lambda *a,**kw:fake)
    assert overlay.visible_gpu()==fake.stdout.strip()
    fake.stdout*=2
    with pytest.raises(ValueError):
        overlay.visible_gpu()


def test_declared_launch_reset_is_not_permission_to_restart_motion():
    report,phases,rows,c=live_fixture()
    for idx,r in enumerate(rows):
        r['scene_reset']=idx==2
        if idx<2:
            r['cmd']=[0.,0.,0.]
        else:
            r['sim_time_s']=.01*(idx-2)
    assert not live.installed(report,phases,rows,c,enabled=True)[1]
    bad=deepcopy(rows)
    bad[1]['cmd'][2]=-.15
    with pytest.raises(ValueError,match='reset'):
        live.installed(report,phases,bad,c,enabled=True)
    rows[30]['scene_reset']=True
    with pytest.raises(ValueError,match='reset'):
        live.installed(report,phases,rows,c,enabled=True)
