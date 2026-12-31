"""Reverse selection and physics-tick gates, without Genesis/GPU."""
import numpy as np
import pytest
from workbench.research.experiments.hug_reverse_ga.criteria import (
    Tracker,admission_good,home_good,tilt,error,violations)
from workbench.research.experiments.hug_reverse_ga.search import seed_population,decode,quality,breed

HOME=np.array([-.12,0,-.59,.59]);GOAL=np.array([0,-np.pi/2,-.31,-.56])
LO=np.array([-.13,-np.pi/2,-np.pi/5,-np.pi/5]);HI=np.array([0,np.pi/2,np.pi/5,np.pi/5])
RATE=np.array([.0005,.01,.003,.003]);ORIGIN=np.array([.3,.1,.55])


def sample(actual=HOME):
    return dict(actual=np.array([actual],float),actual_vel=np.zeros((1,4)),
        object_pos=np.array([ORIGIN]),object_quat=np.array([[1.,0,0,0]]),
        object_vel=np.zeros((1,3)),object_ang=np.zeros((1,3)),floor=np.array([True]),
        touch=np.ones((1,2)),fault=np.array([False]),wrong=np.array([False]),
        contact_force=np.zeros(1),contact_penetration=np.zeros(1))


def update(t,s,command=HOME,previous=HOME):
    return t.update(s,np.array([command]),np.array([previous]),HOME,LO,HI,RATE,ORIGIN)


def test_exact_home_requires_full_continuous_second():
    t=Tracker(1,[0.],.01);s=sample()
    for _ in range(99):update(t,s)
    assert not t.success[0]
    update(t,s);assert t.success[0] and not t.active[0]


@pytest.mark.parametrize('kind',['contact','penetration','tracking','speed','object_speed','angular','support','command'])
def test_home_window_resets(kind):
    t=Tracker(1,[0.],.01);s=sample()
    for _ in range(50):update(t,s)
    command=HOME.copy()
    if kind=='contact':s['contact_force'][0]=.001
    if kind=='penetration':s['contact_penetration'][0]=.002
    if kind=='tracking':s['actual'][0,2]+=.02
    if kind=='speed':s['actual_vel'][0,2]=.01
    if kind=='object_speed':s['object_vel'][0,0]=.02
    if kind=='angular':s['object_ang'][0,0]=.2
    if kind=='support':s['floor'][0]=False
    if kind=='command':command[0]+=.0001
    update(t,s,command)
    assert t.window[0]==0 and not t.success[0]


def test_rejection_permanent_and_freezes_scores():
    t=Tracker(1,[8.],.01);s=sample();s['wrong'][0]=True
    update(t,s);assert t.rejected[0] and t.first_tick[0]==1
    before=t.reports()
    for _ in range(101):update(t,sample())
    assert t.reports()==before and not t.success[0]


def test_airborne_xy_limit_not_exempt_or_rebased():
    s=sample();s['floor'][0]=False;s['object_pos'][0,0]+=.050001
    mask,_,_=violations(s,np.array([HOME]),np.array([HOME]),LO,HI,RATE,ORIGIN)
    assert mask[0,2]
    s['object_pos'][0]=ORIGIN+[0,0,.2]
    mask,_,_=violations(s,np.array([HOME]),np.array([HOME]),LO,HI,RATE,ORIGIN)
    assert not mask[0,2]


def test_tilt_uses_orientation():
    s=sample();s['object_quat'][0]=[np.cos(np.deg2rad(6)),np.sin(np.deg2rad(6)),0,0]
    mask,_,angle=violations(s,np.array([HOME]),np.array([HOME]),LO,HI,RATE,ORIGIN)
    assert mask[0,3] and np.isclose(angle[0],np.deg2rad(12))
    with pytest.raises(RuntimeError, match="Invalid cylinder quaternion"):tilt([[0,0,0,0]])


def test_grasp_loss_and_home_s_shape_legal():
    s=sample();s['touch'][:]=0
    assert home_good(s,np.array([HOME]),HOME)[0]
    assert not admission_good(s,GOAL)[0]
    s=sample(GOAL);assert admission_good(s,GOAL)[0]
    s['touch'][0,1]=0;assert not admission_good(s,GOAL)[0]


def test_total_bend_tolerance():
    s=sample();s['actual'][0,2]+=np.deg2rad(3.1)/5
    assert error(s['actual'],HOME)[0]>1


def test_tick_bookkeeping_remains_mutable_after_return(monkeypatch):
    torch=pytest.importorskip('torch')
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga import physics
    env=SimpleNamespace(device='cpu')
    def simulate(command):
        env.bookkeeping=command.sum(dim=1)>0
    env.tick=simulate
    monkeypatch.setattr(physics,'sample',lambda e:None)
    physics.tick(env,np.ones((1,4)))
    env.bookkeeping[:]=False  # Same in-place operation used by HugEnv.reset().
    assert not env.bookkeeping.any()


def test_search_fixed_endpoints_slew_and_searchable_duration():
    rng=np.random.default_rng(1);p=seed_population(8,3,GOAL,HOME,LO,HI,rng)
    p[:, -1,4]=0
    paths=decode(p,GOAL,HOME,LO,HI,RATE,2000)
    assert np.allclose(paths[:,0],GOAL) and np.allclose(paths[:,-1],HOME)
    assert np.all(abs(np.diff(paths,axis=1))<=RATE+1e-12)
    assert np.all(paths>=LO-1e-12) and np.all(paths<=HI+1e-12)
    slow=p.copy();slow[:,-1,4]=1
    assert not np.allclose(decode(slow,GOAL,HOME,LO,HI,RATE,2000)[:,1000],paths[:,1000])
    p[0,0,0]=np.nan
    with pytest.raises(ValueError, match="finite normalized"):decode(p,GOAL,HOME,LO,HI,RATE,20)


def test_selection_success_over_clean_over_rejected():
    t=Tracker(1,[9.],.01);r=t.reports()[0]
    success=dict(r,success=True,completed=True,duration_s=20.,home_error=1.)
    clean=dict(r,home_error=0.)
    rejected=dict(r,rejected=True,hard_stopped=True,last_safe_error=0.)
    assert quality(success)>quality(clean)>quality(rejected)
    assert quality(dict(clean,home_window_s=.5))>quality(clean)
    p=np.random.default_rng(0).random((8,4,5))
    reports=[rejected]*7+[success]
    children=breed(p,reports,np.random.default_rng(4))
    assert np.array_equal(children[0],p[7]) and children.shape==p.shape


def test_over_budget_completions_rank_by_full_excess_and_can_be_parents():
    r=Tracker(1,[9.],.01).reports()[0]
    success=dict(r,success=True,completed=True)
    a=dict(r,rejected=True,completed=True,motion_excess_max_ratio=10/550,
           motion_excess_sum_ratio=10/550,home_window_s=1.,home_error=0.)
    b=dict(a,motion_excess_max_ratio=100/550,motion_excess_sum_ratio=100/550)
    unfinished=dict(r,home_error=2.)
    crashed=dict(r,rejected=True,hard_stopped=True,last_safe_error=0.)
    assert quality(success)>quality(a)>quality(b)>quality(unfinished)>quality(crashed)
    assert quality(dict(a,hard_stopped=True))<quality(unfinished)
    population=np.random.default_rng(0).random((8,4,5))
    children=breed(population,[crashed]*5+[unfinished,b,a],np.random.default_rng(4))
    np.testing.assert_array_equal(children[0],population[7])


def test_timeout_uses_terminal_error_instead_of_pre_budget_error():
    r=Tracker(1,[9.],.01).reports()[0]
    early_close=dict(r,rejected=True,last_valid_error=.01,home_error=8.)
    ending_close=dict(r,rejected=True,last_valid_error=20.,home_error=2.)
    assert quality(ending_close)>quality(early_close)


def test_budget_ranking_compares_relative_excess_in_each_group():
    r=Tracker(1,[9.],.01).reports()[0]
    base=dict(r,rejected=True,completed=True)
    # 10% in one group is preferred to 11%, regardless of group units.
    assert quality(dict(base,motion_excess_max_ratio=.1,motion_excess_sum_ratio=.1))>quality(
        dict(base,motion_excess_max_ratio=.11,motion_excess_sum_ratio=.11))
    # When the worst group ties, additional excess in other groups matters.
    assert quality(dict(base,motion_excess_max_ratio=.1,motion_excess_sum_ratio=.1))>quality(
        dict(base,motion_excess_max_ratio=.1,motion_excess_sum_ratio=.2))


@pytest.mark.parametrize('fatal',[None,'fault','tilt'])
def test_evaluate_continues_budget_failure_to_home_but_stops_physical_fault(tmp_path,monkeypatch,fatal):
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga import physics
    from workbench.research.experiments.hug_reverse_ga.motion_budget import SCALE
    zero=np.zeros(4);large=zero.copy();small=zero.copy()
    large[2]=325/SCALE[2];small[2]=30/SCALE[2]
    # Cross the budget at 650, then move another 60 before finishing Home hold.
    commands=np.array([zero,large,zero,small,zero]+[zero]*9)[None,:,:]
    env=SimpleNamespace(num_envs=1,s={'dt':.1},case={'home_command':zero.tolist(),'object_xyz_m':ORIGIN.tolist()},
        experiment={'simulation_context':{}},reset=lambda:None,
        scene=SimpleNamespace(go2_leg_dofs=[],scene=SimpleNamespace(reset=lambda state:None)),
        mapper=SimpleNamespace(waypoint=np.zeros((1,4))),start=zero)
    monkeypatch.setattr(physics,'sample',lambda e:sample(zero))
    monkeypatch.setattr(physics,'arrays',lambda e:(np.full(4,-10.),np.full(4,10.),np.full(4,2.)))
    ticks=[]
    def tick(e,c):
        ticks.append(c.copy());state=sample(c[0])
        if len(ticks)==4:
            if fatal=='fault':state['fault'][0]=True
            if fatal=='tilt':state['object_quat'][0]=[np.cos(np.deg2rad(6)),np.sin(np.deg2rad(6)),0,0]
        return state
    monkeypatch.setattr(physics,'tick',tick)
    r=physics.evaluate(env,commands,tmp_path,object())[0]
    assert r['rejected'] and not r['success']
    assert r['first_violation_tick']==2
    assert r['motion_group_motor_deg'][2]==pytest.approx(710)
    assert r['motion_excess_motor_deg']==pytest.approx([0,0,110])
    assert r['motion_excess_max_ratio']==pytest.approx(110/600)
    assert r['hard_stopped']==bool(fatal) and r['completed']==(not fatal)
    assert len(ticks)==(4 if fatal else 13)
    assert r['evaluation_status']==('hard_stop' if fatal else 'completed_over_budget')
    if not fatal:assert r['home_window_s']==pytest.approx(1.)
    with np.load(tmp_path/'states.npz') as data:
        assert len(data['time_s'])==len(ticks)+1
        assert data['violation_mask'][2:,0,-1].all()
        assert data['active'][:,0].all()


@pytest.mark.parametrize('drift,expected',[(.05,False),(.050001,True)])
def test_xy_boundary(drift,expected):
    s=sample();origin=np.array([0.,0.,.55]);s['object_pos'][0]=[drift,0,.55]
    mask,_,_=violations(s,np.array([HOME]),np.array([HOME]),LO,HI,RATE,origin)
    assert bool(mask[0,2])==expected


def test_admission_checks_entire_settle_not_only_last_window(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga import physics
    initial=sample(GOAL);calls=[]
    env=SimpleNamespace(num_envs=1,s={'dt':.01},case={'goal_command':GOAL.tolist(),'object_xyz_m':ORIGIN.tolist()},
        experiment={'simulation_context':{}},reset=lambda:None)
    monkeypatch.setattr(physics,'sample',lambda e:initial)
    monkeypatch.setattr(physics,'arrays',lambda e:(LO,HI,RATE))
    def tick(e,c):
        s=sample(GOAL);calls.append(1)
        if len(calls)==1:s['object_pos'][0,0]+=.051
        return s
    monkeypatch.setattr(physics,'tick',tick)
    assert not physics.admit(env,tmp_path/'admission')
    import json
    result=json.loads((tmp_path/'admission/report.json').read_text())
    assert result['status']=='initial_grasp_invalid' and result['violation_any'][0][2]
    assert len(calls)==100


@pytest.mark.parametrize("good_ticks", [0, 19, 20])
def test_admission_requires_final_loaded_contact_window(tmp_path,monkeypatch,good_ticks):
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga import physics
    def tick(env, command):
        nonlocal ticks
        ticks += 1
        s = sample(GOAL)
        if ticks <= 100 - good_ticks:
            s['touch'][:] = 0
        return s
    ticks = 0
    env=SimpleNamespace(num_envs=1,s={'dt':.01},case={'goal_command':GOAL.tolist(),'object_xyz_m':ORIGIN.tolist()},
        experiment={'simulation_context':{}},reset=lambda:None)
    monkeypatch.setattr(physics,'sample',lambda e:sample(GOAL))
    monkeypatch.setattr(physics,'arrays',lambda e:(LO,HI,RATE))
    monkeypatch.setattr(physics,'tick',tick)
    assert bool(physics.admit(env,tmp_path/'admission')) == (good_ticks == 20)
    assert ticks == 100


def test_evaluate_restores_full_snapshot_and_timeout_not_success(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga import physics
    calls=[];snapshot=object();s=sample(GOAL)
    env=SimpleNamespace(num_envs=1,s={'dt':.01},case={'home_command':HOME.tolist(),'object_xyz_m':ORIGIN.tolist()},
        experiment={'simulation_context':{}},reset=lambda:calls.append('reset'),
        scene=SimpleNamespace(go2_leg_dofs=[],scene=SimpleNamespace(reset=lambda state:calls.append(state))),
        mapper=SimpleNamespace(waypoint=np.zeros((1,4))),start=GOAL)
    monkeypatch.setattr(physics,'sample',lambda e:s)
    monkeypatch.setattr(physics,'arrays',lambda e:(LO,HI,RATE))
    monkeypatch.setattr(physics,'tick',lambda e,c:s)
    reports=physics.evaluate(env,np.tile(GOAL,(1,6,1)),tmp_path,snapshot)
    assert calls==['reset',snapshot]
    assert not reports[0]['success'] and not reports[0]['rejected']
    data=np.load(tmp_path/'states.npz');assert len(data['time_s'])==6


@pytest.mark.parametrize('admitted,failed_lane,expected', [
    (False, None, 'initial_grasp_invalid'),
    (True, 1, 'verification_failed'),
    (True, None, 'reverse_path_verified'),
])
def test_orchestration_admission_and_replay_fail_closed(tmp_path,monkeypatch,admitted,failed_lane,expected):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga import experiment,physics
    from workbench.research.experiments.hug_ga import parade
    case={'goal_command':GOAL.tolist(),'home_command':HOME.tolist()}
    env=SimpleNamespace(s={'dt':.01},scene=SimpleNamespace(scene=SimpleNamespace(get_state=lambda:object())))
    monkeypatch.setattr(parade,'create_env',lambda *a,**k:env)
    recorded=[]
    def record(env,path):
        recorded.append(path)
        return nullcontext()
    monkeypatch.setattr(parade,'record',record)
    monkeypatch.setattr(physics,'admit',lambda *a:admitted)
    monkeypatch.setattr(physics,'sample',lambda e:sample(GOAL))
    monkeypatch.setattr(physics,'arrays',lambda e:(LO,HI,RATE))
    calls=[]
    def evaluate(*args):
        calls.append(1)
        r=Tracker(1,[0.],.01).reports()[0]
        # Only one lane of the second independent replay fails.
        return [dict(r,success=not (len(calls)==3 and lane==failed_lane)) for lane in range(2)]
    monkeypatch.setattr(physics,'evaluate',evaluate)
    plan=dict(cases=[case],population=2,home=HOME.tolist(),knots=1,seed=42,generations=1,parade_every=10)
    result=experiment.search(plan,tmp_path,'cpu')
    assert result['status']==expected
    assert len(calls)==(4 if admitted else 0)
    if admitted:
        assert tmp_path/'generation-0000/parade.mp4' in recorded
        assert tmp_path/'final-population/parade.mp4' not in recorded
        import json
        data=json.loads((tmp_path/'curriculum.json').read_text())
        assert data['replays'] == [True, failed_lane is None, True]
        assert data['status'] == expected
        assert not data['reset_pool_validated']


def test_leg_hold_reissued_for_selected_lanes_without_pose_teleport(monkeypatch):
    import sys
    from types import SimpleNamespace
    from workbench.research.experiments.hug_reverse_ga.physics import restore_leg_hold
    calls=[]
    class Tensor:
        def __init__(self,data):self.data=np.array(data)
        def repeat(self,n):return Tensor(np.tile(self.data,n))
        def expand(self,n,width):return np.broadcast_to(self.data,(n,width))
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(tensor=lambda x,**k:Tensor(x),float32='float32'))
    robot=SimpleNamespace(control_dofs_position=lambda pose,**kw:calls.append((pose.copy(),kw)))
    env=SimpleNamespace(num_envs=4,device='cpu',scene=SimpleNamespace(robot=robot,go2_leg_dofs=list(range(12)),
        cfg=SimpleNamespace(scene=SimpleNamespace(go2=SimpleNamespace(leg_pose_rad=[0.,.8,-1.5])))))
    restore_leg_hold(env);restore_leg_hold(env,[1,3])
    assert calls[0][0].shape==(4,12) and calls[1][0].shape==(2,12)
    assert calls[1][1]['envs_idx']==[1,3]
    assert np.array_equal(calls[0][0][0],np.tile([0.,.8,-1.5],4))


def test_batched_snapshots_preserve_storage_shape_and_dtype():
    torch = pytest.importorskip('torch')
    from workbench.research.experiments.hug_reverse_ga.physics import _host_snapshot
    joints = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).transpose(1, 2)
    fields = dict(joints=joints, fault=torch.tensor([True, False]), subset=joints[:, 0])
    expected = {k: v.numpy().copy() for k, v in fields.items()}
    actual = _host_snapshot(fields, 2)
    assert tuple(actual) == tuple(fields)
    joints.zero_()
    fields['fault'].fill_(False)
    for key, value in actual.items():
        assert value.dtype == expected[key].dtype
        np.testing.assert_array_equal(value, expected[key])


def test_sample_reads_each_joint_array_once_and_keeps_contact_masks():
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace as NS
    from workbench.research.experiments.hug_reverse_ga.physics import sample as physics_sample

    calls = []
    joints = torch.arange(30, dtype=torch.float64).reshape(2, 15)

    def read(q, tag):
        calls.append(tag)
        return q

    robot = NS(get_dofs_position=lambda: read(joints, 'position'),
               get_dofs_velocity=lambda: read(-joints, 'velocity'))
    contact = dict(valid_mask=torch.tensor([[True, False], [True, False]]),
                   link_a=torch.tensor([[5, 0], [7, 0]]), link_b=torch.tensor([[9, 0], [9, 0]]),
                   force_a=torch.tensor([[[3., 4., 0.], [np.nan, 0., 0.]],
                                         [[6., 8., 0.], [np.nan, 0., 0.]]]),
                   penetration=torch.tensor([[.01, np.nan], [.02, np.nan]]))
    obj = NS(get_contacts=lambda **_: contact, get_pos=lambda: torch.zeros(2,3),
             get_quat=lambda: torch.ones(2,4), get_vel=lambda: torch.zeros(2,3),
             get_ang=lambda: torch.zeros(2,3))
    dofs = tuple(range(2,14))
    def axes(q):
        return torch.stack((q[:,0], q[:,1], q[:,2:7].mean(1), q[:,7:12].mean(1)), dim=1)
    flags = torch.zeros(2, dtype=torch.bool)
    env = NS(scene=NS(robot=robot, object=obj), device='cpu', robot_link_ids=torch.tensor([5]),
             dofs=dofs, num_envs=2, actual=axes, last_touch=torch.ones(2,2),
             last_floor=flags, fault=flags, last_wrong_face=flags)
    state = physics_sample(env)
    assert calls == ['position', 'velocity']
    np.testing.assert_allclose(state['actual'], axes(joints[:, dofs]).numpy())
    np.testing.assert_allclose(state['actual_vel'], -state['actual'])
    np.testing.assert_allclose(state['contact_force'], [5., 0.])
    np.testing.assert_allclose(state['contact_penetration'], [.01, 0.])
    contact['valid_mask'][1,1] = True
    with pytest.raises(RuntimeError, match='Invalid contact data'):
        physics_sample(env)


def test_staged_commands_freeze_individual_lanes_across_blocks():
    torch = pytest.importorskip('torch')
    from workbench.research.experiments.hug_reverse_ga.physics import _path_commands
    paths = np.arange(3 * 261 * 4, dtype=np.float64).reshape(3, 261, 4) / 3000
    active = np.ones(3, dtype=bool)
    previous = paths[:, 0].copy()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    step = 0
    for step, (command, issued) in enumerate(_path_commands(paths, active, device), 1):
        expected = np.where(active[:, None], paths[:, step], previous)
        np.testing.assert_array_equal(command, expected)
        np.testing.assert_array_equal(issued.cpu().numpy(), expected.astype(np.float32))
        if step == 2:
            active[0] = False
        if step == 256:
            active[1] = False
        previous = expected
    assert step == paths.shape[1] - 1, 'staged commands ended before the final tick'
