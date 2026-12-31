import numpy as np
from scipy.spatial.transform import Rotation
from workbench.research.analysis.go2_gen2_moving import momenta,stats,tracking,paired
from workbench.research.experiments.go2_gen2_moving import passive_effort


def test_passive_arm_reversal_and_fixed_joint():
    v=np.array([-.03,0.,.5])
    damping=np.array([5.,.12,.12])
    friction=np.array([1.,.06,.06])
    np.testing.assert_allclose(passive_effort("viscous",v,damping,friction),[-.15,0.,.06])
    effort=passive_effort("friction",v,damping,friction)
    np.testing.assert_allclose(effort,[-1.15,0.,.12])
    np.testing.assert_array_equal(effort,-passive_effort("friction",-v,damping,friction))


def test_measured_peak_cannot_combine_different_instants():
    x=np.zeros((30,6))
    x[:10,0]=3.
    x[-10:,1]=4.
    x[:,3:]=[0.,3.,4.]
    r=stats(x)
    assert r["smooth_force_peak_n"]==4. and r["smooth_moment_peak_nm"]==5.


def test_momenta_about_world_origin():
    time=np.arange(20)*.01
    xyz=np.zeros((len(time),1,3))
    xyz[:,0,0]=time*2.
    xyz[:,0,1]=.4
    rot=Rotation.from_euler("z",time*3).as_matrix()[:,None]
    inertia=np.diag([.2,.3,.4])[None]
    p=momenta(xyz,rot,np.array([2.]),inertia)
    np.testing.assert_allclose(p,np.tile([4.,0.,0.,0.,0.,-.4],(19,1)),atol=1.e-13)
    d=stats(np.diff(p,axis=0)/.01)
    assert max(d["smooth_peak"])<1.e-11


def test_delay_signed_reversal_and_unreached_nodes():
    wave=np.array([0.,.1,.7,1.,.8,.1,0.,0.])
    command=wave[:,None]*[.03,0.,-.1,.2]
    measured=np.zeros((len(wave),14))
    measured[1:,0]=command[:-1,0]
    measured[1:,2:7]=command[:-1,2,None]
    measured[:,7]=command[:,3]
    data=tracking(command,measured,3)
    assert "roll_rad" not in data
    for axis in ("linear_m","proximal_rad_per_node"):
        assert data[axis]["outward_lag_ticks"]==data[axis]["return_lag_ticks"]==1
        assert data[axis]["crossings"]==2
    distal=data["distal_rad_per_node"]
    assert distal["outward_lag_ticks"] is None and distal["return_lag_ticks"] is None
    assert distal["crossings"]==0


def test_paired_load_does_not_average_away_a_bad_return():
    samples={}
    for key,kg in (("movingempty",0.),("movingtip300",.3),("movingtip1000",1.)):
        runs=samples[key]={}
        for mode in ("restore","gravity","inverse"):
            fz=9.81*(20+kg)
            paths={k:dict(settled_fz_n=fz,tracking={
                i:dict(crossings=2,return_lag_ticks=0) for i in range(n)})
                for k,n in (("axis-WQ",1),("axis-WE",1),("arm-four-quiet",4))}
            runs[mode]=dict(paths=paths,settled_fz_n=fz,mass=20+kg,any_contact=False,
                            min_after_settle_n=21.)
    samples["movingtip300"]["gravity"]["paths"]["axis-WQ"]["settled_fz_n"]+=.21
    samples["movingtip1000"]["inverse"]["paths"]["axis-WE"]["tracking"][0]["crossings"]=4
    r=paired(samples)
    assert not r["movingtip300"]["gravity"]["within_force_tolerance"]
    assert r["movingtip1000"]["inverse"]["within_force_tolerance"]
    assert not r["movingtip1000"]["inverse"]["tracking_complete"]


def test_segment_friction_does_not_remove_distal_viscosity():
    rates=np.tile(np.arange(14,dtype=float),(3,1))
    rates[0]*=-1
    rates[2]=0
    damping=np.full(14,.12)
    friction=np.full(14,.06)
    for mode,last in (("carriage",2),("proximal",7)):
        expected=rates*damping
        expected[:,1:last]+=np.array([[-.06],[.06],[0.]])
        np.testing.assert_allclose(passive_effort(mode,rates,damping,friction),expected)
        np.testing.assert_allclose(passive_effort(mode,rates[1],damping,friction),expected[1])


def test_opposite_rates_do_not_count_stationary_joint_motion_as_reversal():
    from workbench.research.analysis.go2_gen2_moving import rate_error
    target=np.zeros((3,14))
    target[:,2]=[.1,0,-.1]
    actual=target.copy()
    actual[:,2]=[-.1,.1,-.1]
    actual[:,3]=.1
    stats=rate_error(target,actual)
    assert stats["commanded_ticks"][2:4]==[2,0]
    assert stats["opposite_ticks"][2:4]==[1,0]
    np.testing.assert_allclose(stats["rms"][2:4],[np.sqrt(.05/3),.1])


def test_encoder_contrast_uses_completed_interval_and_five_joint_means():
    from workbench.research.analysis.go2_gen2_moving import encoder_contrast
    q=np.array([0.,.01,.02,.01])[:,None]*np.array([1.,2.,3.,-4.])
    measured=np.repeat(q,[1,1,5,5],axis=1)
    rate=np.diff(measured,axis=0,prepend=measured[:1])/.01
    rate[0]=100
    rate[2,2:7]*=-1
    result=encoder_contrast(q,measured,rate)
    assert result["intervals"]==3
    assert result["logged"]["opposite"]==[0,0,1,0]
    np.testing.assert_allclose(result["difference"]["peak"],0.,atol=1.e-12)


def test_encoder_replay_separates_control_modes_and_checks_first_write():
    import pytest
    from workbench.research.analysis.go2_gen2_encoder_replay import difference
    base=np.zeros((4,50))
    base[:,0]=np.arange(4)
    base[2:,1]=1
    other=base.copy()
    other[1,38]=.002
    other[2,49]=-.003
    assert difference(base,other)==dict(first=1,ticks=2,peak_by_mode=[.002,.003])
    other[0,38]=.0001
    with pytest.raises(ValueError,match="noncausal"):
        difference(base,other)


def test_motion_effort_replay_handles_each_registered_axis_set():
    import pytest
    from workbench.research.analysis.go2_gen2_motionload import passive_replay
    v=np.linspace(-.2,.2,42).reshape(3,14)
    info=dict(damping=np.linspace(.1,2.,14),frictionloss=np.linspace(.01,.4,14))
    for mode in ("viscous","carriage","proximal","friction"):
        np.testing.assert_allclose(passive_replay(mode,v,info),passive_effort(mode,v,**info))
    for mode in ("gravity","inverse"):
        np.testing.assert_array_equal(passive_replay(mode,v,info),np.zeros_like(v))
    with pytest.raises(ValueError,match="unregistered"):
        passive_replay("arbitrary",v,info)


def test_supported_screen_locks_actor_and_engine():
    import pytest
    from workbench.research.analysis.go2_gen2_arm_screen import ARM_INPUTS,check_inputs
    old=dict(engine="abc",cases="old",research={"actor.py":{"sha256":"base"}})
    new=dict(engine="abc",cases="new",research={**old["research"],
        **{k:{"sha256":v} for k,v in ARM_INPUTS.items()}})
    check_inputs(old,new)
    with pytest.raises(ValueError,match="protocol"):
        check_inputs(old,dict(new,engine="other"))
    new["research"]["actor.py"]={"sha256":"different"}
    with pytest.raises(ValueError,match="controller"):
        check_inputs(old,new)
    new["research"]["actor.py"]=old["research"]["actor.py"]
    new["research"]["go2_gen2_walk_support.py"]={"sha256":"changed"}
    with pytest.raises(ValueError,match="implementation"):
        check_inputs(old,new)


def test_pose_after_command_uses_next_map_but_same_orientation(monkeypatch):
    from workbench.research.analysis import go2_gen2_motionload as module
    import pytest
    from types import SimpleNamespace
    monkeypatch.setattr(module,"StaticSupport",lambda *args: SimpleNamespace(effort=lambda p,q:p))
    up=np.column_stack((np.arange(9),np.ones(9),np.zeros(9)))
    gravity=np.tile(np.eye(3),(9,1,1))
    gravity[:,1,1]=np.arange(9)
    z=dict(pos=np.array([[0.,1.,0.],[4.,5.,0.],[8.,8.,0.]]),quat=np.ones((3,4)))
    check=module.filmed_gravity(z,None,None,gravity,up)
    assert check==dict(samples=2,post_command_error=0.,incoming_difference=1.)
    z["pos"][1,1]=4.
    with pytest.raises(AssertionError):
        module.filmed_gravity(z,None,None,gravity,up)


def test_reversal_signed_load_does_not_cancel():
    from workbench.research.analysis.go2_gen2_moving import stroke_offset
    force=np.zeros((300,4,3))
    force[:,:,2]=9.81*20/4
    force[:150,0,2]+=.75
    force[150:,0,2]-=.75
    assert abs(stroke_offset(force,20)["mean_n"])<1e-10
    assert stroke_offset(force[:150],20)["mean_n"]>.74
    assert stroke_offset(force[150:],20)["mean_n"]<-.74
