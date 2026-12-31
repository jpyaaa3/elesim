"""Paired teacher diagnostics on synthetic clocks and pinned public input bindings."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture
def pair(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    monkeypatch.syspath_prepend(str(root/"payload/runtime/common/protocol"))
    from workbench.research.analysis import go2_gen2_deadline_teacher_pair
    return go2_gen2_deadline_teacher_pair


def test_training_references_keep_the_arm_donor_distinct_from_the_actor(pair):
    root = Path(__file__).resolve().parents[4]
    base = root/"workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base/"v2-frozen1206/inputs.json").is_file():
        pytest.skip("requires archived public donor proofs")
    plans = pair.prepare(base)
    assert len(plans) == 16 and len({p.panel for p in plans.values()}) == 4
    for (seed,scene),p in plans.items():
        assert p.a.case["scene"] == p.d2["scene"] == scene
        assert p.a.case["seed"] == seed and p.d2["seed"] == 226102
        assert p.d2["robust"]["sha256"] == pair.V10[seed]
        assert p.a.case["path"] == "A" and p.d2["path"] == "D2"
        assert p.d2["deadline_trial"]["training_only"] and not p.a.case["promote"]


def setup(pair):
    n,seed = 860,226101
    cert = dict(arm_hash=sha256(pair.ARM.read_bytes()).hexdigest())
    a = dict(scene="s",name="A",path="A",seed=seed,n=560,tail=300,gen2_restart="stand",
             switch=[[180,[0.,0.,0.]],[400,[0.,.35,-.8]]], dynamic=True, key="WQ",
             arm_certificate=cert, gen2_surface=dict(normal=[1.,0.], offset_m=0.,before=.8,after=.8))
    d = dict(a,path="D2",seed=226102,boot=True,robust=dict(sha256=pair.V10[seed]))
    u = pair.motion.gates.commanded(a,n)
    arm = np.zeros((621,4))
    arm[608,0] = .01
    item = dict(name="s")
    plan = pair.Pair(pair.trial.Trial(a,{},arm,u,item),d,"panel")
    x = np.zeros((n+1,59))
    with np.load(pair.motion.gates.STAND_FILE,allow_pickle=False) as ref:
        x[:,0] = np.arange(n+1)
        x[:,3] = ref["body"][2]
        x[:,4:6] = np.rad2deg(ref["rpy"][:2])
        x[1:,6] = np.rad2deg(.01*np.cumsum(u[:-1,2]))
        x[:,10:14] = [40.,50.,60.,70.]
        yaw = np.deg2rad(.5*(x[1:,6]+x[:-1,6]))
        x[1:,14] = np.cos(yaw)*u[:-1,0]-np.sin(yaw)*u[:-1,1]
        x[1:,15] = np.sin(yaw)*u[:-1,0]+np.cos(yaw)*u[:-1,1]
        x[1:,19] = u[:-1,2]
        x[:,1:3] = np.cumsum(x[:,14:16],axis=0)*.01
        x[:,20:32] = ref["joints"]
        rot = Rotation.from_euler("xyz",x[:,4:7],degrees=True).as_matrix()
        x[:,44:56] = ((rot@ref["feet"].T).transpose(0,2,1)+x[:,None,1:4]).reshape(len(x),12)
        x[:,56:] = u
        x[:,9] = pair.motion.stop_gate.measured_stop(x,ref)
    links = np.array([e.attrib["name"] for e in ElementTree.parse(pair.ARM).findall("link")])
    target = arm[np.minimum(np.arange(n),len(arm)-1)]
    moving = np.diff(target,axis=0,prepend=target[:1]).any(axis=1)
    w = np.zeros((n,19))
    w[:,0] = 1
    react = np.zeros((n,4,3))
    react[:,:,2] = x[1:,10:14]
    common = dict(rows=x,links=links,write=w,stages=np.array(["walk"]*(n+1)),
                  fault=np.array(""),mu=np.full(4,.8),gen2_material=np.full((n,4),.8),
                  gen2_reaction=react,knee_z=np.full((n+1,4),.22),domain_ticks=n+1,
                  arm_target=target,g2_mass=np.ones(len(links)),g2_support=np.zeros((n+181,17)),
                  arm_joint_names=np.array(pair.ARM_ORDER),arm_log=np.zeros((n,3,14)),
                  arm0=np.zeros(14),held_model="m",g2_basis=np.zeros((14,3)),
                  g2_passive=np.zeros((2,14)),held_samples=np.zeros((n+181,15)),
                  held_centers=np.zeros((len(links),3)), held_tensors=np.zeros((len(links),3,3)),
                  held_live=np.zeros((len(links),3,3)),stand=np.ones(12),trim_warm=np.ones((120,52)),
                  g2_motion=np.column_stack((np.arange(n),moving,np.ones(n))),g2_wrench="[]",
                  g2_applied=np.zeros(0),g2_cleared=np.zeros(0),g2_origin=np.zeros(0),
                  domain_force=np.zeros((0,4)),domain_live_links="{}",prep=np.zeros(5))
    meta = dict(samples=4096,iterations=4,dt=.02,horizon=12,backend="jax_mppi",friction=.55,
                fz=180.,seed=seed,initial_loads_n=x[0,10:14].tolist(),payload_mass_kg=len(links),
                payload_com_world=[0.,0.,0.],scorer="xla",lookahead=False,solve_stride=2,
                stand_kp=31.,stand_kv=.8)
    teacher = dict(common,case=json.dumps(a),arm_dq0=np.zeros(14),teacher_record=json.dumps(item),
                   solver_meta=json.dumps(meta),boot=False,teacher_initial_goal=np.ones(12))
    student = dict(deepcopy(common),case=json.dumps(d),arm_dq0=np.zeros(12),solver_meta="{}",
                   rl_checkpoint=pair.V10[seed],plan_hash="panel",rl_updates=10,boot=True,
                   history0=np.zeros(237),source=np.tile([2,0,-1,-1,-1,0,0],(n,1)),
                   rl_sensors=np.zeros((n,26)))
    return plan,teacher,student


def audit(z, recovery=False):
    from workbench.research.experiments.go2_gen2_teacher_audit import _summary
    n = len(z["write"])
    ticks = np.zeros((n,16),dtype=int)
    ticks[:,0] = np.arange(n)
    ticks[:,[1,2,3,4,12]] = 1
    if recovery:
        ticks[42,10] = 2
    forces = np.zeros((n,2,4,3))
    events = []
    src = np.zeros((n,7))
    src[:,0] = 1
    src[:,1] = np.arange(1,n+1)
    src[:,4] = -1
    for ticket,k in enumerate((0,400),1):
        ticks[k,4:8] = [0,1,1,15]
        src[k,4] = k
        z["write"][k:,[2,5]] = ticket
        for op in ("solve","submit","device","accepted"):
            events.append(dict(tick=k,ticket=ticket,op=op,support=15,status=0,force=forces[k,0].tolist()))
    z["write"][:,1] = ticks[:,4]
    z.update(teacher_ticks=ticks,teacher_force=forces,teacher_events=json.dumps(events),
             source=src,teacher_output=z["write"][:,-12:].copy(),
             teacher_audit=json.dumps(_summary(ticks,forces,events)),
             motor=np.tile(np.repeat([0.,0.,23.5],12),(n,1)))


def test_equal_inputs_may_have_different_outcomes_and_no_teacher_authority(pair,monkeypatch):
    plan,a,d = setup(pair)
    audit(a)
    # Synthetic histories isolate the pairer's responsibilities. The real
    # D2 actor, inertia and registration checks are independently tested.
    monkeypatch.setattr(pair.motion.gates,"_arm",lambda *args:dict(reached=True))
    monkeypatch.setattr(pair.motion.gates,"score",lambda *args:dict(passed=True))
    monkeypatch.setattr(pair.motion,"crosscheck",lambda *args:None)
    monkeypatch.setattr(pair,"motor",lambda z:(z["rows"],z["write"][:,1]==0,
                        *(np.zeros((860,12)) for _ in range(4))))
    def run():
        return pair.compare(None,226101,a,d,inputs={(226101,"s"):plan})
    result = run()
    assert result["outcome"]=="both" and result["comparable"] and not result["issues"]
    assert not result["adopt_teacher"] and not result["promote"]
    assert result["A"]["delivery"]["starts"][1]["first_fresh_mppi"] == 400
    assert result["A"]["motion"]["tracking"]["pauses"][0]["ok"]
    assert result["D2"]["motion"]["motion_ok"]
    audit(a,recovery=True)
    result = run()
    assert result["outcome"]=="D2_only" and result["A"]["solver"]["recovery_ticks"] == [42]
    meta = json.loads(str(a["solver_meta"]))
    a["solver_meta"] = json.dumps(dict(meta,iterations=2))
    assert run()["outcome"]=="withheld"
    a["solver_meta"] = json.dumps(meta)
    a["motor"][0,1] = 30.
    a["rows"][0,4] += .001
    a["fault"] = np.array("body_envelope")
    result = run()
    assert not result["comparable"] and result["outcome"]=="withheld"
    assert result["A"]["fault"]=="body_envelope" and result["A"]["limits"]["clipped_ticks"] == [0]
    assert result["A"]["solver"]["recovery_ticks"] == [42]


def test_physical_mismatch_and_late_gripper_phase_block_comparison(pair,monkeypatch):
    plan,a,d = setup(pair)
    monkeypatch.setattr(pair.motion.gates,"_arm",lambda *args:dict(reached=True))
    assert pair.physical(plan,a)["floor_reached"]
    assert pair.same_start(a,d) == 860
    d["rows"][1,1] += .3
    d["held_samples"][181,0] = 5.
    assert pair.same_start(a,d) == 860
    for field,idx in (("trim_warm",(119,51)),("held_samples",(180,0)),("g2_mass",0),
                      ("gen2_material",(57,2)),("arm_dq0",5),("rows",(0,13))):
        d[field][idx] += .01
        with pytest.raises(ValueError):
            pair.same_start(a,d)
        d[field][idx] = a[field][idx]
    for field,idx in (("arm_target",(608,0)),("rows",(401,56)),("gen2_material",(30,0)),
                      ("g2_motion",(609,1)),("gen2_reaction",(80,3,2)),("arm_log",(65,1,0))):
        a[field][idx] += .1
        with pytest.raises(ValueError):
            pair.physical(plan,a)
        a[field][idx] = d[field][idx]


def test_solver_config_and_json_types_are_checked(pair):
    plan,a,d = setup(pair)
    assert pair.identity(plan,226101,a,d)["seed"] == 226101
    for field,value in (("teacher_record","[]"),("teacher_record",np.array([a["teacher_record"]])),
                        ("solver_meta",json.dumps(dict(json.loads(a["solver_meta"]),seed=226102))),
                        ("solver_meta",json.dumps(dict(json.loads(a["solver_meta"]),payload_mass_kg=9))),
                        ("solver_meta",'{"seed":1,"seed":2}'),("boot",0)):
        with pytest.raises(ValueError):
            pair.identity(plan,226101,dict(a,**{field:value}),d)
    with pytest.raises(ValueError):
        pair.identity(plan,226101,a,dict(d,plan_hash="other"))


def test_limits_skip_position_and_do_not_treat_filter_as_clipping(pair):
    w = np.zeros((3,19))
    w[0,1] = 1
    y = np.tile(np.repeat([4.,2.,10.],12),(3,1))
    y[0,2] = y[2,4] = 21.
    y[1,12] = 10.
    data = pair.limits(dict(write=w,motor=y),"A")
    assert data==dict(force_ticks=2,clipped_ticks=[2],limited_boundary_ticks=[1])
    x = np.zeros((230,59))
    x[:,10:14] = 20.
    x[177:195,10:14:2] = 5.
    pause,end = pair.support(x)
    assert pause["low_ticks"]["FL_RL"]==18 and not pause["complete"]
    assert end["low_ticks"]["FR_RL"] is None and end["observed"]==0
