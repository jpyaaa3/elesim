"""Physical input and control clock checks, independent of Genesis."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_teacher_trial as teacher


@pytest.fixture
def plans(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    base = root/"workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base/"v2-frozen1206/inputs.json").is_file():
        pytest.skip("requires archived public donor proofs")
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.support.go2_gen2_deadline_teacher_inputs import prepare
    return prepare(base)


def test_all_clocks_are_signed_and_policy_free(plans):
    from workbench.research.analysis.go2_compound_score import commanded
    rows, info = plans
    before = deepcopy(rows)
    for row in rows:
        for seed in (226101,226102):
            t = teacher.materialize(row, info, seed)
            assert t.case["path"] == "A" and not t.case["boot"] and not t.case["promote"]
            assert not set(t.case).intersection(("robust","event_stop","scales","deadline_trial","finish"))
            assert np.array_equal(t.command, commanded(row,860))
            assert np.array_equal(t.command, commanded(t.case,860))
            assert t.command.shape == (861,3) and not t.command[180:400].any()
            assert not t.command[560:].any() and t.command[400:560].any(axis=1).all()
            assert not t.arm.flags.writeable and not t.command.flags.writeable
            if t.record["mode"] == "G":
                assert np.ptp(t.arm[560:,0]) > 0
    assert rows == before


def test_reject_cross_owner_or_modified_inputs(plans):
    rows, info = plans
    row = rows[0]
    for extra in (dict(n=561), dict(boot=True), dict(path="A"), dict(robust={})):
        with pytest.raises(ValueError, match="prototype"):
            teacher.materialize(dict(row, **extra), info, 226101)
    for seed in (226103,226101.,True):
        with pytest.raises(ValueError, match="seed"):
            teacher.materialize(row, info, seed)
    with pytest.raises(ValueError, match="unregistered"):
        teacher.materialize(row, dict(info, train=True), 226101)


def test_payload_is_scoped_to_one_private_model(plans, tmp_path):
    rows, info = plans
    origin = tmp_path/"model"
    origin.mkdir()
    path = "robot.physics.urdf"
    data = (Path(__file__).resolve().parents[4]/"payload/data/models/assemblies/zed-mini"/path).read_bytes()
    (origin/path).write_bytes(data)
    stamp = sha256(data).hexdigest()
    ab = NS(MODEL=origin, URDF_HASH=stamp)
    for row in rows[::4]:
        t = teacher.materialize(row, info, 226101)
        with pytest.raises(RuntimeError, match="cancel"):
            with teacher.assembly(ab, t, tmp_path):
                assert ab.MODEL != origin and ab.URDF_HASH == t.record["model"]
                assert teacher._mass((ab.MODEL/path).read_bytes())-teacher._mass(data) == pytest.approx(t.record["kg"])
                raise RuntimeError("cancel")
        assert list(tmp_path.iterdir()) == [origin]
        assert ab.MODEL == origin and ab.URDF_HASH == stamp and (origin/path).read_bytes() == data


@pytest.mark.parametrize("extra_solver", [False, True])
def test_settle_captures_the_last_contact_before_restoring_arm(extra_solver):
    captured, order = [], []
    audit = NS(begin=lambda k: None, writes=1, kind="position", controller_calls=0,
               counts={"solve":int(extra_solver)})
    neutral = np.arange(12.)
    stand = NS(target=neutral.copy(), set_planar_velocity=lambda *u: None,
               step=lambda: setattr(audit, "output", stand.target.copy()))
    args = (NS(step=lambda: order.append("step")), NS(capture_physics_contacts=lambda: order.append("force")),
            NS(sample=lambda: 2.,capture_loads=lambda: order.append("load")),
            NS(reapply_last_kinematic_pose=lambda: order.append("restore")), stand,
            NS(apply=lambda *a: None), NS(capture=captured.append), None, audit,
            NS(apply=lambda s: np.full(12,s)), lambda s: np.full(40,s))
    if extra_solver:
        with pytest.raises(ValueError, match="writer or solver"):
            teacher.settle(*args)
        return
    trace, last = teacher.settle(*args)
    assert order == ["step","force","load","restore"]*180
    assert captured == list(range(-180,1))
    assert trace.shape == (120,52)
    assert np.array_equal(last,neutral+2) and np.array_equal(stand.target,neutral)


def test_body_envelope_and_airborne_remain_active():
    mpc = NS(fault_reason="")
    sample = NS(pos=np.array([[0.,0.,.30]]),rpy=np.zeros((1,3)))
    assert teacher._fault(mpc,sample,9) == ""
    assert teacher._fault(mpc,sample,10) == "lost_support"
    sample.rpy[0,1] = -.56
    assert teacher._fault(mpc,sample,0) == "body_envelope"
    mpc.fault_reason = "latched"
    assert teacher._fault(mpc,sample,0) == "latched"


@pytest.mark.parametrize("fault_tick", [0, 188, None])
def test_motion_retains_terminal_observation_and_clocks(fault_tick):
    ticks, commands, samples, order = [], [], [], []
    def noop(*args):
        return None
    robot = NS(links=[NS(name="base")], get_link=lambda x: NS(idx_local=0),
               get_links_pos=lambda **kw:np.zeros((4,3)))
    robot.get_dofs_velocity = robot.get_dofs_control_force = robot.get_dofs_force = lambda **kw:np.zeros(14)
    controller = NS(_tau_raw=np.zeros(12), _tau_limited=np.zeros(12), _tau_lim=np.ones(12),
                    _walking_recovery=False, _brake_step=None)
    mpc = NS(_controller=controller, fault_reason="", locomotion_stage="stand",
             step=lambda: order.append("write"), capture_physics_contacts=lambda:order.append("contact"),
             set_planar_velocity=lambda *v:commands.append(v))
    scene = NS(step=lambda:order.append("physics"))
    built = (scene,robot,None,["arm"]*14,list(range(14)),mpc,None)
    def sample():
        k = len(samples)
        samples.append(k)
        if k == fault_tick:
            mpc.fault_reason = "timeout"
        return NS(pos=np.array([[0.,0.,.32]]), rpy=np.zeros((1,3)), loads=np.ones((1,4))*40,
                  world_velocity=np.zeros((1,3)), omega=np.zeros((1,3)), q=np.zeros((1,12)),
                  dq=np.zeros((1,12)), feet=np.zeros((1,4,3)))
    gait = NS(sample=sample,capture_loads=lambda:order.append("capture"))
    mover = NS(_ideal_step_start=None, reapply_last_kinematic_pose=lambda:order.append("restore"))
    def move(obj,k,q,dq):
        obj._ideal_step_start = 1 if k%2 else None
    mover.step_moving_ideal_arm = lambda s,p:order.append("moving")
    empty = lambda *args:{}
    support = NS(step=move, export=empty, info={})
    held = NS(capture=ticks.append, export=empty)
    domain = NS(arm=noop,arm_velocity=noop,observe=noop,stand=lambda *a:True,
                before_step=noop,after_step=noop,export=empty)
    material = NS(before=noop,after=noop,export=empty)
    probe = NS(kernels=[],rigid=NS(), after=noop,export=empty)
    audit = NS(begin=noop,writes=1,kind="force",counts=dict.fromkeys("abcde",0),
               output=np.zeros(12),record=lambda:[0]*7)
    observer = NS(begin=noop,record=lambda a:order.append("audit"),export=empty)
    u = np.zeros((861,3))
    u[:180,0] = .8
    u[400:560,1] = -.35
    out = teacher._motion(NS(array=np.asarray), built, NS(command=u), gait, mover, support, held,
                          domain, material, probe, audit, observer)
    n = 860 if fault_tick is None else fault_tick
    assert out["fault"] == ("timeout" if fault_tick is not None else "")
    assert out["rows"].shape == (n+1,59) and out["write"].shape == (n,19)
    assert out["source"].shape == (n,7) and out["motor"].shape == (n,36)
    assert np.array_equal(out["rows"][:,56:],u[:n+1])
    assert np.array_equal(np.asarray(commands).reshape(-1,3),u[:n])
    assert ticks == list(range(1,n+1)) and samples == list(range(n+1))
    assert order == [op for k in range(n) for op in
                     ("write", "audit", "moving" if k%2 else "physics", "contact", "capture", "restore")]
