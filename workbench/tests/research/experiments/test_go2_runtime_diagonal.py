"""Check the installed single-robot equations against the frozen batch evaluator."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.mark.parametrize("vx,vy", [(.8,.35), (.8,-.35), (-.8,.35), (-.8,-.35)])
def test_diagonal_motor_outputs_match_transfer(monkeypatch, vx, vy):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[4]
    for folder in ("analysis", "experiments"):
        monkeypatch.syspath_prepend(str(root/"workbench/research"/folder))
    from go2_diagonal_replay_policy import load_brake
    from go2_diagonal_mirror import DiagonalPolicy
    from elesim_sim.robot.go2.home_gait.controller import ROOT, Sample
    from elesim_sim.robot.go2.home_gait.diagonal import predict, BrakeFeedback
    from elesim_sim.robot.go2.home_gait.diagonal_brake import DiagonalBrake
    from elesim_sim.robot.go2.home_gait.equations import JOINT_ORDER

    ref_path = ROOT/'loaded_stand.npz'
    actor_path = ROOT/'diagonal_cts.pt'
    brake_path = ROOT/'diagonal_brake.npz'
    with np.load(ref_path) as data:
        ref = dict(data)
    goal = np.array([[vx,vy]])
    rng = np.random.default_rng(210)
    vel = np.array([[vx,vy,.02]])
    inv = Rotation.from_euler('xyz', [[.01,.02,-.08]]).inv()
    pos = ref['body'][None].copy()
    feet = inv.inv().apply(ref['feet'])[None] + pos
    sample = Sample(pos, inv, inv.inv().apply(vel), np.array([[.01,.02,.04]]),
                    ref['joints'][None].copy(), rng.normal(size=(1,12)), feet, np.full((1,4),50.))
    gait = SimpleNamespace(frames=np.zeros((1,5,45),np.float32),action=np.zeros((1,12)),
                           diagonal_actor=torch.jit.load(str(actor_path)).eval())
    actor = DiagonalPolicy(actor_path)
    for _ in range(12):
        cmd = np.array([[vx,vy,0.]])
        predict(gait,sample,cmd,vy < 0)
        expected = actor.action(torch.from_numpy(gait.frames),torch.tensor([vy < 0])).numpy()
        np.testing.assert_allclose(gait.action,expected,atol=2e-6,rtol=0)

    links = [SimpleNamespace(idx_local=i) for i in range(4)]
    jac = torch.from_numpy(rng.normal(scale=.1,size=(4,1,6,18)))
    full = torch.from_numpy(rng.normal(size=(1,18)))
    torque = []
    robot = SimpleNamespace(get_ang=lambda:torch.from_numpy(inv.inv().apply(sample.omega)),
        get_links_vel=lambda **kw:torch.zeros(1,4,3),
        get_jacobian=lambda foot,offset:jac[foot.idx_local], get_dofs_velocity=lambda **kw:full,
        get_mass_mat=lambda **kw:torch.eye(18)[None],
        set_dofs_kp=lambda *a,**kw:None,set_dofs_kv=lambda *a,**kw:None,
        control_dofs_force=lambda value,**kw:torque.append(value.copy()),
        control_dofs_position=lambda value,**kw:torque.append(ref['kp']*(value-sample.q)-ref['kd']*sample.dq))
    gait.robot, gait.feet, gait.foot_ids, gait.indices = robot, links, list(range(4)), np.arange(6,18)
    plant = SimpleNamespace(robot=robot, feet=links, legs=gait.indices[JOINT_ORDER])
    reference = load_brake(brake_path, ref_path, goal)
    reference.attach(plant,goal,np.zeros(1),np.zeros(1))
    with np.load(brake_path) as data:
        actual = DiagonalBrake(ref,dict(data),goal)
    for tick in range(150):
        t = np.array([tick*.01])
        reference.log['feet'].append(feet)
        reference.log['load'].append(sample.loads)
        reference.log['vel'].append(vel)
        reference.log['rpy'].append(sample.rpy)
        demand = 20*(gait.cts-sample.q)-.5*sample.dq
        args = (t,sample.q,sample.dq,pos,inv,feet,sample.loads,vel,np.zeros(1),demand)
        reference.finish(plant,*args)
        output = actual.finish(BrakeFeedback(gait,sample),*args)
        np.testing.assert_allclose(output,torque[-1],atol=2e-5,rtol=0,err_msg=f'tick {tick}')
