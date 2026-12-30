"""Screen D100 release paths in parallel with no transport or hardware.

Run inside the demo Sim environment with a validated NxTx4 command array on
stdin. A coarse pose/clearance trace screens candidates. Only the unbatched
DemoEvaluation, with every contact sample, may support a runtime verdict.
"""
import base64
from hashlib import sha256
import io
from pathlib import Path
import sys
import time

import numpy as np


def read_report(path):
    line = next(s for s in Path(path).read_bytes().splitlines() if s.startswith(b"D100_TRACE "))
    return dict(np.load(io.BytesIO(base64.b64decode(line.split()[1])), allow_pickle=False))


def run():
    import genesis as gs
    import torch
    from elesim_protocol.exhibition import D100_XY
    from elesim_sim.robot.arm.actuation import configure_position_gains
    from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
    from elesim_sim.simulation.materials import apply_link_friction
    from elesim_sim.simulation.physics_options import rigid_options, urdf_options
    from elesim_sim.simulation.grasp_metrics import cylinder_clearance
    from elesim_sim.simulation.hold_evaluation import HoldEvaluation
    from elesim_sim.simulation.contact_metrics import arm_contact_fault_mask

    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as data:
        commands, offsets, stride = data["commands"], data["offsets"], int(data["stride"])
        free, warmup = bool(data["free"]), int(data["warmup"])
    n, steps, dim = commands.shape
    if dim != 4 or n > 1024 or steps > 6000 or not np.isfinite(commands).all():
        raise ValueError("Invalid release screen input")
    urdf = Path("/opt/elesim/data/models/assemblies/zed-mini/robot.physics.urdf")
    if (sha256(urdf.read_bytes()).hexdigest() !=
            "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157"
            or gs.__version__ != "1.4.5"):
        raise ValueError("Unexpected D100 assembly or engine")
    start = time.monotonic()
    gs.init(backend=gs.gpu, logging_level="warning", seed=71)
    print("D100", gs.__version__, torch.cuda.get_device_name(0), n, steps, flush=True)
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=.01, substeps=4),
                     rigid_options=gs.options.RigidOptions(constraint_solver=gs.constraint_solver.Newton,
                                                          **rigid_options()), show_viewer=False)
    floor = scene.add_entity(gs.morphs.Plane())
    robot = scene.add_entity(gs.morphs.URDF(file=str(urdf), fixed=not free, pos=(0., 0., .32),
                             merge_fixed_links=False, visualization=False, **urdf_options()))
    obj = scene.add_entity(gs.morphs.Cylinder(radius=.05, height=1.1, pos=(2., 2., .55), fixed=False),
                           material=gs.materials.Rigid(rho=.3/(np.pi*.05**2*1.1), friction=.01))
    scene.build(n_envs=n, env_spacing=(3., 3.), center_envs_at_origin=False)
    floor.set_friction(.01)
    apply_link_friction(robot, arm=.5, feet=.8)
    print("built", time.monotonic()-start, flush=True)

    def tensor(a):
        return torch.as_tensor(a, device=gs.device, dtype=gs.tc_float).contiguous()

    def indices(names):
        return [int(np.asarray(robot.get_joint(name).dofs_idx_local).item()) for name in names]

    legs = indices(GO2_STAND_Q)
    stand = tensor(np.tile(list(GO2_STAND_Q.values()), (n, 1)))
    robot.set_dofs_position(stand, dofs_idx_local=legs)
    robot.set_dofs_kp(np.full(12, 90.), dofs_idx_local=legs)
    robot.set_dofs_kv(np.full(12, 6.), dofs_idx_local=legs)
    robot.control_dofs_position(stand, dofs_idx_local=legs)
    topology = HoldEvaluation()
    topology.reset("screen")
    topology._prepare_topology(robot, obj)
    dofs = indices(topology.joint_names + ("j_gripper_base_claw_left", "j_gripper_base_claw_right"))
    configure_position_gains(robot, dofs, [dofs[0], *dofs[-2:]])
    positions = tensor(np.asarray([*D100_XY, .55])+offsets)
    targets = torch.zeros((steps,n,14), dtype=gs.tc_float, device=gs.device)
    targets[..., :12] = tensor(commands.transpose(1,0,2)[..., [0,1]+[2]*5+[3]*5])
    robot.set_dofs_position(targets[0], dofs_idx_local=dofs)
    for _ in range(warmup):
        robot.control_dofs_position(targets[0], dofs_idx_local=dofs)
        scene.step()
    obj.set_pos(positions)
    obj.zero_all_dofs_velocity()
    roles = torch.as_tensor(topology.roles, device=gs.device)
    objects = torch.as_tensor(topology.objects, device=gs.device)
    rules = tuple(torch.as_tensor(t, device=gs.device) for t in topology.pair_rules)
    pose, step = [], []
    for k, target in enumerate(targets):
        robot.control_dofs_position(target, dofs_idx_local=dofs)
        scene.step()
        if k % 500 == 0:
            print("step", k, round(time.monotonic()-start,2), flush=True)
        if k % stride and k < steps-1:
            continue
        xyz, quat = obj.get_pos(), obj.get_quat()
        j = robot.get_dofs_position(dofs_idx_local=dofs[:12])
        seg = j[:, 2:].reshape(n,2,5)
        spread = (seg.amax(dim=-1)-seg.amin(dim=-1)).amax(dim=1)
        actual = torch.cat((j[:,:2], seg.mean(dim=-1)), dim=1)
        rc = robot.get_contacts(exclude_self_contact=False, is_padded=True)
        fault = arm_contact_fault_mask(rc, roles, objects, topology.assembly_pairs, xp=torch, pair_rules=rules)
        a, b = [rc[key].clamp(0,len(roles)-1) for key in ("link_a","link_b")]
        on_arm = (objects[a] | objects[b]) & rc["valid_mask"]
        force = torch.linalg.vector_norm(rc["force_a"], dim=-1)
        peak = (on_arm * force).amax(dim=-1)
        tilt = torch.rad2deg(torch.acos(torch.clamp(1-2*(quat[:,1:3]**2).sum(-1),-1.,1.)))
        clearance = cylinder_clearance(xyz,quat,.05,1.1,torch)
        readings = torch.stack((tilt, clearance, spread, fault.any(-1), peak), dim=1)
        pose.append(torch.cat((xyz, quat, readings, actual), dim=1))
        step.append(k)
    buf=io.BytesIO()
    np.savez_compressed(buf, step=step, pose=torch.stack(pose, dim=1).cpu().numpy(), offsets=offsets)
    print("D100_TRACE", base64.b64encode(buf.getvalue()).decode("ascii"), flush=True)
    print("done", time.monotonic()-start, flush=True)


if __name__ == "__main__":
    run()
