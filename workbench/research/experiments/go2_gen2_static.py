"""Static load metrology and horizontal sliding calibration in an isolated scene."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import json
import shutil

import numpy as np
from scipy.spatial.transform import Rotation


def check_xml(raw, case):
    new = case["robot_xml"].encode()
    report = case["expected"]
    if (sha256(raw).hexdigest()!=report["source_sha256"]
            or sha256(new).hexdigest()!=report["model_sha256"]):
        raise ValueError("unexpected source assembly or payload")
    before, after = ET.fromstring(raw), ET.fromstring(new)
    for tree in (before,after):
        link = tree.find("./link[@name='gripper_base']")
        link.remove(link.find("inertial"))
    if ET.tostring(before)!=ET.tostring(after):
        raise ValueError("changes outside gripper inertia")
    return new


def describe(robot, ab):
    links = sorted(robot.links,key=lambda l:l.idx_local)
    mass = ab.array(robot.get_links_mass()).reshape(-1)
    live = ab.array(robot.get_links_inertia()).reshape(-1,3,3)
    centers, tensors = [], []
    for i,l in enumerate(links):
        if l.idx_local != i:
            raise ValueError("non-contiguous inertial data")
        d = l.desc
        p = getattr(d,"inertial_pos",None)
        q = getattr(d,"inertial_quat",None)
        mat = getattr(d,"inertia",None)
        R = np.eye(3) if q is None else Rotation.from_quat(np.asarray(q).reshape(4)[[1,2,3,0]]).as_matrix()
        centers.append(np.zeros(3) if p is None and not mass[i] else
                       np.full(3,np.nan) if p is None else np.asarray(p).reshape(3))
        tensors.append(np.zeros((3,3)) if mat is None and not mass[i] else
                       np.full((3,3),np.nan) if mat is None else R @ np.asarray(mat).reshape(3,3) @ R.T)
    return dict(links=[l.name for l in links],mass=mass,live=live,centers=centers,tensors=tensors)


def acquire(ab, cfg, case, out):
    from elesim_sim.runtime import SimMover
    from go2_compound_boot import build_independent, FEET, _forces, read_foot_friction, set_foot_friction
    resources = build_independent(ab,cfg)
    scene,robot,legs,names,arms,servo,initial = resources
    feet = [robot.get_link(name) for name in FEET]
    info = describe(robot,ab)
    info["arm_names"] = names
    print("LIVE_MASS",float(info["mass"].sum()),flush=True)
    if "moving_probes" in case:
        from go2_gen2_moving import acquire as acquire_motion
        return acquire_motion(ab,cfg,case,out,resources,info)
    held = "static_pose" in case
    home = case.get("static_pose",ab.POSES["home"])
    if held:
        path = np.tile(home,(case["settle"],1)).astype("<f8")
        if sha256(path.tobytes()).hexdigest()!=case["certificate"]["path_sha256"]:
            raise ValueError("mismatched held posture")
    held_samples = []
    torch, device = ab.torch, robot.get_pos().device
    ids = torch.tensor([f.idx for f in feet],device=device,dtype=torch.int32)
    ramp = np.repeat(np.arange(0.,101.,2.),3)
    probe = case.get("support_probe", False)
    if held or probe:
        ramp = np.zeros(0)  # No extra perturbation during the attachment-only contrast.
    force = np.zeros((len(ramp),4,3))
    force[:,:,0] = ramp[:,None]*[1,1,-1,-1]
    wrenches = torch.as_tensor(force,device=device,dtype=torch.float32)
    samples, poses, quats, rest, materials, after, reaction, positions, initial_states = ([] for _ in range(9))
    logs = {}
    slip = case.get("slip_probe", False)
    if slip:
        if held or probe or case["expected"]["payload"]["mass_kg"]:
            raise ValueError("unregistered friction probe")
        logs = dict(foot_quats=[], foot_origin=[], pre_materials=[])
        foot_ids = [l.idx_local for l in feet]
    if probe:
        if __package__:
            from .go2_gen2_support import StaticSupport
        else:
            from go2_gen2_support import StaticSupport
        support = StaticSupport(case["robot_xml"], info)
        logs = dict(efforts=[], arm_before=[], arm_after=[], stationary=[], sim_time=[])
    for mode, mu in enumerate(case["friction"]):
        ab.reset_case(*resources,home)
        set_foot_friction(robot,.8)
        mover = SimMover(robot,cfg.sim_param,cfg.joint_limit,10,5,linear_joint_name="j_plate_housing",
                         roll_joint_name="j_housing_wedge",bend_joint_names=["j_wedge_node0"]+
                         [f"j_node{i}_node{i+1}" for i in range(9)],control_mode="ideal",mapping_cfg=cfg.mapping_config)
        mover.set_4dof_instant(*home)
        robot.control_dofs_force(np.zeros(len(arms)),dofs_idx_local=arms)
        body, xyz, quat, foot = [],[],[],[]
        for k in range(case["settle"]):
            if probe and mode:
                mover.set_4dof_instant(*home)
                effort = support.effort(ab.array(robot.get_links_pos()).reshape(-1,3),
                                         ab.array(robot.get_links_quat()).reshape(-1,4))
                if mode == 1:
                    effort.fill(0.)
                robot.control_dofs_force(effort,dofs_idx_local=arms)
            else:
                mover.control_4dof(*home)
            if probe:
                logs["efforts"].append(effort.copy() if mode else np.zeros(len(arms)))
                logs["stationary"].append(getattr(mover,"_stationary_hold",False))
                logs["arm_before"].append(ab.array(robot.get_dofs_position(dofs_idx_local=arms)).copy())
                logs["sim_time"].append((k+1)*.01)
            servo.step()
            scene.step()
            if probe:
                logs["arm_after"].append(ab.array(robot.get_dofs_position(dofs_idx_local=arms)).copy())
            if held:
                held_samples.append(np.r_[ab.array(robot.get_dofs_position(dofs_idx_local=arms)),
                                           ab.array(robot.get_links_pos()),ab.array(robot.get_links_quat())])
            if k>=case["settle"]-case["window"]:
                body.append(np.r_[ab.array(robot.get_vel()).ravel(),ab.array(robot.get_ang()).ravel()])
                xyz.append(ab.array(robot.get_links_pos()).reshape(-1,3).copy())
                quat.append(ab.array(robot.get_links_quat()).reshape(-1,4).copy())
                foot.append(_forces(robot,ab.trial_floor,feet))
            mover.reapply_last_kinematic_pose()
        if probe and getattr(mover,"_stationary_hold",False):
            mover.set_4dof_instant(*home)
        samples.append(body)
        poses.append(xyz)
        quats.append(quat)
        rest.append(foot)
        initial_states.append(np.r_[ab.array(robot.get_qpos()).ravel(),ab.array(robot.get_dofs_velocity()).ravel()])
        if slip:
            logs["pre_materials"].append(read_foot_friction(robot,.8))
            logs["foot_origin"].append(ab.array(robot.get_links_pos(links_idx_local=foot_ids)).reshape(4,3).copy())
            logs["foot_quats"].append(ab.array(robot.get_links_quat(links_idx_local=foot_ids)).reshape(4,4).copy())
        materials.append(set_foot_friction(robot,.8,mu/.8))
        f, x = [], []
        for value in wrenches:
            mover.control_4dof(*home)
            servo.step()
            scene.sim.rigid_solver.apply_links_external_wrench(force=value,links_idx=ids,local=False)
            scene.step()
            f.append(_forces(robot,ab.trial_floor,feet))
            if slip:
                logs["foot_quats"].append(ab.array(robot.get_links_quat(links_idx_local=foot_ids)).reshape(4,4).copy())
            x.append(ab.array(robot.get_links_pos(links_idx_local=[l.idx_local for l in feet])).reshape(4,3).copy())
            mover.reapply_last_kinematic_pose()
        after.append(read_foot_friction(robot,mu))
        reaction.append(f)
        positions.append(x)
        print("STATIC",mu,np.abs(np.array(foot)[:,:,2]).sum(1).mean(),flush=True)
    np.savez_compressed(out/(case["name"]+".npz"),**info,**logs,case=json.dumps(case),attempts=servo.attempts,
                        held_samples=held_samples,samples=samples,poses=poses,quats=quats,rest=rest,initial_states=initial_states,
                        materials=materials,after=after,force=force,reaction=reaction,positions=positions)


def run(case,out,cfg):
    import go2_flat_ab as ab
    out.mkdir(exist_ok=True,parents=True)
    origin = ab.MODEL
    raw = (origin/"robot.physics.urdf").read_bytes()
    if sha256(raw).hexdigest()!=ab.URDF_HASH:
        raise ValueError("installed model mismatch")
    new = check_xml(raw,case)
    with TemporaryDirectory(dir=out.parent,prefix="private-plant-") as tmp:
        private = Path(tmp)/"assembly"
        shutil.copytree(origin,private)
        (private/"robot.physics.urdf").write_bytes(new)
        ab.MODEL,ab.URDF_HASH = private,sha256(new).hexdigest()
        try:
            acquire(ab,cfg,case,out)
        finally:
            ab.MODEL,ab.URDF_HASH = origin,sha256(raw).hexdigest()
