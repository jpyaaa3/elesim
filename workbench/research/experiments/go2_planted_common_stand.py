"""Replay the canonical learned lateral placement from a shared, level Home start."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation
import go2_flat_ab as ab
from go2_cts_rollout import Plant, foot_sample
from go2_stand_trajectory import STAND_Q


SWAP = [1, 0, 3, 2]
HOME_SHIFT_SCALE = 0.1484
CONTROL_TICKS = 450
RAMP_TICKS = 50


def mirror(goal):
    joints = goal.reshape(-1, 3, 4)
    signs = np.array([-1., 1., 1.])[None, :, None]
    return (joints[:, :, SWAP] * signs).reshape(goal.shape)


def canonical_goals(actor, scale):
    # Evaluate the learned displacement on an ideally tracked 1 s leftward ramp.
    context = torch.zeros(CONTROL_TICKS, 45)
    context[:, 3] = context[:, 6] = 1
    context[:, 20] = context[:, 44] = .025
    fraction = torch.arange(1, CONTROL_TICKS + 1).clamp(max=RAMP_TICKS) / RAMP_TICKS
    context[:, 21] = fraction
    context[:, 5] = (1 - fraction) * .025
    with torch.no_grad():
        action = actor(torch.zeros(CONTROL_TICKS, 5, 45), context)
    offset = .25 * action.numpy()[:, ab.JOINT_ORDER]
    return STAND_Q + scale * offset


def replay(actor, out, urdf, encoder, scale=HOME_SHIFT_SCALE):
    plant = Plant(1, physics_seed=83)
    plant.qpos[1] = plant.qpos[0]
    plant.targets[1] = plant.targets[0]
    plant.reset()
    goals = canonical_goals(actor, scale)
    for setter,gain in [(plant.robot.set_dofs_kp,90.),(plant.robot.set_dofs_kv,6.)]:
        setter(np.full(12,gain),dofs_idx_local=plant.legs)
    plant.robot.control_dofs_position(np.tile(STAND_Q,(2,1)),dofs_idx_local=plant.legs)
    for _ in range(250):plant.scene.step()
    # Define the common simulation initial state once, before advancing physics.
    # Keep the settled support height, pitch and arm configuration.
    qpos=plant.robot.get_qpos().cpu().numpy().copy()
    qpos[1]=qpos[0]
    pitch=Rotation.from_quat(qpos[0,[4,5,6,3]]).as_euler('xyz')[1]
    qpos[:,3:7]=Rotation.from_euler('y',pitch).as_quat()[[3,0,1,2]]
    ids=np.array(plant.legs)+1  # floating base has 7 positions and 6 velocities
    qpos[:,ids]=.5*(qpos[:,ids]+mirror(qpos[:,ids]))
    plant.robot.set_qpos(qpos)
    plant.robot.set_dofs_velocity(np.zeros_like(plant.robot.get_dofs_velocity().cpu().numpy()))
    initial_q=plant.robot.get_qpos().cpu().numpy().copy()
    initial_v=plant.robot.get_dofs_velocity().cpu().numpy().copy()
    np.testing.assert_array_equal(initial_q[0],initial_q[1])
    np.testing.assert_array_equal(initial_v,0.)
    np.testing.assert_array_equal(initial_q[:,ids],mirror(initial_q[:,ids]))
    anchor,_=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
    np.testing.assert_array_equal(anchor[0],anchor[1])
    target=np.stack((goals,mirror(goals)),axis=1)
    states=[];feet=[];loads=[];xyz=[];quats=[]
    for k in range(len(target)+1):
        pos,quat,_,vel,omega=plant.state()
        states.append(np.column_stack((pos,quat,vel,omega)))
        xyz.append(plant.robot.get_links_pos().cpu().numpy().copy())
        quats.append(plant.robot.get_links_quat().cpu().numpy().copy())
        if k==len(target):break
        np.testing.assert_array_equal(target[k,1],mirror(target[k,0]))
        plant.robot.control_dofs_position(target[k],dofs_idx_local=plant.legs)
        for _ in range(2):
            plant.scene.step()
            f,l=foot_sample(plant.robot,plant.scene.entities[0],plant.feet)
            feet.append(f[:,:,:2]);loads.append(l)
    state=np.array(states);disp=state[:,:,:2]-state[0,:,:2]
    along=1000*disp[:,:,1]*[1,-1]
    slip=1000*np.linalg.norm(np.array(feet)-anchor[None,:,:,:2],axis=-1)
    result=dict(final_mm=along[-1].tolist(),peak_foot_mm=slip.max((0,2)).tolist(),
                max_lr_path_gap_mm=float(abs(along[:,0]-along[:,1]).max()),
                min_load_N=np.min(loads,axis=(0,2)).tolist(),
                lost_ticks=(np.array(loads)<=1).any(2).sum(0).tolist(),
                start_roll_deg=0.,start_lateral_velocity=0.,joint_target_mirror_error_rad=0.,scale=scale)
    print(result,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'result.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(out/'trace.npz',state=state,feet=feet,loads=loads,start_q=initial_q,start_v=initial_v,
                        anchor=anchor,goals=target)
    if encoder:
        from go2_planted_shift_replay import render
        render(out/'realtime.mp4',urdf,encoder,SimpleNamespace(robot=plant.robot,xyz=xyz,quats=quats),
               {'state':state},along,slip,('Left   +25 mm','Mirrored right   -25 mm'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actor',type=Path);p.add_argument('out',type=Path);p.add_argument('urdf',type=Path)
    p.add_argument('--encoder');p.add_argument('--scale',type=float,default=HOME_SHIFT_SCALE)
    a=p.parse_args();torch.set_num_threads(1)
    replay(torch.jit.load(str(a.actor),map_location='cpu').eval(),a.out,a.urdf,a.encoder,a.scale)
