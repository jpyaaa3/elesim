"""Replay the sampled compound Pilot parking commands through the existing MPC fallback."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab


def schedule(samples):
    with samples.open() as source:
        rows = list(csv.DictReader(source))
    times = np.array([float(r['host_sim_time_s']) for r in rows])
    times -= times[0]
    if len(times)<2 or np.any(np.diff(times)<0):
        raise ValueError('Pilot samples must be ordered by Sim time')
    commands = np.array([[float(r[k]) for k in ('vx','vy','yaw_rate')] for r in rows])
    if np.any(np.count_nonzero(commands,axis=1)==1):
        raise ValueError('This replay expects the compound parking capture and its zero holds')
    tick = np.arange(int(np.ceil(times[-1]/.02))+1)*.02
    source_idx = np.searchsorted(times,tick+1e-9,side='right')-1
    return commands[source_idx],np.array([int(r['source_line']) for r in rows])[source_idx]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples',type=Path)
    args=parser.parse_args()
    cmd,lines = schedule(args.samples)
    resources=ab.build_scene()
    scene,robot,legs,_,_,mpc,_=resources
    # move_grasp in this capture uses Home with the arm locked by the Pilot.
    ab.reset_case(*resources,ab.POSES['home'])
    commands=np.vstack((np.zeros((100,3)),cmd,np.zeros((150,3))))
    states,stages=[],[]
    for command in commands:
        pos,quat=ab.array(robot.get_pos()),ab.array(robot.get_quat())
        body=Rotation.from_quat(quat[[1,2,3,0]]).inv()
        states.append(np.r_[pos,quat,body.apply(ab.array(robot.get_vel())),
                            body.apply(ab.array(robot.get_ang())),command,
                            ab.array(robot.get_dofs_position(dofs_idx_local=legs))])
        stages.append(mpc.locomotion_stage)
        mpc.set_planar_velocity(*command)
        for _ in range(2):
            mpc.step()
            scene.step()
            mpc.capture_physics_contacts()
        if mpc.fault_reason:
            break
    states=np.stack(states)
    np.savez_compressed('parking.npz',trace=states,stages=stages,dt=.02,
                        source_lines=np.r_[np.full(100,-1),lines,np.full(150,-1)][:len(states)])
    result=dict(reconstruction='zero-order hold of UI-sampled Pilot commands',
                rows=len(states),expected_rows=len(commands),fault=mpc.fault_reason,
                compound_ticks=int((np.count_nonzero(states[:,13:16],axis=1)>1).sum()),
                source='move_grasp / base_execution / pilot_command_body_vx_vy_yaw_rate',
                min_z_m=float(states[:,2].min()))
    if len(states)==len(commands):
        stop=100+len(cmd)
        result['stop_mm']=float(1000*np.linalg.norm(states[stop:,:2]-states[stop,:2],axis=1).max())
    Path('parking.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=='__main__':
    main()
