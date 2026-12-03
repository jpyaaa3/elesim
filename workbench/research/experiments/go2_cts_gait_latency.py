"""Time the complete lateral control tick using the existing synchronized MPC benchmark."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab
from go2_cts_actor import CTSHistory
from workbench.research.experiments.go2_flat_latency import measure


class LateralController:
    def __init__(self, directory, base):
        self.actor = torch.jit.load(str(directory/'actor.pt')).eval()
        self.base = torch.jit.load(str(base)).eval()
        self.config = json.loads((directory/'contract.json').read_text())

    def reset(self):
        self.history = CTSHistory(1)

    def step(self, resources, command, tick):
        _, robot, legs, names, arms, _, _ = resources
        quat = ab.array(robot.get_quat())
        inverse = Rotation.from_quat(quat[[1,2,3,0]]).inv()
        cmd = np.array(command)
        task = torch.tensor([[0.,1.,0.,0.,0.,0.]])
        if tick >= 100:
            pos = ab.array(robot.get_pos())[:2]
            if tick == 100:
                self.origin = pos.copy()
                w,x,y,z = quat
                yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
                self.forward = np.array([np.cos(yaw),np.sin(yaw)])
                self.left = np.array([-self.forward[1],self.forward[0]])
                roll = ab.array(robot.get_dofs_position(dofs_idx_local=[arms[names.index('j_housing_wedge')]]))[0]
                self.roll = task.new_tensor([[roll]])
                self.cross_gain = self.config['params_home_capture'][int(roll<-.75)][0]
            if tick in (100,400):
                self.cross_origin = pos.copy()
            vx = inverse.apply(ab.array(robot.get_vel()))[0]
            cmd[0] = np.clip(-self.cross_gain*((pos-self.cross_origin)@self.forward)
                             - self.config['requires_cross_track_velocity_damping']*vx,-.2,.2)
            elapsed = (tick-100)*.02 if tick<400 else -1.
            if tick<400:
                task[0,5] = float(cmd[1]*elapsed-(pos-self.origin)@self.left)
        omega = inverse.apply(ab.array(robot.get_ang()))
        q = ab.array(robot.get_dofs_position(dofs_idx_local=legs))
        dq = ab.array(robot.get_dofs_velocity(dofs_idx_local=legs))
        obs = np.r_[omega*.25,inverse.apply([0,0,-1]),cmd*[2,2,.25],
                    (q-ab.REF)[ab.LEG_ORDER],dq[ab.LEG_ORDER]*.05]
        frames = self.history.append(task.new_tensor(obs.reshape(1,-1)))
        if tick<100:
            action = self.base(frames,task)
        else:
            action = self.actor(frames,task,self.roll,torch.tensor([[elapsed]],dtype=torch.float64))
        self.history.applied(action)
        return action.numpy().reshape(12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports', type=Path)
    parser.add_argument('left_base', type=Path)
    parser.add_argument('right_base', type=Path)
    args = parser.parse_args()
    resources = ab.build_scene()
    actors = [LateralController(args.exports/'left',args.left_base),
              LateralController(args.exports/'right-fixed',args.right_base)]
    assert [a.config['speed_m_s'] for a in actors]==[.05,-.05]
    for method in ('mpc','gait'):
        measure(resources,actors[0],method,'home',0,None,lateral_speed=.05)
    with Path('ticks.csv').open('x',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('method','posture','case','tick','vx','vy','wz','control_ns','physics_ns'))
        for i,pose in enumerate(ab.POSES):
            for j,actor in enumerate(actors):
                speed = actor.config['speed_m_s']
                for method in (('mpc','gait') if (i+j)%2==0 else ('gait','mpc')):
                    trace = []
                    measure(resources,actor,method,pose,j,writer,lateral_speed=speed,trace=trace)
                    out.flush()
                    np.save(f'{pose}-{j}-{method}.npy',np.asarray(trace))
                    print(pose,speed,method,flush=True)


if __name__=='__main__':
    main()
