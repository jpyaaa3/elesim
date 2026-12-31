"""Measure loaded Home Stand through the Sim sport command and its ordinary idle owner."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab


def measure(output):
    scene, robot, legs, names, arms, controller, initial = setup = ab.build_scene()
    ab.reset_case(*setup, ab.POSES['home'])
    feet = [robot.get_link(leg + '_foot') for leg in ('FL','FR','RL','RR')]
    # The sport transition uses wall time. Tie just that clock to physics time.
    with patch('elesim_sim.runtime.time.perf_counter', side_effect=lambda: tick * .01):
        tick = 0
        if not controller.apply_sport_pose('stand'):
            raise RuntimeError('Stand command rejected')
        trace = []
        support = []
        speeds = []
        for tick in range(401):
            controller.step()
            scene.step()
            body = ab.array(robot.get_pos())
            rot = Rotation.from_quat(ab.array(robot.get_quat())[[1,2,3,0]])
            centers = [ab.array(f.get_pos()) + Rotation.from_quat(
                ab.array(f.get_quat())[[1,2,3,0]]).apply([-.002,0,0]) for f in feet]
            raw=robot.get_contacts(with_entity=scene.entities[0],is_padded=True)
            normal=raw['force_a'][...,2].abs()*raw['valid_mask']
            support.append([float((normal*((raw['link_a']==foot.idx)|(raw['link_b']==foot.idx))).sum()) for foot in feet])
            speeds.append(ab.array(robot.get_vel()).copy())
            angles = ab.array(robot.get_dofs_position(dofs_idx_local=legs))
            trace.append(np.r_[body,rot.as_euler('xyz'),rot.inv().apply(centers-body).ravel(),angles])
    samples = np.asarray(trace)
    nominal = np.median(samples[-101:],axis=0)
    support=np.asarray(support)
    speeds=np.asarray(speeds)
    if (support[-101:]<=1).any() or np.linalg.norm(speeds[-101:,:2],axis=1).max()>.03:
        raise RuntimeError('Nominal Home Stand did not hold four contacts at rest for 1 second')
    if np.linalg.norm(samples[-101:,:2]-samples[-101,:2],axis=1).max()>.01:
        raise RuntimeError('Nominal Home Stand moved more than 1 cm during calibration')
    output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,trace=samples,loads=support,speeds=speeds,body=nominal[:3],rpy=nominal[3:6],
                        feet=nominal[6:18].reshape(4,3),joints=nominal[18:],
                        kp=ab.array(robot.get_dofs_kp(dofs_idx_local=legs)),
                        kd=ab.array(robot.get_dofs_kv(dofs_idx_local=legs)),
                        support_torque=ab.array(robot.get_dofs_control_force(dofs_idx_local=legs)))
    print('height, orientation, foot/joint excursion',nominal[:6],
          np.ptp(samples[-101:,6:18],axis=0).max(),np.ptp(samples[-101:,18:],axis=0).max())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path)
    measure(cli.parse_args().output)
