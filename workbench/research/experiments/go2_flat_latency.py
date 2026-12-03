"""Compare installed walking controllers over equal 20 ms closed-loop windows."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import go2_flat_ab as ab


def timestamp():
    # Attribute completed GPU work to the segment that submitted it.
    torch.cuda.synchronize()
    return perf_counter_ns()


def measure(resources, policy, method, posture, case, writer, *, lateral_speed=None, trace=None):
    scene, robot, legs, _, _, mpc, _ = resources
    ab.reset_case(*resources, ab.POSES[posture])
    policy.reset()
    previous = np.zeros(12)
    for tick in range(650):
        cmd = ab.COMMANDS[case] if 100 <= tick < 400 else (0, 0, 0)
        if case == 12 and 100 <= tick < 500:
            cmd = ab.TRANSITION[(tick-100)//100]
        if lateral_speed is not None:
            cmd = (0., lateral_speed if 100 <= tick < 400 else 0., 0.)
        if trace is not None:
            trace.append(np.r_[ab.array(robot.get_pos()),ab.array(robot.get_quat()),cmd])
        start = timestamp()
        if method == 'gait':
            previous = policy.step(resources, cmd, tick)
            goal = ab.REF + .25 * previous[ab.JOINT_ORDER]
        elif method == 'cts':
            q = ab.array(robot.get_quat())
            inverse = Rotation.from_quat(q[[1, 2, 3, 0]]).inv()
            omega = inverse.apply(ab.array(robot.get_ang()))
            joints = ab.array(robot.get_dofs_position(dofs_idx_local=legs))
            rates = ab.array(robot.get_dofs_velocity(dofs_idx_local=legs))
            obs = np.r_[omega*.25, inverse.apply([0, 0, -1]), np.array(cmd)*[2, 2, .25],
                        (joints-ab.REF)[ab.LEG_ORDER], rates[ab.LEG_ORDER]*.05, previous]
            previous = policy(torch.from_numpy(obs.astype('f')).unsqueeze(0)).numpy().reshape(12)
            goal = ab.REF + .25 * previous[ab.JOINT_ORDER]
        else:
            mpc.set_planar_velocity(*cmd)
        physics = 0
        for _ in range(2):
            if method in ('cts','gait'):
                rates = ab.array(robot.get_dofs_velocity(dofs_idx_local=legs))
                joints = ab.array(robot.get_dofs_position(dofs_idx_local=legs))
                torque = 20*(goal-joints) - .5*rates
                lower = np.clip(23.5*(-1-rates/30), -23.5, 0)
                upper = np.clip(23.5*(1-rates/30), 0, 23.5)
                robot.control_dofs_force(np.clip(torque, lower, upper), dofs_idx_local=legs)
            else:
                mpc.step()
            before = timestamp()
            scene.step()
            after = timestamp()
            physics += after - before
            if method == 'mpc':
                mpc.capture_physics_contacts()
        end = timestamp()
        if method in ('cts','gait') and not np.isfinite(previous).all():
            raise RuntimeError('Nonfinite CTS output')
        if method == 'mpc' and mpc.fault_reason:
            raise RuntimeError(mpc.fault_reason)
        if writer is not None:
            writer.writerow((method, posture, case, tick, *cmd, end-start-physics, physics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('policy', type=Path)
    args = parser.parse_args()
    assert sha256(args.policy.read_bytes()).hexdigest() == ab.FILES['cts'][1]
    resources = ab.build_scene()
    policy = torch.jit.load(str(args.policy), map_location='cpu').eval()
    for method in ('mpc', 'cts'):
        measure(resources, policy, method, 'home', 4, None)
    with open('ticks.csv', 'x', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(('method', 'posture', 'case', 'tick', 'vx', 'vy', 'wz',
                         'control_ns', 'physics_ns'))
        for pose_idx, posture in enumerate(ab.POSES):
            for case in range(len(ab.COMMANDS)):
                methods = ('mpc', 'cts') if (case+pose_idx)%2 == 0 else ('cts', 'mpc')
                for method in methods:
                    measure(resources, policy, method, posture, case, writer)
                    out.flush()
                    print(method, posture, case, flush=True)


if __name__ == '__main__':
    main()
