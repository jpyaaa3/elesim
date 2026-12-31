"""Paired replay of the exact mirrored left actuator commands after a diagonal stop.

This is a matched-start transfer experiment. The stop tables are keyed by the
left trial's departure condition, so this runner is not a state-based selector.
"""
import argparse
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as impulse
from go2_diagonal_mirror import replay
from go2_diagonal_stop import BrakeStudy, mirror_joints


class MirroredStopCopy(BrakeStudy):
    def __init__(self, reference, pulse, tracking=False):
        super().__init__(reference, True, load_brake=True, impulse=pulse)
        self.tracking = tracking

    def attach(self, plant, goal, wait, heading):
        super().attach(plant, goal, wait, heading)
        sources = {(w, h, vx, vy): i for i, (w, h, (vx, vy)) in
                   enumerate(zip(wait, heading, goal)) if vy > 0}
        self.partners = np.array([sources[w, h, vx, abs(vy)] for w, h, (vx, vy)
                                  in zip(wait, heading, goal)])
        self.copy_error = 0.
        self.writes = np.zeros(len(goal), dtype=int)
        self.library = np.zeros((len(goal)//2, 222, 41))
        self.library_ticks = np.zeros(self.library.shape[:2], dtype=bool)
        self.left_rows = np.cumsum(goal[:, 1] > 0)-1

    def finish(self, plant, t, *state):
        # Capture the last native drive input actually issued by the left
        # controller. Early braking uses torque, then native PD position mode.
        calls = []
        robot = plant.robot
        setters = {mode: getattr(robot, 'control_dofs_' + mode)
                   for mode in ('position', 'force')}

        def record(mode):
            def write(values, *, dofs_idx_local, envs_idx):
                calls.append((mode, np.asarray(envs_idx), values.copy()))
                setters[mode](values, dofs_idx_local=dofs_idx_local, envs_idx=envs_idx)
            return write

        try:
            for mode in setters:
                setattr(robot, 'control_dofs_' + mode, record(mode))
            super().finish(plant, t, *state)
        finally:
            for mode, setter in setters.items():
                setattr(robot, 'control_dofs_' + mode, setter)
        active = (self.goal[:, 1] < 0) & (t >= 0.)
        issued = np.zeros(len(active), dtype=bool)
        for mode, lanes, values in calls:
            valid = (self.goal[lanes, 1] > 0) & (t[lanes] >= 0.) & (t[lanes] < 2.215)
            left = lanes[valid]
            row = self.left_rows[left]
            tick = np.rint(t[left]*100).astype(int)
            self.library[row,tick] = np.column_stack((state[0][left], state[1][left],
                state[5][left], values[valid], np.full(len(left), mode == 'position')))
            self.library_ticks[row,tick] = True
            indices = np.full(len(active), -1)
            indices[lanes] = np.arange(len(lanes))
            right = np.flatnonzero(active & (indices[self.partners] >= 0))
            if len(right):
                left_values = values[indices[self.partners[right]]]
                copied = mirror_joints(left_values)
                if self.tracking:
                    self.track(plant, state[0], state[1], mode, left_values, right, setters)
                else:
                    setters[mode](copied, dofs_idx_local=plant.legs, envs_idx=right)
                self.copy_error = max(self.copy_error, abs(mirror_joints(copied)-left_values).max())
                issued[right] = True
        np.testing.assert_array_equal(issued, active)
        self.writes += issued & (t < 2.215)

    def track(self, plant, q, dq, mode, left_values, right, setters):
        left = self.partners[right]
        kp, kd = self.ref['kp'], self.ref['kd']
        # The feedforward effort is expressed in canonical joint coordinates.
        # Use the physical receiver's measured rates for its motor envelope.
        tau = left_values if mode == 'force' else kp*(left_values-q[left])-kd*dq[left]
        tracking = kp*(mirror_joints(q[left])-q[right]) + kd*(mirror_joints(dq[left])-dq[right])
        rate = dq[right]
        effort = np.clip(mirror_joints(tau)+tracking,
                         np.clip(23.5*(-1-rate/30), -23.5, 0),
                         np.clip(23.5*(1-rate/30), 0, 23.5))
        if mode == 'position':
            target = q[right]+(effort+kd*rate)/kp
        else:
            target = effort
        setters[mode](target, dofs_idx_local=plant.legs, envs_idx=right)

    def save(self, out):
        if self.copy_error or np.any(self.writes[self.goal[:, 1] < 0] != 222):
            raise ValueError(f'incomplete mirrored actuator replay: {self.writes}')
        super().save(out)
        if not self.library_ticks.all():
            raise ValueError('Missing left actuator reference')
        np.savez_compressed(out/'left-tables.npz', tables=self.library, vx=self.goal[self.goal[:,1]>0,0])
        np.savetxt(out/'copy-ticks.csv', self.writes, fmt='%d', header='copied_substeps', comments='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('actor', 'reference', 'seed', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--tracking', action='store_true')
    parser.add_argument('--encoder')
    parser.add_argument('--video-start', type=int, default=5)
    args = parser.parse_args()
    impulse.KNOTS = impulse.FINE_KNOTS
    with np.load(args.seed) as model:
        curves = np.concatenate((model['coefficients'], model['geometry'][:, :, None]), axis=2)
        pulse = impulse.CatchImpulse(np.zeros((32, *curves.shape[-3:])),
                                     (model['centers'], curves), model['support_radius'])
    replay(args.actor, args.out, impulse.STARTS, args.encoder,
           MirroredStopCopy(args.reference, pulse, args.tracking), args.video_start)


if __name__ == '__main__':
    main()
