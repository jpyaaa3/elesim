"""Replay warmup-bank and packaged braking on opposite sides of a 200 ms boundary."""
import argparse
from copy import copy
from pathlib import Path

import numpy as np

import go2_diagonal_impulse as imp
from go2_diagonal_mirror import replay
from go2_diagonal_replay_policy import load_brake
from go2_diagonal_stop import BrakeStudy
from go2_diagonal_warmup_eval import AugmentedCatch


class SelectedMotors:
    """Read the same live robot, routing writes only to the selected lanes."""
    def __init__(self, robot, selected):
        self.robot = robot
        self.selected = selected

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def write(self, setter, values, dofs_idx_local, envs_idx):
        if hasattr(self, 'targets'):
            self.targets[envs_idx] = values
        keep = self.selected[envs_idx]
        if np.any(keep):
            setter(values[keep], dofs_idx_local=dofs_idx_local, envs_idx=envs_idx[keep])

    def control_dofs_position(self, values, dofs_idx_local, envs_idx):
        self.write(self.robot.control_dofs_position, values, dofs_idx_local, envs_idx)

    def control_dofs_force(self, values, dofs_idx_local, envs_idx):
        self.write(self.robot.control_dofs_force, values, dofs_idx_local, envs_idx)


class Splice(BrakeStudy):
    def __init__(self, reference, common, warm, mode):
        super().__init__(reference, True)
        self.controllers = (common, warm)
        self.mode = mode

    def attach(self, plant, goal, wait, heading):
        super().attach(plant, goal, wait, heading)
        self.views = []
        for controller in self.controllers:
            controller.attach(plant, goal, wait, heading)
            controller.log = self.log
            for component in getattr(controller, 'filters', ()):
                component.log = self.log
            view = copy(plant)
            view.robot = SelectedMotors(plant.robot, np.zeros(len(goal), bool))
            self.views.append(view)

    def finish(self, plant, t, *state):
        warm = np.ones(len(t), bool)
        if self.mode == 'early':
            warm = t < .2
        elif self.mode == 'late':
            warm = t >= .2
        warm &= self.goal[:, 0] < 0
        for controller, view, mask in zip(self.controllers, self.views, (~warm, warm)):
            view.robot.selected = mask
            controller.finish(view, t, *state)


class BalancedSplice(Splice):
    """Project the demonstrated torque change onto internal force between bearing pads."""
    def attach(self, plant, goal, wait, heading):
        super().attach(plant, goal, wait, heading)
        self.samples = []
        for view in self.views:
            view.robot.targets = np.zeros((len(goal), 12))

    def finish(self, plant, t, *state):
        from go2_diagonal_contact_probe import pad_reaction
        q, dq, _, _, feet, load = state[:6]
        for i, (controller, view) in enumerate(zip(self.controllers, self.views)):
            view.robot.selected.fill(i == 0)
            controller.finish(view, t, *state)

        if self.mode == 'swing':
            # Both controllers use the same 60 ms transition from effort to
            # position commands. Replace only unloaded legs before contact.
            ids = np.flatnonzero((t >= 0) & (t < .2) & (self.goal[:, 0] < 0))
            for flag, setter in ((True, plant.robot.control_dofs_position),
                                 (False, plant.robot.control_dofs_force)):
                sel = ids[(t[ids] >= .06) == flag]
                if len(sel):
                    common, warm = [view.robot.targets[sel] for view in self.views]
                    airborne = np.tile(load[sel] <= 1., (1, 3))
                    setter(np.where(airborne, warm, common), dofs_idx_local=plant.legs, envs_idx=sel)
            return

        if self.mode == 'planar':
            ids = np.flatnonzero((t >= 0) & (t < .2) & (self.goal[:, 0] < 0))
            if not len(ids):
                return
            jac = np.stack([plant.robot.get_jacobian(foot, [-.002, 0., 0.])[ids, :3].cpu().numpy()
                            for foot in plant.feet], axis=1)[:, :, :, plant.legs]
            center = state[2][ids]
            lever = feet[ids] - center[:, None]
            common, warm = [view.robot.targets[ids] for view in self.views]
            position = (t[ids] >= .06)[:, None]
            kp, kd = self.ref['kp'], self.ref['kd']
            scale = np.where(position, kp, 1.)
            desired = (warm-common)*scale
            # For disjoint leg chains, invert each pad Jacobian's transpose.
            # Construct the map from motor effort to horizontal force and yaw.
            to_force = np.linalg.pinv(jac.transpose(0, 1, 3, 2), rcond=1.e-5)
            to_force *= (load[ids] > 1.)[:, :, None, None]
            moment = lever[:, :, 0, None]*to_force[:, :, 1] - lever[:, :, 1, None]*to_force[:, :, 0]
            task = np.stack((to_force[:, :, 0].sum(1), to_force[:, :, 1].sum(1), moment.sum(1)), axis=1)
            delta = desired - (np.linalg.pinv(task, rcond=1.e-5) @ (task @ desired[:, :, None]))[:, :, 0]
            nominal = np.where(position, kp*(common-q[ids])-kd*dq[ids], common)
            lo = np.clip(23.5*(-1.-dq[ids]/30.), -23.5, 0.)
            hi = np.clip(23.5*(1.-dq[ids]/30.), 0., 23.5)
            margin = np.where(delta >= 0., hi-nominal, nominal-lo)
            ratios = np.full_like(delta, np.inf)
            np.divide(margin, abs(delta), out=ratios, where=abs(delta)>1.e-8)
            factor = np.clip(ratios.min(1), 0., 1.)
            delta *= factor[:, None]
            residual = (task @ delta[:, :, None])[:, :, 0]
            self.samples.extend(zip(ids, t[ids], np.linalg.norm(residual[:, :2], axis=1),
                                    residual[:, 2], abs(delta).max(1)))
            for flag, setter in ((True, plant.robot.control_dofs_position), (False, plant.robot.control_dofs_force)):
                sel = position[:, 0] == flag
                if sel.any():
                    setter((common+delta/scale)[sel], dofs_idx_local=plant.legs, envs_idx=ids[sel])
            return

        # A single bearing pad has no independent internal-force coordinate.
        active = (t >= 0) & (t < .2) & (self.goal[:, 0] < 0) & ((load > 1).sum(1) >= 2)
        ids = np.flatnonzero(active)
        if not len(ids):
            return
        pair = np.argsort(load[ids], axis=1)[:, -2:]
        a, b = pair.T
        unit = feet[ids, a] - feet[ids, b]
        unit /= np.linalg.norm(unit, axis=1, keepdims=True)
        jac = np.stack([plant.robot.get_jacobian(foot, [-.002, 0., 0.])[ids, :3].cpu().numpy()
                        for foot in plant.feet], axis=1)[:, :, :, plant.legs]
        row = np.arange(len(ids))
        basis = np.einsum('nij,ni->nj', jac[row, a] - jac[row, b], unit)
        common, warm = [view.robot.targets[ids] for view in self.views]
        position = (t[ids] >= .06)[:, None]
        kp, kd = self.ref['kp'], self.ref['kd']
        nominal = np.where(position, kp * (common-q[ids]) - kd*dq[ids], common)
        difference = (warm-common) * np.where(position, kp, 1.)
        scalar = (basis*difference).sum(1) / np.maximum((basis*basis).sum(1), 1.e-10)
        delta = scalar[:, None]*basis
        lower = np.clip(23.5*(-1.-dq[ids]/30.), -23.5, 0.)
        upper = np.clip(23.5*(1.-dq[ids]/30.), 0., 23.5)
        margin = np.where(delta >= 0., upper-nominal, nominal-lower)
        ratios = np.full_like(delta, np.inf)
        np.divide(margin, abs(delta), out=ratios, where=abs(delta) > 1.e-10)
        factor = np.clip(ratios.min(1), 0., 1.)
        # Limit both ground reactions by the same scalar; allow recovery when the
        # measured reaction is already outside the design friction cone.
        reaction = pad_reaction(plant)[ids][row[:, None], pair]
        change = scalar[:, None, None] * np.stack((-unit, unit), axis=1)
        def residual(force):
            return np.linalg.norm(force[:, :, :2], axis=2) - .63*force[:, :, 2]
        tolerance = np.maximum(residual(reaction), 0.) + 1.e-7
        lo = np.zeros_like(factor)
        hi = factor.copy()
        for _ in range(18):
            mid = .5*(lo+hi)
            predicted = reaction + mid[:, None, None]*change
            ok = ((residual(predicted) <= tolerance) & (predicted[:, :, 2] >= 1.)).all(1)
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        effort = lo[:, None]*delta
        for flag, setter in ((True, plant.robot.control_dofs_position), (False, plant.robot.control_dofs_force)):
            sel = (position[:, 0] == flag) & (abs(effort).max(1) > 1.e-8)
            if sel.any():
                value = common[sel] + (effort[sel]/kp if flag else effort[sel])
                setter(value, dofs_idx_local=plant.legs, envs_idx=ids[sel])
        self.samples.extend(zip(ids, t[ids], scalar, lo*scalar, abs(effort).max(1)))

    def save(self, out):
        super().save(out)
        if self.mode == 'swing':
            return
        np.savetxt(out/'allocation.csv', self.samples, delimiter=',',
                   header=('lane,time_s,net_horizontal_N,net_yaw_Nm,max_delta_Nm' if self.mode == 'planar'
                           else 'lane,time_s,requested_N,feasible_N,max_delta_Nm'), comments='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('actor', 'reference', 'brake', 'seed', 'augmentation', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--mode', required=True, choices=('full', 'early', 'late', 'balanced', 'swing', 'planar'))
    args = parser.parse_args()
    goals = np.tile([(x, y) for x in (.8, -.8) for y in (.35, -.35)], (len(imp.STARTS), 1))
    common = load_brake(args.brake, args.reference, goals)
    with np.load(args.seed) as seed, np.load(args.augmentation) as augmented:
        bank = AugmentedCatch(seed, augmented, len(goals))
    warm = BrakeStudy(args.reference, True, load_brake=True, impulse=bank)
    cls = BalancedSplice if args.mode in ('balanced', 'swing', 'planar') else Splice
    study = cls(args.reference, common, warm, args.mode)
    replay(args.actor, args.out, imp.STARTS, brake_study=study)


if __name__ == '__main__':
    main()
