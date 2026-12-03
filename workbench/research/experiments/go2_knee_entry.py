"""Replay the original CTS idle commands to obtain a loaded Home standing entry."""

from functools import partial
from unittest.mock import patch

import numpy as np

from go2_cts_rollout import travel_frame


def build_knee_trial(source, entries, batch):
    """Build the ordinary scalar and batched plants without compiling a force solver.

    The scalar controller still sets the Home/Capture joint poses and all
    contact and DOF parameters. After the batch copies them, its only commands
    come from the CTS recording and the mirrored joint table.
    """
    from elesim_sim.robot.go2 import pympc_controller
    from go2_half_stride_clearance import ClearanceTrials

    class UnusedForceSolver:
        def compute_control(self, *args, **kwargs):
            raise RuntimeError('The knee experiment unexpectedly requested an MPC force solve')

    # Go2Locomotion imports this constructor at build time. Inject only the
    # force solver through its existing factory seam in this experiment process.
    controller = partial(pympc_controller.PyMpcGenesisController, solver_factory=UnusedForceSolver)
    with patch.object(pympc_controller, 'PyMpcGenesisController', controller):
        return ClearanceTrials(source, entries, batch=batch)


def standing_entries(source, split):
    """Take two distinct snapshots per heading during the original CTS idle command."""
    ticks = {'train': (65, 70), 'select': (78, 84), 'knee_holdout': (92, 99)}[split]
    warmup = int(source['warmup'])
    if ticks[-1] >= warmup:
        raise ValueError('The saved CTS recording does not cover these standing entries')
    return [(lane, tick - warmup) for lane in (0, 1) for tick in ticks]


def check_standing_entries(trial):
    """Check the loaded standing state that Trials replayed with the original CTS commands."""
    plant = trial.plant
    _, _, knee_sole, knee_ground = trial.probe.geometry(knee_metrics=True)
    _, quat, _, vel, omega = plant.state()
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * np.sum(quat[:, 1:3]**2, axis=1), -1., 1.)))
    speed = np.linalg.norm(vel, axis=1)
    angular_speed = np.linalg.norm(omega, axis=1)
    if not (np.minimum(knee_sole, knee_ground) >= .15).all():
        raise ValueError(f'Standing CTS entry below 15 cm: {knee_sole[:4]}, floor {knee_ground[:4]}')
    # Trials restores recorded q and dq into a reset scene. Genesis reconstructs
    # contact impulses on the first step, so check sole geometry at this instant.
    sole_height = knee_ground - knee_sole
    if (abs(sole_height) > .012).any() or (tilt >= 10).any() or (speed >= .08).any():
        raise ValueError(f'Unsettled standing CTS entry: front soles {sole_height[:4]}, '
                         f'tilt {tilt[:4]}, speed {speed[:4]}')
    yaw = travel_frame(quat)[0]
    return [dict(source_lane=int(lane), tick_relative_to_walk=int(tick),
                 idle_tick=int(trial.warm+tick), setup='recorded CTS idle before backward command',
                 actual_yaw_deg=float(np.degrees(yaw[i])), knee_sole_m=knee_sole[i].tolist(),
                 knee_ground_m=knee_ground[i].tolist(), tilt_deg=float(tilt[i]),
                 body_speed_m_s=float(speed[i]), angular_speed_rad_s=float(angular_speed[i]))
            for i,(lane,tick) in enumerate(trial.entries)]
