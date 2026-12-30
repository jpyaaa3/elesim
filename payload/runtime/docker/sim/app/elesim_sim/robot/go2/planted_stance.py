"""Level the simulated body with planted leg references."""

import numpy as np
from scipy.spatial.transform import Rotation

from .foot_workspace import foot_angles_body, foot_position_body


def anchored_joint_target(feet, displacement, rotation, lower, upper):
    """Solve the leg references for a rigid body change with fixed feet."""
    feet = np.asarray(feet, float)
    displacement = np.asarray(displacement, float)
    rotation = np.asarray(rotation, float)
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if (feet.shape != (4, 3) or displacement.shape != (3,) or rotation.shape != (3, 3)
            or lower.shape != (4, 3) or upper.shape != (4, 3)
            or not all(np.isfinite(a).all() for a in (feet, displacement, rotation, lower, upper))):
        raise ValueError('planted body target requires finite feet, pose and limits')

    result = []
    for leg, target in enumerate((feet-displacement) @ rotation):
        q = foot_angles_body(leg, target)
        if q is None or np.any(q < lower[leg]) or np.any(q > upper[leg]):
            raise ValueError('planted body target exceeds leg workspace')
        result.extend(q)
    return np.asarray(result)


def _bounded(delta, limit):
    return delta * min(1., limit / max(float(np.linalg.norm(delta)), 1e-12))


class PlantedStanceHold:
    """Hold measured position and heading with zero world roll and pitch."""

    def __init__(self, q, position, rotation, *, settled=True):
        self.position = np.asarray(position, float).copy() if settled else None
        # Capture heading once, without treating load-induced tilt as a setpoint.
        forward = rotation.as_matrix()[:, 0]
        self.rotation = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]))
        self.command = np.asarray(q, float).copy()
        self.feet = np.array([foot_position_body(i, leg) for i, leg in enumerate(self.command.reshape(4, 3))])
        self.shift = np.zeros(3)
        self.turn = np.zeros(3)
        self.integral_shift = np.zeros(3)
        self.integral_turn = np.zeros(3)

    def update(self, position, rotation, dt, lower, upper, *, settled=True):
        # The legs still compress after touchdown. Start leveling immediately,
        # but reserve the 6 mm translation trim for subsequent load changes.
        if self.position is None and settled:
            self.position = np.asarray(position, float).copy()
        translation_error = (np.zeros(3) if self.position is None else
                             self.rotation.inv().apply(self.position - position))
        rotation_error = (rotation.inv() * self.rotation).as_rotvec()
        # The arm's changing load can shift a static PD stance slowly. Use
        # an integral with bounded speed and amplitude to remove that bias.
        integral_shift = _bounded(self.integral_shift + 1.6*dt*translation_error, .006)
        integral_turn = _bounded(self.integral_turn + 1.6*dt*rotation_error, .025)
        desired_shift = _bounded(.8*translation_error + integral_shift, .006)
        desired_turn = _bounded(.8*rotation_error + integral_turn, .025)
        shift = self.shift + _bounded(desired_shift - self.shift, .018*dt)
        turn = self.turn + _bounded(desired_turn - self.turn, .08*dt)
        try:
            q = anchored_joint_target(self.feet, shift, Rotation.from_rotvec(turn).as_matrix(), lower, upper)
        except ValueError:
            # Keep the previous in-range command and do not integrate an
            # infeasible correction. Motion guards still use measured pose.
            return self.command
        self.shift, self.turn = shift, turn
        self.integral_shift, self.integral_turn = integral_shift, integral_turn
        self.command = q
        return q
