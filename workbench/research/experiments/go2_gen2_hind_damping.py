"""Offline forward braking on the supporting tripod of the first hind swing."""
import numpy as np


def allow_hind_damping(brake, sample):
    """Evaluate once on position entry, after the planted-release selection."""
    if not brake.guarded or brake.age != 0:
        return False
    loads = sample.loads[0]
    _, pitch, yaw = brake.attitude
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    return bool(pitch > np.deg2rad(6.) and sample.world_velocity[0, :2] @ forward > .10
                and loads[:2].min() > 5. and loads[2:].max() > 5.
                and loads[2:].sum() < .15*loads.sum())


def _tripod_wrench(points, available, forward):
    """Unit forward force on the ground, zero moment about the measured base."""
    side = np.array([-forward[1], forward[0]])
    x, y = points[:, :2] @ forward, points[:, :2] @ side
    # Balance yaw by splitting the horizontal force between the two sides.
    left = np.where(y > 0., available, 0.)
    right = np.where(y < 0., available, 0.)
    if min(left.sum(), right.sum()) <= 0.:
        return None
    left, right = left/left.sum(), right/right.sum()
    yl, yr = left @ y, right @ y
    if yl-yr < .001:
        return None
    share = (yl*right-yr*left)/(yl-yr)
    # The ground is below the base. Without this redistribution, additional
    # braking would also produce a nose-down moment.
    basis = np.stack((np.ones(3), x, y))
    if abs(np.linalg.det(basis)) < 1.e-5:
        return None
    vertical = np.linalg.solve(basis, [0., share @ points[:, 2], 0.])
    return np.column_stack((share[:, None]*forward, vertical))


def _hind_ease(t):
    u = min(1., max(0., t))
    return u*u*(3.-2.*u)


def hind_damping(brake, sample, reaction_torque, leg_order):
    """Add this 4x3 leg-major offset to the original position command."""
    zero = np.zeros((4, 3))
    if (not getattr(brake, "hind_damping_enabled", False) or not brake.guarded
            or brake.age < 7 or brake.done or brake.leg not in (2, 3)
            or not 2 <= brake.step < brake.swing_ticks):
        return zero
    leg = brake.leg
    loads = sample.loads[0]
    if loads[leg] > 5. or loads[leg ^ 1] < 15. or loads[:2].min() <= 5.:
        return zero
    yaw = brake.attitude[2]
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    velocity = sample.world_velocity[0, :2]
    speed = velocity @ forward
    if speed <= .10:
        return zero
    ids = np.array([0, 1, leg ^ 1])
    points = sample.feet[0, ids] - sample.pos[0]
    available = np.maximum(0., loads-5.)
    available[leg] = 0.
    direction = _tripod_wrench(points, available[ids].astype(float), forward)
    if direction is None:
        return zero
    unit = np.zeros((4, 3))
    unit[ids] = direction

    # Reconstruct the original, already ramped horizontal damping. At the
    # earliest eligible tick its six-sample position blend has completed.
    requested = 105.*velocity
    magnitude = np.minimum(.25*available, np.linalg.norm(requested)*(available/available.sum()))
    baseline = np.zeros((4, 3))
    baseline[:, :2] = magnitude[:, None]*requested/np.linalg.norm(requested)
    joints = sample.q[0, leg_order].reshape(4, 3)
    rotate = sample.rot[0].apply
    old = reaction_torque(joints, rotate(baseline))/brake.kp
    old *= .06/np.maximum(.06, abs(old).max(axis=1, keepdims=True))
    preload = np.zeros((4, 3))
    if getattr(brake, "bearing_hind", None) == (leg ^ 1) and brake.age < 10:
        preload[leg ^ 1, 2] = -brake.reserve*_hind_ease((10-brake.age)/5.)
        old += reaction_torque(joints, rotate(preload))/brake.kp
    delta = reaction_torque(joints, rotate(unit))/brake.kp

    # Scale one wrench, never clip feet or joints independently. Preserve
    # half the measured load above the 5 N floor as vertical reserve.
    amount = 105.*(speed-.10)
    for room, cost in (
        (.25*available - np.linalg.norm(baseline[:, :2], axis=1), np.linalg.norm(unit[:, :2], axis=1)),
        (.5*available - abs(preload[:, 2]), abs(unit[:, 2])),
        (.06 - np.sign(delta)*old, abs(delta)),
        (np.full_like(delta, .03), abs(delta)),
    ):
        active = cost > 0.
        if active.any():
            amount = min(amount, np.min(room[active]/cost[active]))
    blend = _hind_ease((brake.step-1)/2.)*_hind_ease((brake.swing_ticks-brake.step)/2.)
    return max(0., amount)*blend*delta
