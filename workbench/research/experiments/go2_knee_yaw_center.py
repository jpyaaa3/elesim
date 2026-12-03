"""Reward the launch turn and the mean heading of each complete mirrored stride."""
import numpy as np

from go2_cts_half_stride_ppo import PERIOD
from go2_half_stride_clearance import CENTER_DEG
from go2_knee_tracking_fit import DRIFT, NET, TRACKING_FIELDS, measure, passes_gait, passes_tracking
from go2_loop_gait_metrics import MAX_BOUNDARY_DRIFT_DEG, MAX_CYCLE_NET_DEG, cycle_yaw


CENTER_FIELDS = (*TRACKING_FIELDS, 'first_abs_net_deg', 'mean_abs_cycle_center_deg',
                 'max_abs_cycle_center_deg')
FIRST_NET = CENTER_FIELDS.index('first_abs_net_deg')
MEAN_CENTER = CENTER_FIELDS.index('mean_abs_cycle_center_deg')
MAX_CENTER = CENTER_FIELDS.index('max_abs_cycle_center_deg')
# CENTER_DEG (2.5 degrees) was the center-error scale in the clearance experiment.
# Here it is also the tolerance on each cycle mean. The reward aims for zero.
CENTER_REWARD_WEIGHTS = {'first_abs_net': 1.2, 'mean_abs_center': 1.5, 'max_abs_center': .75}


def center_metrics(cycle_net, cycle_center, completed):
    """Return absolute first net, mean and worst absolute stride center per rollout."""
    net = np.asarray(cycle_net)
    center = np.asarray(cycle_center)
    completed = np.asarray(completed)
    if not len(net) or net.shape != center.shape or net.shape[1:] != completed.shape:
        raise ValueError('Expected cycle-first net and center with one completion count per rollout')
    cycle_no = np.arange(1, len(net) + 1).reshape((-1,) + (1,) * completed.ndim)
    alive = cycle_no <= completed
    if not (np.isfinite(net[alive]).all() and np.isfinite(center[alive]).all()):
        raise ValueError('Nonfinite yaw in a completed walking cycle')
    # Average the signed samples inside each stride first (cycle_yaw); two strides
    # biased equally to opposite sides must still incur the full centering cost.
    magnitude = np.where(alive, abs(center), 0.)
    first = np.where(completed >= 1, abs(net[0]), 0.)
    mean = magnitude.sum(axis=0) / np.maximum(completed, 1)
    return np.stack((first, mean, magnitude.max(axis=0)), axis=-1)


def centering_cost(rows):
    """One target-zero launch and centering cost per rollout, with no dead zone."""
    return (CENTER_REWARD_WEIGHTS['first_abs_net'] * np.log1p(rows[..., FIRST_NET] / MAX_CYCLE_NET_DEG)
            + CENTER_REWARD_WEIGHTS['mean_abs_center'] * np.log1p(rows[..., MEAN_CENTER] / CENTER_DEG)
            + CENTER_REWARD_WEIGHTS['max_abs_center'] * np.log1p(rows[..., MAX_CENTER] / CENTER_DEG))


def passes_centered(rows, cycles):
    return passes_tracking(rows, cycles) & (rows[..., MAX_CENTER] <= CENTER_DEG)


def centered_returns(rows, base_returns, cycles, extra_cost=0.):
    """Keep completed, gait-qualified batches ahead of stillness and early falls."""
    cost = centering_cost(rows)
    raw = base_returns - .5 * (cost.mean(axis=1) + cost.max(axis=1)) - extra_cost
    # The smooth part ranges from -1 to +1. Distinct intervals retain a PPO
    # learning signal within each group, even if the current batch has no pass.
    utility = (2 / np.pi) * np.arctan(raw / 4.)
    complete = (rows[..., 0] == cycles).all(axis=1)
    gait = passes_gait(rows, cycles).all(axis=1)
    return utility + 2. * complete + 2. * gait


def measure_centered(trial, coeff, kp, kd, cycles, *, extra_cost=0., **kwargs):
    rows, base_returns = measure(trial, coeff, kp, kd, cycles, **kwargs)
    _, net, center, _ = cycle_yaw(trial.history, trial.h, period=PERIOD)
    shape = (cycles, *rows.shape[:2])
    net, center = net.reshape(shape), center.reshape(shape)
    summaries = center_metrics(net, center, rows[..., 0])
    rows = np.concatenate((rows, summaries), axis=-1)
    return rows, centered_returns(rows, base_returns, cycles, extra_cost(trial, rows) if callable(extra_cost) else extra_cost), net, center


def rank_centered(rows, cycles):
    """Prefer strict passes, then physical feasibility and balanced angular error."""
    physical = passes_gait(rows, cycles)
    # Use the same smooth costs as training. Keep pressure on the worst net and
    # on signed accumulation even if the first stride and all averages are small.
    cost = (centering_cost(rows)
            + np.log1p(rows[..., NET] / MAX_CYCLE_NET_DEG)
            + np.log1p(rows[..., DRIFT] / MAX_BOUNDARY_DRIFT_DEG))
    lateral = abs(rows[..., CENTER_FIELDS.index('final_lateral_m')]).max()
    return (not passes_centered(rows, cycles).all(), -int(physical.sum()),
            cycles - rows[..., 0].min(), .5 * (cost.max() + cost.mean()), lateral)
