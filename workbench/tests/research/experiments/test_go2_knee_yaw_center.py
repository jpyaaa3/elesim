"""Contracts for cycle-centered Go2 heading without constructing a physics scene."""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

research = Path(__file__).resolve().parents[3] / 'research'
with patch.object(sys, 'path', [str(research/'experiments'), str(research/'analysis'), *sys.path]):
    from go2_knee_yaw_center import (
        CENTER_DEG, CENTER_FIELDS, DRIFT, FIRST_NET, MAX_CENTER, MEAN_CENTER, NET,
        center_metrics, centered_returns, passes_centered, rank_centered,
    )
    from go2_loop_gait_metrics import cycle_yaw, yaw_gate


def gait_rows(net, center, done):
    rows = np.zeros((*done.shape, len(CENTER_FIELDS)))
    rows[..., 0] = done
    rows[..., CENTER_FIELDS.index('speed')] = -.7
    for joint in ('fl', 'fr'):
        for surface in ('sole', 'ground'):
            rows[..., CENTER_FIELDS.index(f'{joint}_min_{surface}_m')] = .17
    rows[..., CENTER_FIELDS.index('both_fronts_lift_cycle_fraction')] = 1.
    rows[..., NET], rows[..., DRIFT], _ = yaw_gate(net, done)
    rows[..., FIRST_NET:] = center_metrics(net, center, done)
    return rows


def test_same_reward_for_straight_and_centered_oscillation_at_wraparound():
    # A zero-centered swing must cost the same as a perfectly straight stride.
    # Both cases cross the arbitrary world yaw origin at 180 degrees.
    offset = np.array([0., 8., 0., -8., 0., 8., 0., -8., 0.])
    target = np.deg2rad(179.)
    angle = target + np.deg2rad(np.stack((offset * 0., offset), axis=-1))
    state = np.zeros((*angle.shape, 7))
    state[..., 3], state[..., 6] = np.cos(angle / 2.), np.sin(angle / 2.)
    _, net, center, _ = cycle_yaw(state, target, period=4)
    rows = gait_rows(net[:, :, None], center[:, :, None], np.full((2, 1), 2))
    np.testing.assert_allclose(rows[..., FIRST_NET:], 0., atol=1e-12)
    np.testing.assert_allclose(centered_returns(rows, np.zeros(2), 2), [4., 4.], atol=1e-12)
    assert passes_centered(rows, 2).all()


def test_launch_net_and_each_center_cannot_cancel_across_time_or_starts():
    cycles = 30
    net = np.zeros((cycles, 5, 4))
    center = np.zeros_like(net)
    net[[0, 1], 1, 3] = [.26, -.26]
    net[[1, 2], 2, 3] = [.26, -.26]
    center[8:10, 3, 3] = [3., -3.]
    center[8:10, 4, 3] = [CENTER_DEG, -CENTER_DEG]
    rows = gait_rows(net, center, np.full((5, 4), cycles))
    assert rows[1, 3, FIRST_NET] == .26
    assert rows[2, 3, FIRST_NET] == 0.
    assert rows[3, 3, MEAN_CENTER] == 6 / cycles
    assert rows[3, 3, MAX_CENTER] == 3.
    assert passes_centered(rows, cycles).all(axis=1).tolist() == [True, False, False, False, True]
    reward = centered_returns(rows, np.zeros(5), cycles)
    assert reward[1] < reward[2]
    assert reward[3] < reward[4] < reward[0]
    assert rank_centered(rows[0], cycles) < rank_centered(rows[3], cycles)


def test_early_fall_and_one_under_speed_start_cannot_win_on_yaw():
    net = np.zeros((30, 3, 4))
    center = np.full_like(net, 4.)
    done = np.full((3, 4), 30)
    done[1, -1] = 0
    center[:, 1, -1] = np.nan
    center[:, 2] = 0.
    rows = gait_rows(net, center, done)
    rows[2, -1, CENTER_FIELDS.index('speed')] = -.63
    assert not passes_centered(rows, 30).all(axis=1).any()
    assert rank_centered(rows[0], 30) < rank_centered(rows[1], 30)
    assert rank_centered(rows[0], 30) < rank_centered(rows[2], 30)
    # Even an artificially inflated base score for a failed/slow gait cannot
    # put it ahead of a complete moving candidate with a high centering error.
    rewards = centered_returns(rows, [-1e3, 1e3, 1e3], 30)
    assert rewards[0] > rewards[2] > rewards[1]
