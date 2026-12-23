"""The reset walks a polyline from Home, not a straight line to the near pose.

A straight line between two waypoints is not a path.  The direct Home-to-wrap
line runs through the pole: with no policy acting at all, the reset alone left
the object 11 deg tilted at t = 0.8, 17 deg at 0.7 and 23 deg at 0.6 against a
60 deg topple limit, and the run that used it sat at t = 0.70 for 210 iterations
with 62% of episodes ending as topples. The historical three-point reset
used a longer stroke than the current model.

These tests are about the interpolation arithmetic, which is what makes the via
points reachable at all; the poses themselves are measured, not asserted.
"""

from __future__ import annotations

import elesim_sim.rl  # noqa: F401  # numpy-before-torch ordering
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from workbench.research.experiments.wrap_grasp.envs.wrap_env import WrapGraspEnv
from workbench.research.experiments.wrap_grasp.configs.loader import StartPoseConfig, load_config


def _reset_at(points, t):
    # Fix the sampled interval. Curl projection has separate mapper tests.
    mapper = SimpleNamespace(waypoint=torch.full((2, 4), -1.), _project_curl=lambda q: q)
    env = SimpleNamespace(
        device="cpu", _generator=torch.Generator().manual_seed(7), mapper=mapper,
        _start_t_lo=t, _start_t_hi=t, _home_waypoint=torch.tensor(HOME),
        _start_path=torch.tensor(points),
    )
    WrapGraspEnv._apply_start_pose(env, torch.tensor([1]), 1)
    torch.testing.assert_close(mapper.waypoint[0], torch.full((4,), -1.))
    return mapper.waypoint[1]


HOME = (0.0, 0.0, 0.0, 0.0)
PTS = [(1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0), (1.0, 1.0, 1.0, 0.0)]


def test_t_zero_is_home_and_t_one_is_the_near_pose():
    assert torch.allclose(_reset_at(PTS, 0.0), torch.tensor(HOME))
    assert torch.allclose(_reset_at(PTS, 1.0), torch.tensor(PTS[-1]))


def test_each_leg_takes_an_equal_share_of_t():
    for k, pt in enumerate(PTS):
        assert torch.allclose(
            _reset_at(PTS, (k + 1) / len(PTS)), torch.tensor(pt), atol=1e-6
        )


def test_it_interpolates_within_a_leg():
    # Half way along the second leg: roll half raised, everything else at the
    # first via point.
    got = _reset_at(PTS, 0.5)
    assert got.tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0])


def test_a_single_point_is_the_old_straight_line():
    """Configs from before via points still behave exactly as they did."""
    one = [(1.0, 2.0, 3.0, 4.0)]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert _reset_at(one, t).tolist() == pytest.approx(
            [t * 1.0, t * 2.0, t * 3.0, t * 4.0]
        )


def test_waypoints_puts_the_near_pose_last():
    cfg = StartPoseConfig()
    pts = cfg.waypoints()
    assert pts[-1] == tuple(float(v) for v in cfg.near_waypoint)
    assert len(pts) == len(cfg.path) + 1


def test_an_empty_path_leaves_just_the_near_pose():
    cfg = dataclasses.replace(StartPoseConfig(), path=())
    assert cfg.waypoints() == (tuple(float(v) for v in cfg.near_waypoint),)


def test_the_shipped_path_ends_where_the_wrap_is():
    config = load_config()
    points = config.start_pose.waypoints()
    assert points == StartPoseConfig().waypoints()
    assert points[0][0] == points[1][0] == config.arm.limits.linear_m[0]
    assert points[0][2:] == points[1][2:] == (0., 0.)
    assert points[-1] == tuple(float(v) for v in config.start_pose.near_waypoint)
    limits = config.arm.limits
    outside = [(i, point[0]) for i, point in enumerate(points)
               if not limits.linear_m[0] <= point[0] <= limits.linear_m[1]]
    assert not outside, f"start_pose waypoints (index, m) {outside} outside arm.limits.linear_m {limits.linear_m}"


def test_shipped_waypoints_respect_roll_and_bend_limits():
    config = load_config()
    limits = config.arm.limits
    for _, roll, t1, t2 in config.start_pose.waypoints():
        assert limits.roll_rad[0] <= roll <= limits.roll_rad[1]
        assert abs(t1) <= limits.bend_per_node_rad
        assert abs(t2) <= limits.bend_per_node_rad
