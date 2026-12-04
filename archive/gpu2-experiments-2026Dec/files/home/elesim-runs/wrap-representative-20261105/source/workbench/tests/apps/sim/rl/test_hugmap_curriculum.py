"""Real candidate-table and coordinate checks, without starting Genesis."""
import dataclasses
import math
from pathlib import Path

import elesim_sim.rl  # numpy before torch
import numpy as np
import pytest
import torch

from elesim_sim.rl.configs.loader import ConfigError, load_config
from elesim_sim.rl.hugmap import HugmapGoals, node0_frame
from elesim_sim.rl.scene import resolve_bundle_dir


@pytest.fixture(scope="module")
def cfg():
    return load_config().resolved_for_curriculum()


@pytest.fixture(scope="module")
def bank(cfg):
    return HugmapGoals(cfg, resolve_bundle_dir(cfg), "cpu")


def test_stage_one_uses_a_repeatable_s_goal_and_total_angles_are_divided_by_five(bank):
    goals, positions, ids = bank.sample(torch.full((8,), .05), randomise=False)
    assert ids.unique().numel() == 1
    assert bool((goals[:, 2] * goals[:, 3] < 0).all())
    np.testing.assert_allclose(np.degrees(goals[0, 2:].numpy()) * 5,
                               bank.rows[ids[0], 3:5], atol=3e-5)
    assert torch.isfinite(positions).all()


def test_both_shapes_are_sampled_and_all_built_diameters_have_exact_matches(bank, cfg):
    radii = torch.tensor(list(cfg.object.radius_choices())).repeat_interleave(512)
    g = torch.Generator().manual_seed(17)
    q, _, ids = bank.sample(radii, randomise=True, generator=g)
    assert (q[:, 2] * q[:, 3] < 0).any()
    assert (q[:, 2] * q[:, 3] > 0).any()
    np.testing.assert_allclose(bank.rows[ids.numpy(), 0], radii.numpy() * 2000, atol=1e-5)
    assert q[:, 0].min() >= cfg.arm.limits.linear_m[0]
    assert q[:, 0].max() <= cfg.arm.limits.linear_m[1]
    assert q[:, 2:].abs().max() <= cfg.arm.limits.bend_per_node_rad + 1e-7


def test_sampling_is_seed_reproducible(bank):
    radii = torch.full((300,), .05)
    first = bank.sample(radii, randomise=True, generator=torch.Generator().manual_seed(7))
    again = bank.sample(radii, randomise=True, generator=torch.Generator().manual_seed(7))
    for a, b in zip(first, again):
        torch.testing.assert_close(a, b)
    c_ratio = (first[0][:, 2] * first[0][:, 3] > 0).float().mean()
    assert .1 < c_ratio < .3


def test_node0_world_frame_includes_mount_linear_and_roll(cfg):
    frame = node0_frame(resolve_bundle_dir(cfg) / "robot.urdf", cfg)
    # Independent URDF facts: mount X .315, wedge offset .028, roll Z .155.
    assert frame[:3, 3] == pytest.approx([
        .315 + cfg.start_pose.hugmap.linear_m + .028, 0,
        cfg.scene.go2.spawn_xyz[2] + .087 + .155])
    assert frame[:3, :3] @ np.array([0., 0., 1.]) == pytest.approx([0, -1, 0], abs=1e-6)


def test_negative_roll_mirrors_the_same_map_in_world_y(cfg):
    negative = dataclasses.replace(cfg, start_pose=dataclasses.replace(
        cfg.start_pose, hugmap=dataclasses.replace(cfg.start_pose.hugmap, roll_rad=-math.pi/2)))
    other = HugmapGoals(negative, resolve_bundle_dir(cfg), "cpu")
    a = HugmapGoals(cfg, resolve_bundle_dir(cfg), "cpu")
    torch.testing.assert_close(a.positions[:, 0], other.positions[:, 0])
    torch.testing.assert_close(a.positions[:, 1], -other.positions[:, 1])
    torch.testing.assert_close(a.goals[:, 2:], other.goals[:, 2:])


def test_home_and_goal_endpoints_of_sample_specific_curriculum(bank):
    goals, _, _ = bank.sample(torch.full((2,), .05), randomise=True,
                              generator=torch.Generator().manual_seed(4))
    home = torch.tensor([[-.12, 0., -.3, .3]])
    torch.testing.assert_close(bank.start(goals, home, torch.zeros(2, 1)), home.expand(2, -1))
    torch.testing.assert_close(bank.start(goals, home, torch.ones(2, 1)), goals)


def test_unknown_radius_and_changed_geometry_are_rejected(bank, cfg, tmp_path):
    with pytest.raises(ConfigError, match="unbuilt"):
        bank.sample(torch.tensor([.012]), randomise=True)
    with pytest.raises(ConfigError, match="geometry differs"):
        import json
        from elesim_sim.rl import hugmap
        data = json.loads((Path(hugmap.__file__).parent / "configs/hugmap_goals.json").read_text())
        data['geometry_sources']['arm.urdf'] = '0' * 64
        path = tmp_path / 'goals.json'
        path.write_text(json.dumps(data))
        wrong = dataclasses.replace(cfg, start_pose=dataclasses.replace(cfg.start_pose,
            hugmap=dataclasses.replace(cfg.start_pose.hugmap, candidates_path=str(path))))
        HugmapGoals(wrong, resolve_bundle_dir(cfg), 'cpu')


def test_partial_reset_uses_each_environments_own_hugmap_goal(bank, cfg):
    from types import SimpleNamespace
    from elesim_sim.rl.envs.wrap_env import WrapGraspEnv
    q, _, _ = bank.sample(torch.full((4,), .05), randomise=True,
                          generator=torch.Generator().manual_seed(22))
    env = SimpleNamespace(device='cpu', _generator=torch.Generator().manual_seed(9),
        _start_t_lo=1., _start_t_hi=1., _home_waypoint=torch.tensor(cfg.arm.home_waypoint),
        hugmap=bank, _eval_override=None, _goal_waypoints=q,
        mapper=SimpleNamespace(waypoint=torch.zeros(4,4), _project_curl=lambda x:x))
    WrapGraspEnv._apply_start_pose(env, torch.tensor([1,3]), 2)
    torch.testing.assert_close(env.mapper.waypoint[[1,3]], q[[1,3]])
    assert not env.mapper.waypoint[[0,2]].any()
