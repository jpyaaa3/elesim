"""Actual-physics regression for the arm crossing a grasped cylinder.

The previous scene reported valid contacts while the arm penetrated 36 mm at
mu=2 and 71 mm at mu=5. Both visual and collision meshes overlapped. A contact
count or a successful solver return alone cannot detect this regression.
"""
from __future__ import annotations

import elesim_sim.rl  # noqa: F401  # NumPy before Torch on macOS
import pytest
import torch

from elesim_sim.rl.configs.loader import load_config
from elesim_sim.rl.envs.coverage import quat_to_axis
from elesim_sim.rl.envs.wrap_env import WrapGraspEnv


@pytest.fixture(scope="module")
def physical_env():
    pytest.importorskip("genesis")
    cfg = load_config(overrides=[
        "runtime.backend=cpu", "runtime.torch_device=cpu", "runtime.n_envs=2",
        "object.radius_choices_m=[]", "start_pose.t_range=[1.0,1.0]", "beta.enable=false",
    ])
    env = WrapGraspEnv(cfg)
    yield env
    env.substep_monitor = None
    env.scene.scene.destroy()


@pytest.mark.parametrize("friction", [2.0, 5.0])
def test_roll_lift_does_not_drive_arm_through_cylinder(physical_env, friction):
    env = physical_env
    env.reset()
    env.scene.object.set_friction(friction)
    initial = env.mapper.waypoint.clone()
    target = initial.clone()
    target[:, 3] = -env.cfg.arm.limits.bend_per_node_rad
    object_ids = torch.tensor(env.scene.links.object_, device=env.device)
    arm_ids = torch.tensor(env.scene.links.arm, device=env.device)
    depths = torch.zeros(env.num_envs, device=env.device)
    diverged = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    contacts_seen = torch.zeros_like(diverged)
    substeps = 0

    def monitor(_env, _step):
        nonlocal substeps
        substeps += 1
        diverged.logical_or_(env._diverged)
        raw = env.scene.robot.get_contacts(exclude_self_contact=False)
        a, b = raw["link_a"], raw["link_b"]
        target_contact = raw["valid_mask"] & (
            (torch.isin(a, object_ids) & torch.isin(b, arm_ids))
            | (torch.isin(b, object_ids) & torch.isin(a, arm_ids)))
        contacts_seen.logical_or_(target_contact.any(dim=1))
        if target_contact.shape[1]:
            values = torch.where(target_contact, raw["penetration"], 0)
            assert bool(torch.isfinite(values).all())
            depths.copy_(torch.maximum(depths, values.amax(dim=1)))
        # Independently check rendered geometry at the times the original
        # roll drove nodes and claws through the pole. A missing collider must
        # not pass merely because get_contacts reports no penetration.
        if substeps in (240, 280, 320):
            centres = env.scene.object.get_pos()
            axes = quat_to_axis(env.scene.object.get_quat())
            for link in env.scene.robot.links:
                if link.idx not in env.scene.links.arm:
                    continue
                for geom in link.vgeoms:
                    relative = geom.get_vverts() - centres[:, None, :]
                    along = (relative * axes[:, None, :]).sum(-1)
                    radial = (relative - along[:, :, None] * axes[:, None, :]).norm(dim=-1)
                    inside = torch.minimum(env._object_radius[:, None] - radial,
                                           env._object_height[:, None] * 0.5 - along.abs())
                    assert float(inside.max()) < 0.002, f"visual mesh crossed cylinder: {link.name}"

    env.substep_monitor = monitor
    try:
        for macro in range(16):
            actions = torch.zeros((env.num_envs, env.num_actions), device=env.device)
            if macro < 4:
                desired = initial + (target - initial) * min((macro + 1) / 2, 1)
                actions[:, :4] = (desired - env.mapper.waypoint) / env.mapper.rate_limit
            else:
                actions[:, 4] = 1
            _, _, done, _ = env.step(actions)
            if bool(done.all()):
                break
    finally:
        env.substep_monitor = None

    assert substeps >= 400, "test ended before the rotation and hold were exercised"
    assert not bool(diverged.any()), "a solver reset cannot count as bounded penetration"
    assert bool(contacts_seen.all()), "missing collision detection is not a contact fix"
    assert bool((depths < 0.002).all()), f"arm-object penetration: {depths.tolist()} m"
