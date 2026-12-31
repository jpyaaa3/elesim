"""Optional fixed-body fixture shared with the D100 nominal replay experiment."""
import json
import xml.etree.ElementTree as ET

import numpy as np

from .configure import BUNDLE, DEFAULTS, ROOT, load_mechanism, sha


MANIFEST = ROOT / "payload/data/policies/hug-d100/manifest.json"
URDF = BUNDLE / "robot.physics.urdf"
CLAWS = ("j_gripper_base_claw_left", "j_gripper_base_claw_right")


def settings_for_replay(seed):
    """The runner acts once per ten physics ticks and commands total bend."""
    policy = json.loads(MANIFEST.read_text())
    rate = np.asarray(policy["required_physics"]["command_slew_per_s"])
    duration = DEFAULTS["dt"] * DEFAULTS["action_ticks"]
    if rate.shape != (4,) or rate[2] != rate[3] or not np.allclose(
            rate * DEFAULTS["dt"], policy["max_step"], rtol=0., atol=1e-12):
        raise ValueError("Incompatible replay command rates")
    return dict(DEFAULTS, seed=seed, action_delta_linear_m=float(rate[0] * duration),
                action_delta_roll_rad=float(rate[1] * duration),
                action_delta_bend_total_rad=float(rate[2] * duration * 5))


def profile(settings):
    from elesim_sim.robot.go2.locomotion.kinematics import GO2_STAND_Q
    from .configure import VERSIONS
    policy = json.loads(MANIFEST.read_text())
    cfg = policy["required_physics"].copy()
    links = ET.parse(URDF).getroot().findall('link')
    arm = {"plate", "housing", "wedge", "camera", "gripper_base", "gripper_claw_left",
           "gripper_claw_right", *(f"node{i}" for i in range(10))}
    mass = sum(float(link.find("inertial/mass").get("value")) for link in links if link.get("name") in arm)
    if (settings != settings_for_replay(settings["seed"])
            or not np.isclose(mass, 4.5, rtol=0., atol=1e-8)
            or cfg["model_sha256"] != sha(URDF)
            or cfg["genesis_version"] != VERSIONS["genesis-world"]
            or cfg["arm_control_mode"] != "position"
            or (cfg["dt_s"], cfg["substeps"]) != (settings["dt"], settings["solver_substeps"])
            or cfg["rigid_options"]["constraint_solver"] != "Newton"
            or any(cfg["rigid_options"][k] != settings[k] for k in ("max_collision_pairs", "max_contacts"))
            or cfg["friction"]["arm"] != settings["friction"]
            or cfg["friction"]["floor"] != settings["floor_friction"]
            or cfg["gains"]["kp"] != settings["kp"] or cfg["gains"]["kv"] != settings["kv"]
            or cfg["gains"]["force_limit"] != settings["torque_limit"]
            or policy["height_m"] != settings["height_m"]
            or policy["nodes_per_segment"] != 5 or policy["solver_origin_offset_mm"] != 144.5
            or not np.allclose(policy["home"], load_mechanism().presets["home"], rtol=0., atol=1e-12)):
        raise ValueError("D100 nominal replay fixture changed")
    # The deployed profile describes a free base. The experiment fixes the
    # trunk while retaining all twelve leg joints and both actuated open jaws.
    return dict(cfg, body_mode="fixed", fixture="d100-grid-v1", stand_q=GO2_STAND_Q,
                stand_kp=90., stand_kv=6., claw_target_m=0., urdf=URDF.name,
                upper_mass_kg=mass, planning_urdf_sha256=sha(BUNDLE / "robot.urdf"))


def configure_joints(scene, cfg):
    """The four policy actions never include leg or claw motion."""
    import torch
    from elesim_sim.robot.arm.actuation import configure_position_gains, PositionGains
    from elesim_sim.simulation.materials import apply_link_friction
    robot = scene.robot

    def indices(names):
        return tuple(int(np.asarray(robot.get_joint(name).dofs_idx_local).item()) for name in names)

    # The floor is its own Genesis entity, already configured by Scene.build_task.
    apply_link_friction(robot, arm=cfg["friction"]["arm"], feet=cfg["friction"]["feet"])
    claws = indices(CLAWS)
    configure_position_gains(robot, scene.arm_dofs.all_indices + claws,
                             (scene.arm_dofs.linear, *claws), PositionGains(**cfg["gains"]))
    legs = scene.go2_leg_dofs = indices(cfg["stand_q"])
    robot.set_dofs_kp(np.full(len(legs), cfg["stand_kp"]), dofs_idx_local=legs)
    robot.set_dofs_kv(np.full(len(legs), cfg["stand_kv"]), dofs_idx_local=legs)
    scene.support_dofs = legs + claws
    scene.support_target = torch.tensor([*cfg["stand_q"].values(), *([cfg["claw_target_m"]] * 2)],
                                        device=scene.device, dtype=torch.float32)
    support_hold(scene, initialize=True)


def support_hold(scene, ids=None, *, initialize=False):
    """A state restore clears position control. Preserve measured q and qd."""
    n = scene.n_envs if ids is None else len(ids)
    target = scene.support_target.expand(n, -1).contiguous()
    kwargs = dict(dofs_idx_local=scene.support_dofs, envs_idx=ids)
    if initialize:
        scene.robot.set_dofs_position(target, zero_velocity=True, **kwargs)
    scene.robot.control_dofs_position(target, **kwargs)
