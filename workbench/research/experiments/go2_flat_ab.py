"""Run the D100 flat locomotion matrix in the installed Sim environment.

Supply existing.pt, 6.3-physx_policy.pt and go2_cts_150k.pt alongside
this script or via --policies. Write telemetry in the working directory.
"""
import argparse
import os
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import genesis as gs
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from elesim_sim.config.loader import load_app_config
from elesim_sim.robot.arm.actuation import configure_position_gains
from elesim_sim.runtime import Go2Locomotion
from elesim_sim.simulation.materials import apply_link_friction


MODEL = Path(os.getenv('GO2_TRIAL_MODEL_DIR', '/opt/elesim/data/models/assemblies/zed-mini'))
URDF_HASH = 'a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157'
FILES = {
    'existing': ('existing.pt', '25a3f4b26b386cb943cd68f21fa78216326b961d93c59d09fce76835f5f26d3b'),
    'nvidia': ('6.3-physx_policy.pt', '984c802b8acd68c3199605ff36603f91ac9f3192eb1ebcfd80b0e764831abe0f'),
    'cts': ('go2_cts_150k.pt', '3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400'),
}
REF = np.array([.1, -.1, .1, -.1, .8, .8, 1., 1., -1.5, -1.5, -1.5, -1.5])
LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()
JOINT_ORDER = np.argsort(LEG_ORDER)
POSES = {
    'home': [-.12, 0, -np.deg2rad(34), np.deg2rad(34)],
    'capture': [-.10206937, -1.52703309, -.23178031, -.13882657],
}
COMMANDS = (
    [(v, 0, 0) for v in (.025, -.025, .08, -.08, .5)]
    + [(0, v, 0) for v in (.025, -.025, .08, -.08)]
    + [(0, 0, .15), (0, 0, -.15), (0, 0, 0), (0, 0, 0)]
)
TRANSITION = [(.08, 0, 0), (0, .08, 0), (0, 0, .15), (-.08, 0, 0)]


def array(value):
    return value.detach().cpu().numpy().reshape(-1)


def replay(scene, robot, leg_ids, policy, method, case, *, forward_speed=None, velocity_command=None):
    previous = np.zeros(12)
    policy.reset()
    trace = []
    for tick in range(650):
        command = COMMANDS[case] if 100 <= tick < 400 else (0, 0, 0)
        if velocity_command is not None and 100 <= tick < 400:
            command = velocity_command
        elif forward_speed is not None and 100 <= tick < 400:
            command = (forward_speed, 0, 0)
        elif case == 12 and 100 <= tick < 500:
            command = TRANSITION[(tick - 100) // 100]
        pos = array(robot.get_pos())
        quat = array(robot.get_quat())
        inverse = Rotation.from_quat(quat[[1, 2, 3, 0]]).inv()
        speed = inverse.apply(array(robot.get_vel()))
        omega = inverse.apply(array(robot.get_ang()))
        joints = array(robot.get_dofs_position(dofs_idx_local=leg_ids))
        rates = array(robot.get_dofs_velocity(dofs_idx_local=leg_ids))
        gravity = inverse.apply([0, 0, -1])
        trace.append(np.r_[pos, quat, speed, omega, command, joints])
        if method == 'cts':
            obs = np.r_[omega*.25, gravity, np.array(command)*[2, 2, .25],
                        (joints-REF)[LEG_ORDER], rates[LEG_ORDER]*.05, previous]
        else:
            obs = np.r_[speed, omega, gravity, command, joints-REF, rates, previous]
        previous = policy(torch.from_numpy(obs.astype('f')).unsqueeze(0)).numpy().reshape(12)
        assert np.isfinite(previous).all()
        action = previous[JOINT_ORDER] if method == 'cts' else previous
        goal = REF + .25 * action
        kp = 20 if method == 'cts' else 25
        for _ in range(2):
            rates = array(robot.get_dofs_velocity(dofs_idx_local=leg_ids))
            joints = array(robot.get_dofs_position(dofs_idx_local=leg_ids))
            torque = kp*(goal-joints) - .5*rates
            lower = np.clip(23.5*(-1-rates/30), -23.5, 0)
            upper = np.clip(23.5*(1-rates/30), 0, 23.5)
            robot.control_dofs_force(np.clip(torque, lower, upper), dofs_idx_local=leg_ids)
            scene.step()
    return trace


def build_plant(urdf, lanes=0):
    global trial_floor
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=.01, substeps=4),
        rigid_options=gs.options.RigidOptions(constraint_solver=gs.constraint_solver.Newton,
                                             iterations=50, noslip_iterations=0,
                                             max_collision_pairs=256, max_contacts=512),
        show_viewer=False,
    )
    floor = scene.add_entity(gs.morphs.Plane())
    trial_floor = floor
    robot = scene.add_entity(gs.morphs.URDF(file=str(urdf), visualization=False, pos=(0, 0, .32),
                             fixed=False, merge_fixed_links=False, default_armature=0.,
                             decompose_robot_error_threshold=.15))
    scene.build(n_envs=lanes)
    floor.set_friction(.01)
    apply_link_friction(robot, arm=.5, feet=.8)

    def index(name):
        return int(np.asarray(robot.get_joint(name).dofs_idx_local).reshape(-1)[0])

    leg_ids = [index(f'{leg}_{joint}_joint') for joint in ('hip', 'thigh', 'calf')
               for leg in ('FL', 'FR', 'RL', 'RR')]
    arm_names = [j.attrib['name'] for j in ET.parse(urdf).findall('joint')
                 if j.attrib['name'].startswith('j_') and j.attrib['type'] != 'fixed']
    arm_ids = [index(name) for name in arm_names]
    return scene, robot, leg_ids, arm_names, arm_ids


def build_scene(seed=71):
    urdf = MODEL / 'robot.physics.urdf'
    assert sha256(urdf.read_bytes()).hexdigest() == URDF_HASH
    cfg = load_app_config(os.getenv('GO2_TRIAL_SIM_CONFIG', '/opt/elesim/config/config.yaml'), mode='remote').go2_locomotion_config
    assert cfg.mode == 'pympc' and cfg.mpc_solver_backend == 'jax_mppi' and not cfg.mirror_from_host
    gs.init(backend=gs.gpu, logging_level='warning', seed=seed)
    scene, robot, leg_ids, arm_names, arm_ids = build_plant(urdf)
    arm_links = {link.attrib['name'] for link in ET.parse(MODEL/'arm.physics.urdf').findall('link')}
    mpc = Go2Locomotion(robot, dt=.01, config=cfg, arm_entity=robot, arm_link_names=arm_links,
                        go2_urdf_path=MODEL/'assets/go2/go2.urdf')
    initial = array(robot.get_dofs_position(dofs_idx_local=leg_ids)).copy()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    return scene, robot, leg_ids, arm_names, arm_ids, mpc, initial


def reset_case(scene, robot, leg_ids, arm_names, arm_ids, mpc, initial, target):
    arm = np.zeros(len(arm_names))
    plate = arm_names.index('j_plate_housing')
    arm[plate] = target[0]
    arm[arm_names.index('j_housing_wedge')] = target[1]
    nodes = [i for i, name in enumerate(arm_names) if 'node' in name]
    for j, i in enumerate(nodes):
        arm[i] = target[2 + j//5]
    scene.reset()
    mpc.reset_locomotion()
    mpc._controller._apply_physics_params()
    robot.set_dofs_position(initial, dofs_idx_local=leg_ids)
    robot.set_dofs_position(arm, dofs_idx_local=arm_ids)
    configure_position_gains(robot, arm_ids, [arm_ids[plate]])
    robot.control_dofs_position(arm, dofs_idx_local=arm_ids)
    mpc.set_arm_q_for_metrics(tuple(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policies', type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    scene, robot, leg_ids, arm_names, arm_ids, mpc, initial = build_scene()
    for method, (filename, digest) in FILES.items():
        path = args.policies / filename
        assert sha256(path.read_bytes()).hexdigest() == digest
        policy = torch.jit.load(str(path), map_location='cpu').eval()
        for posture, target in POSES.items():
            rows = []
            for case in range(len(COMMANDS)):
                reset_case(scene, robot, leg_ids, arm_names, arm_ids, mpc, initial, target)
                rows.append(replay(scene, robot, leg_ids, policy, method, case))
                np.savez_compressed(f'{method}-{posture}.npz', trace=np.stack(rows, axis=1),
                                    commands=COMMANDS, dt=.02)
                print(method, posture, case, flush=True)


if __name__ == '__main__':
    main()
