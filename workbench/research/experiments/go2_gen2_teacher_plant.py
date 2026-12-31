"""Standalone MPPI plant with the frozen D2 position-servo preparation.

This module runs only in the A worker. The independent D2 worker still installs
its process-wide solver prohibition. No Sim import is needed for host checks.
"""
from hashlib import sha256
import os
from xml.etree import ElementTree

import numpy as np

if __package__:
    from . import go2_compound_boot as boot
else:
    import go2_compound_boot as boot


def _configuration(ab):
    return ab.load_app_config(os.getenv("GO2_TRIAL_SIM_CONFIG", "/opt/elesim/config/config.yaml"),
                              mode="remote")


def _solver(controller):
    wrapper = controller._solver
    impl = wrapper._solver
    if (wrapper.backend != "jax_mppi" or controller._dt != .01
            or (impl.samples, impl.iterations, impl.dt, impl.horizon) != (4096, 4, .02, 12)):
        raise ValueError("unexpected MPPI solver or physical clock")
    return wrapper, impl


def _exclusive(mpc, indices):
    if (mpc._mirror or mpc._home_gait is not None or mpc._flat_cts is not None
            or mpc._configured_flat_cts or mpc._posture_hold or mpc._posture_transition is not None
            or list(mpc._leg_dof_idxs) != indices or list(mpc._controller._leg_dof_idxs) != indices):
        raise ValueError("nonexclusive MPPI writer or wrong motor order")


def build(ab):
    """Use the A constructor on the caller's signed carrying assembly."""
    if sha256((ab.MODEL/"robot.physics.urdf").read_bytes()).hexdigest() != ab.URDF_HASH:
        raise ValueError("unexpected Go2 URDF")
    scene, robot, legs, names, arms, mpc, _ = ab.build_scene(seed=71)
    mpc._home_gait = mpc._flat_cts = None
    mpc._configured_flat_cts = False
    _exclusive(mpc, np.asarray(legs)[ab.LEG_ORDER].tolist())
    _solver(mpc._controller)
    # The constructor's ready pose is different from the D2 reset reference.
    initial = np.asarray(ab.REF, dtype=float).copy()
    robot.set_dofs_position(initial, dofs_idx_local=legs)
    return scene, robot, legs, names, arms, mpc, initial


def _arm_mover(robot, cfg):
    from elesim_sim.runtime import SimMover
    return SimMover(robot, cfg.sim_param, cfg.joint_limit, 10, 5,
                    linear_joint_name="j_plate_housing", roll_joint_name="j_housing_wedge",
                    bend_joint_names=["j_wedge_node0"] + [f"j_node{i}_node{i+1}" for i in range(9)],
                    control_mode="ideal", mapping_cfg=cfg.mapping_config)


def reset(ab, built, home):
    """Reset MPPI *before* the common scene reset, then prepare D2's servo."""
    scene, robot, legs, names, arms, mpc, initial = built
    cfg = _configuration(ab)
    settings = boot.ServoSettings.from_config(cfg.go2_locomotion_config)
    indices = np.asarray(legs)[ab.LEG_ORDER].tolist()
    _exclusive(mpc, indices)
    if not np.array_equal(initial, ab.REF):
        raise ValueError("changed independent servo reference")
    # controller.reset() writes its own leg pose and zeros all velocities.
    # It must never run between the independent preparation and MPPI entry.
    mpc.reset_locomotion()
    stand = boot.IndependentStand(robot, indices, initial[ab.LEG_ORDER], settings, [])
    ab.reset_case(scene, robot, legs, names, arms, stand, initial, home)
    mpc.set_arm_q_for_metrics(tuple(home))
    mu = boot.set_foot_friction(robot, settings.physical_friction)
    mover = _arm_mover(robot, cfg)
    mover.set_4dof_instant(*home)
    robot.control_dofs_force(np.zeros(len(arms)), dofs_idx_local=arms)
    return stand, mu, mover


def _payload(ab, robot, controller):
    # The held inertia is folded into a link of the assembled robot. The
    # separate arm XML identifies the links but does not include that inertia.
    model = controller._payload
    names = {e.attrib["name"] for e in ElementTree.parse(ab.MODEL/"arm.physics.urdf").findall("link")}
    if (model is None or model._arm is not robot or model._mass_override != 0.
            or model._link_names != names or not names):
        raise ValueError("missing live arm payload or unexpected mass override")
    expected = sum(float(m.attrib["value"])
                   for link in ElementTree.parse(ab.MODEL/"robot.physics.urdf").findall("link")
                   if link.attrib["name"] in names for m in link.findall("inertial/mass"))
    snapshot = model.measure()  # no dt, so the first velocity sample stays untouched
    if (snapshot is None or expected <= 0 or not np.isclose(snapshot.mass_kg, expected, atol=1.e-6, rtol=1.e-6)
            or not np.isfinite(snapshot.com_world).all() or not np.isfinite(snapshot.inertia_world).all()):
        raise ValueError("MPPI arm payload differs from assembled physics")
    return snapshot


def adopt(ab, built, stand, last_goal, seed):
    """Transfer the final leg-major motor target, without a motor or physics tick."""
    _, robot, legs, _, _, mpc, _ = built
    indices = np.asarray(legs)[ab.LEG_ORDER].tolist()
    _exclusive(mpc, indices)
    c = mpc._controller
    solver, impl = _solver(c)
    goal = np.asarray(last_goal, dtype=float)
    if (stand.ticks != 180 or stand.robot is not robot or stand._leg_dof_idxs != indices
            or goal.shape != (12,) or not np.isfinite(goal).all()
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("invalid independent stand handoff or MPPI seed")
    if (c._step_i or c._faulted or c._active or c._torque_mode_active or c._prediction is not None
            or np.any(c._forces) or np.any(c._force_requested)
            or (c._config.stand_kp, c._config.stand_kv) != (stand._config.stand_kp, stand._config.stand_kv)):
        raise ValueError("MPPI was active or stand gains changed before handoff")
    # The mover has restored the arm. Live getters may now read cleared forces.
    if c._state_reader is None or c._state_reader._physics_contact_force is None:
        raise ValueError("missing captured warm contact forces")
    loads = np.asarray(c._normal_contact_forces(), dtype=float)
    if loads.shape != (4,) or not np.isfinite(loads).all():
        raise ValueError("invalid MPPI support sample")
    load = _payload(ab, robot, c)
    impl.seed = seed
    solver.reset()  # rebuild the JAX key without touching pose, contacts or PD
    c.adopt_external_stand(goal.copy())
    if c.locomotion_stage != "stand" or not np.array_equal(c._standing_q, goal):
        raise ValueError("MPPI did not adopt the final servo target")
    return dict(samples=impl.samples, iterations=impl.iterations, seed=impl.seed,
                dt=impl.dt, horizon=impl.horizon, backend=solver.backend,
                scorer="cuda_sm86" if getattr(impl, "_batch_score", None) else "xla",
                friction=solver.friction, fz=solver.max_normal_force_n, lookahead=bool(c._lookahead),
                solve_stride=int(c._solve_stride), initial_loads_n=loads.tolist(),
                payload_mass_kg=float(load.mass_kg), payload_com_world=load.com_world.tolist(),
                stand_kp=float(c._config.stand_kp), stand_kv=float(c._config.stand_kv))
