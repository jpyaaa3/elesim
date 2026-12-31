"""Host-only interface tests for the MPPI handoff, without importing Sim."""
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_teacher_plant as plant


@pytest.fixture
def setup(tmp_path, monkeypatch):
    events = []
    order = np.arange(12).reshape(3, 4).T.ravel()
    legs = list(np.arange(6, 18)[np.argsort(order)])
    indices = list(range(6, 18))
    arm = '<link name="plate"><inertial><mass value="4.5"/></inertial></link>'
    body = '<link name="body"><inertial><mass value="15"/></inertial></link>'
    (tmp_path/"arm.physics.urdf").write_text("<robot>"+arm+"</robot>")
    xml = ("<robot>"+body+arm.replace("4.5", "5.0")+"</robot>").encode()
    (tmp_path/"robot.physics.urdf").write_bytes(xml)
    ref = np.arange(12, dtype=float)/12
    cfg = NS(mpc_physical_friction=.8, mpc_joint_armature=.01, mpc_joint_damping=.02,
             mpc_joint_frictionloss=.03, leg_kp=31., leg_kv=.8)

    def writer(key):
        def write(target, dofs_idx_local):
            events.append((key, np.array(target).tolist(), list(dofs_idx_local)))
        return write

    robot = NS(set_dofs_position=writer("q"), set_dofs_kp=writer("kp"), set_dofs_kv=writer("kv"),
               control_dofs_force=writer("force"), control_dofs_position=writer("pd"))
    mover = NS(set_4dof_instant=lambda *home: events.append(("arm", home)))
    impl = NS(samples=4096, iterations=4, dt=.02, horizon=12, seed=0)
    solver = NS(_solver=impl, backend="jax_mppi", friction=.55, max_normal_force_n=160.,
                reset=lambda: events.append(("solver", impl.seed)))
    load = NS(mass_kg=5., com_world=np.ones(3), inertia_world=np.eye(3))
    payload = NS(_arm=robot, _link_names={"plate"}, _mass_override=0., measure=lambda: load)
    c = NS(_leg_dof_idxs=indices, _solver=solver, _dt=.01, _step_i=0, _faulted=False,
           _active=False, _torque_mode_active=False, _prediction=None, _forces=np.zeros(12),
           _force_requested=np.zeros(12), _config=NS(stand_kp=31., stand_kv=.8),
           _state_reader=NS(_physics_contact_force=object()), _payload=payload,
           _normal_contact_forces=lambda: np.arange(4.)+30, _lookahead=True, _solve_stride=2,
           locomotion_stage="stand")

    def adopt(goal):
        c._standing_q = goal
        events.append(("adopt", goal.tolist()))

    c.adopt_external_stand = adopt
    mpc = NS(_mirror=False, _controller=c, _leg_dof_idxs=indices, _home_gait=object(),
             _flat_cts=object(), _configured_flat_cts=True, _posture_hold="", _posture_transition=None,
             reset_locomotion=lambda: events.append(("controller",)),
             set_arm_q_for_metrics=lambda q: events.append(("metrics", q)))

    def scene(seed):
        events.append(("scene", seed))
        return object(), robot, legs, ["x", "y"], [18, 19], mpc, -ref

    def reset_case(scene, robot, legs, names, arms, servo, initial, home):
        assert isinstance(servo, plant.boot.IndependentStand)
        events.append(("reset", initial.tolist()))
        servo.reset_locomotion()
        servo.set_arm_q_for_metrics(home)

    ab = NS(MODEL=tmp_path, URDF_HASH=sha256(xml).hexdigest(), REF=ref, LEG_ORDER=order,
            build_scene=scene, reset_case=reset_case,
            load_app_config=lambda path, mode: NS(go2_locomotion_config=cfg))
    monkeypatch.setattr(plant, "_arm_mover", lambda robot, cfg: mover)
    monkeypatch.setattr(plant.boot, "set_foot_friction", lambda robot, mu: np.full(4, mu))
    built = plant.build(ab)
    home = (-.12, 0., -.57, .57)
    stand, mu, returned = plant.reset(ab, built, home)
    assert returned is mover
    return NS(ab=ab, built=built, stand=stand, mu=mu, home=home, mpc=mpc, c=c, impl=impl,
              load=load, events=events)


def test_reset_and_handoff_preserve_last_motor_order_and_preload(setup):
    x = setup
    assert x.events[:3] == [("scene", 71), ("q", x.ab.REF.tolist(), x.built[2]), ("controller",)]
    assert x.events[5] == ("reset", x.ab.REF.tolist())
    assert x.events[-3:] == [("metrics", x.home), ("arm", x.home), ("force", [0., 0.], [18, 19])]
    assert x.mpc._home_gait is x.mpc._flat_cts is None
    assert not x.mpc._configured_flat_cts
    np.testing.assert_array_equal(x.mu, [.8]*4)
    np.testing.assert_array_equal(x.stand.target, x.ab.REF[x.ab.LEG_ORDER])
    x.stand.ticks = 179
    x.stand.step()
    goal = x.stand.target+.001
    before = len(x.events)
    meta = plant.adopt(x.ab, x.built, x.stand, goal, 226101)
    assert x.events[before:] == [("solver", 226101), ("adopt", goal.tolist())]
    goal.fill(0)
    np.testing.assert_array_equal(x.c._standing_q, x.stand.target+.001)
    assert meta["initial_loads_n"] == [30., 31., 32., 33.]
    assert meta["payload_mass_kg"] == 5.
    assert (meta["samples"], meta["iterations"], meta["seed"]) == (4096, 4, 226101)
    json.dumps(meta, allow_nan=False)


@pytest.mark.parametrize("part,key,bad", [
    ("stand", "ticks", 179), ("mpc", "_home_gait", object()), ("mpc", "_flat_cts", object()),
    ("impl", "iterations", 2), ("impl", "samples", 2048), ("c", "_prediction", object()),
    ("c", "_leg_dof_idxs", list(range(12))), ("c", "_force_requested", np.ones(12)),
    ("c", "_state_reader", NS(_physics_contact_force=None)),
    ("c", "_normal_contact_forces", lambda: np.full(4, np.nan)), ("load", "mass_kg", 4.5),
    ("c", "_payload", None), ("c", "_config", NS(stand_kp=30., stand_kv=.8)),
])
def test_invalid_context_rejected_before_seeding(setup, part, key, bad):
    setup.stand.ticks = 180
    setattr(getattr(setup, part), key, bad)
    with pytest.raises(ValueError):
        plant.adopt(setup.ab, setup.built, setup.stand, setup.stand.target, 226102)
    assert setup.impl.seed == 0


@pytest.mark.parametrize("goal,seed", [
    (np.zeros((1, 12)), 5), (np.full(12, np.nan), 5), (np.zeros(12), -1), (np.zeros(12), 2**32),
])
def test_invalid_handoff_data(setup, goal, seed):
    setup.stand.ticks = 180
    with pytest.raises(ValueError, match="handoff"):
        plant.adopt(setup.ab, setup.built, setup.stand, goal, seed)
