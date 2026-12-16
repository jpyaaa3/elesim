"""Fresh controller state for Go2 torque scenarios without Genesis or a live solver."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from elesim_sim.robot.go2.locomotion.types import Go2Command
from elesim_sim.robot.go2.pympc_controller import ContactGatedGait, PyMpcGenesisController
from elesim_sim.robot.go2.pympc_solver import PyMpcInput


def sample() -> PyMpcInput:
    feet = np.array([[0.2, 0.1, 0.02], [0.2, -0.1, 0.02],
                     [-0.2, 0.1, 0.02], [-0.2, -0.1, 0.02]])
    return PyMpcInput(
        com_position=np.array([1.0, 2.0, 0.3]),
        com_velocity=np.array([0.1, 0.2, 0.0]),
        rpy=np.array([0.01, 0.02, 0.03]),
        angular_velocity_body=np.array([0.0, 0.0, 0.1]),
        feet_world=feet,
        desired_com_position=np.array([1.1, 2.1, 0.3]),
        desired_com_velocity=np.array([0.2, 0.1, 0.0]),
        desired_rpy=np.array([0.0, 0.0, 0.04]),
        desired_angular_velocity_body=np.array([0.0, 0.0, 0.1]),
        footholds_world=feet.copy(),
        contacts=np.array([[1, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 1]]),
        mass_kg=18.0,
        inertia_body=np.diag([0.2, 0.5, 0.5]),
    )


def _torque_config(**overrides):
    values = dict(
        gait_hz=2.5,
        gait_duty=0.6,
        force_filter_alpha=1.0,
        optimization_friction=0.55,
        fz_max_n=180.0,
        torque_warmup_s=0.0,
        torque_ramp_s=0.001,
        aux_kp=0.0,
        aux_kv=0.0,
        tau_filter_alpha=1.0,
        joint_damping=.1,
        leg_kv_damping=1.,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _init_contact_state(controller, elapsed_s=0.0):
    controller._braking_supported_since = None
    controller._base_velocity_world = np.zeros(3)
    controller._contact_gait = ContactGatedGait()
    controller._contact_gait.prime([50.] * 4, dt=.04)
    controller._contact_gait.time = elapsed_s
    controller._contact_gait.phase_rate = 1.0
    controller._was_searching = np.zeros(4, dtype=bool)
    controller._search_targets = np.zeros((4, 3))
    controller._search_min_z = np.zeros(4)
    controller._touchdown_depths = np.full(4, .008)
    controller._normal_contact_forces = lambda: np.full(4, 50.)
    controller._reachable_target = lambda _leg, target, **_kwargs: target.copy()


def _init_torque_controller(controller, *, elapsed_s=1.0, config=None):
    _init_contact_state(controller, elapsed_s)
    controller._metrics = None
    controller._contact_diagnostics = None
    controller._step_i = 0
    controller._solve_stride = 2
    controller._solver = SimpleNamespace(
        solve=lambda _sample: np.tile([0.0, 0.0, 50.0], (4, 1)), backend='jax_mppi', dt=.02,
    )
    controller._timing_sink = None
    controller._settling = False
    controller._config = config or _torque_config()
    phase = (elapsed_s * controller._config.gait_hz + np.array([0., .5, .5, 0.])) % 1.
    controller._contact_gait.swing_progress = np.clip(
        (phase - controller._config.gait_duty) / (1. - controller._config.gait_duty), 0., 1.)
    controller._contact_gait._swinging[:] = True
    controller._sim_time = elapsed_s
    controller._walk_started_s = 0.0
    controller._last_contacts = np.ones(4)
    controller._force_requested = np.zeros((4, 3))
    controller._forces = np.zeros((4, 3))
    controller._tau_filt = np.zeros(12)
    controller._tau_limited = np.zeros(12)
    controller._tau_raw = np.zeros(12)
    controller._swing_starts = np.zeros((4, 3))
    controller._touchdowns = np.zeros((4, 3))
    controller._cmd = Go2Command(vx=.8)
    controller._tau_lim = np.full(12, 100.0)
    controller._swing_velocity_limits = np.full(12, 30.)
    controller._bridge = SimpleNamespace(last_q=np.zeros(19))
    controller._kin = SimpleNamespace(ready_q=np.ones(12))
    controller._leg_dof_idxs = list(range(12))
    controller._entity = SimpleNamespace(
        get_dofs_position=lambda **_kwargs: np.zeros(12),
        set_dofs_damping=lambda *_args, **_kwargs: None,
    )


def controller():
    c = PyMpcGenesisController.__new__(PyMpcGenesisController)
    _init_torque_controller(c, elapsed_s=.32,
        config=_torque_config(aux_kv=2.))
    c._base_velocity_world = np.array([.3, .1, .2])
    c._stance_reference = np.zeros(12)
    c._dt = .01
    state = replace(sample(), rpy=np.zeros(3))
    state.contacts[:] = 1.
    c._last_contacts[:] = 1.
    return c, state


# GO2 ready-pose geometry: x is controlled by thigh/calf, z by calf.
# The reverse body translation's raw joint drag has an upward component.
JACOBIAN = np.array([[0., -.265, -.1325], [.265, 0., 0.], [.0955, 0., -.1669]])


def search_controller(backend='jax_mppi', *, deep=False, settling=False):
    c, state = controller()
    c._cmd = Go2Command()  # Landing must also complete while braking to stop.
    c._solver.backend = backend
    c._settling = settling
    state.contacts[:] = 0.
    state.feet_world[:] = [0., 0., .023]
    c._last_contacts[:] = 0.
    c._contact_gait.search[:] = True
    c._contact_gait.load[:] = 0.
    if deep:
        c._contact_gait.swing_progress[:] = 1.
        c._touchdowns[:] = [0., 0., -.1]
    else:
        c._contact_gait.swing_progress[:] = .8
    return c, state
