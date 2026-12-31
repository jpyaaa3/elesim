"""Validated state/force boundary for CPU acados and optional GPU MPPI.

The upstream MuJoCo whole-body controller is deliberately not used here:
Genesis owns the plant, foot kinematics and torque actuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Callable

import numpy as np


LEGS = ("FL", "FR", "RL", "RR")
NOMINAL_HORIZON = 12
NOMINAL_DT = 0.02
NOMINAL_FRICTION = 0.55
NOMINAL_MAX_NORMAL_FORCE_N = 180.0
NOMINAL_SQP_ITERATIONS = 3
NOMINAL_HPIPM_MODE = "robust"


@dataclass(frozen=True)
class MotorBounds:
    """Resolved motor coefficients with shared stages kept as one row.

    Raw-map division and the ramped final bias use host float64, as in the
    torque controller. Expanding the remaining broadcasts needs no arithmetic.
    """
    raw_maps: np.ndarray
    final_map: np.ndarray
    raw_bias: np.ndarray
    final_bias: np.ndarray
    limits: np.ndarray

    def fields(self):
        return self.raw_maps, self.final_map, self.raw_bias, self.final_bias, self.limits

    def first_stage(self):
        return (np.concatenate((self.raw_maps[0], self.final_map), axis=1),
                np.concatenate((self.raw_bias, self.final_bias[0]), axis=1),
                np.concatenate((self.limits, self.limits), axis=1))

    def expanded(self, xp, horizon):
        def stages(value, shape):
            return xp.broadcast_to(value, (horizon, *shape))
        maps = xp.concatenate((stages(self.raw_maps, (4, 3, 3)),
                               stages(self.final_map, (4, 3, 3))), axis=2)
        offsets = xp.concatenate((stages(self.raw_bias, (4, 3)),
                                  stages(self.final_bias, (4, 3))), axis=2)
        limits = stages(xp.concatenate((self.limits, self.limits), axis=1), (4, 6))
        return maps, offsets, limits


@dataclass(frozen=True)
class PyMpcInput:
    com_position: np.ndarray
    com_velocity: np.ndarray
    rpy: np.ndarray
    angular_velocity_body: np.ndarray
    feet_world: np.ndarray
    desired_com_position: np.ndarray
    desired_com_velocity: np.ndarray
    desired_rpy: np.ndarray
    desired_angular_velocity_body: np.ndarray
    footholds_world: np.ndarray
    contacts: np.ndarray
    mass_kg: float
    inertia_body: np.ndarray
    simulation_time_s: float | None = None
    preview_footholds_world: np.ndarray | None = None
    support_loads: np.ndarray | None = None
    hip_offsets_com_body: np.ndarray | None = None
    support_force_floor_n: float = 0.0
    landing_search: np.ndarray | None = None
    actuation_scales: np.ndarray | None = None
    support_torque_maps: np.ndarray | None = None
    support_torque_offsets: np.ndarray | None = None
    support_torque_limits: np.ndarray | None = None
    motor_bounds: MotorBounds | None = None


def _finite_array(name: str, value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True, order="C")
    # For the short state vectors, avoid allocating a mask and dispatching
    # a NumPy reduction per field. Check the owned float64 copy in both cases.
    if result.shape != shape or not (
        all(map(isfinite, result.tolist())) if result.ndim == 1 and result.size <= 12
        else np.isfinite(result).all()
    ):
        raise ValueError(f"PyMPC {name} must be finite with shape {shape}, got {result.shape}")
    return result


def _symmetric_inertia(inertia: np.ndarray) -> bool:
    # The input has already been checked for shape and finiteness. Match
    # allclose(I, I.T) in both directions for every off-diagonal pair.
    a, b, c = inertia.tolist()
    return all(abs(x - y) <= 1e-9 + 1e-6 * min(abs(x), abs(y))
               for x, y in ((a[1], b[0]), (a[2], c[0]), (b[2], c[1])))


def support_load_horizon(contacts: np.ndarray, current: np.ndarray, dt: float) -> np.ndarray:
    """Predict the force multiplier used by the contact-gated torque controller.

    Rows in ``contacts`` are legs; rows in the result are horizon stages. The
    current stage uses the measured gate load, then confirmed stance ramps by
    one controller step per 60 ms. A future planned landing is an estimate:
    actual confirmation can be later and will pause the gait clock.
    """
    contact = np.asarray(contacts, dtype=float)
    if contact.ndim != 2 or contact.shape[0] != 4 or contact.shape[1] < 1:
        raise ValueError("PyMPC contacts must have four legs and a nonempty horizon")
    if not np.all(np.isfinite(contact)) or np.any((contact != 0.) & (contact != 1.)):
        raise ValueError("PyMPC contact schedule must be binary")
    return _loads_for_binary_contacts(contact, current, dt)


def _loads_for_binary_contacts(contact, current, dt):
    load = _finite_array("support_loads", current, (4,))
    if ((load < 0.) | (load > 1.)).any():
        raise ValueError("PyMPC support_loads must be within [0, 1]")
    if not np.isfinite(dt) or dt <= 0.:
        raise ValueError("PyMPC support load horizon dt must be positive")
    # A stage has only four values. Keep the sequential float64 ramp and
    # avoid dispatching several NumPy operations at every prediction step.
    increment = float(dt) / 0.06
    stages = contact.T.tolist()
    previous = (contact[:, 0] * load).tolist()
    stages[0] = previous
    for index in range(1, len(stages)):
        previous = [min(1., value + increment) if active else 0.
                    for active, value in zip(stages[index], previous)]
        stages[index] = previous
    return np.asarray(stages, dtype=float)


def project_support_motor_limits(array, force, loads, maps, offsets, limits):
    """Scale a force ray into both affine motor-torque boxes.

    Scaling preserves unilateral support and the friction cone. An infeasible
    normal-force floor must yield to the actual motor bounds. Zero maps leave
    the existing force projection exactly unchanged.
    """
    direction = array.einsum('...ijk,...ik->...ij', maps, force*loads[..., None])
    nonzero = array.abs(direction) > 1e-12
    divisor = array.where(nonzero, direction, 1.)
    first, second = (-limits-offsets)/divisor, (limits-offsets)/divisor
    valid_bias = array.abs(offsets) <= limits
    low = array.where(nonzero, array.minimum(first, second),
                      array.where(valid_bias, -array.inf, array.inf))
    high = array.where(nonzero, array.maximum(first, second),
                       array.where(valid_bias, array.inf, -array.inf))
    lower = array.maximum(0., array.max(low, axis=-1))
    upper = array.minimum(1., array.min(high, axis=-1))
    scale = array.where(upper >= lower, array.maximum(0., upper), 0.)
    return force*scale[..., None]


def clip_contact_forces(forces: np.ndarray, contacts: np.ndarray, friction: float, cap: float) -> None:
    """Bound an owned four-foot force array in place after solving or filtering."""
    # Both the solver output and the filtered forces pass through here.
    # For four feet, checking the owned doubles directly costs less than
    # building masks and dispatching separate normal and tangent ufuncs.
    if (forces.dtype == np.float64 and forces.shape == (4, 3) and contacts.shape == (4,)
            and type(friction) is float and type(cap) is float and 0. < cap < np.inf):
        rows = forces.tolist()
        for row, active in zip(rows, contacts.tolist()):
            if not active:
                row[:] = (0., 0., 0.)
                continue
            x, y, z = row
            normal = min(z, cap)
            limit = friction * normal
            if not (normal > 0. and 0. < limit < np.inf):
                break
            row[2] = normal
            row[0] = min(max(x, -limit), limit)
            row[1] = min(max(y, -limit), limit)
        else:
            forces[:] = rows
            return

    # Keep the original scalar rounding on non-double inputs and the sign
    # of zero when the friction interval collapses on an unloaded foot.
    if forces.dtype != np.float64 or ((contacts != 0) & (forces[:, 2] <= 0)).any():
        for i, foot in enumerate(forces):
            if contacts[i] == 0:
                foot[:] = 0.
                continue
            normal = float(np.clip(foot[2], 0., cap))
            foot[2] = normal
            foot[:2] = np.clip(foot[:2], -friction * normal, friction * normal)
        return
    np.clip(forces[:, 2], 0., cap, out=forces[:, 2])
    limits = friction * forces[:, 2:3]
    np.clip(forces[:, :2], -limits, limits, out=forces[:, :2])
    forces[contacts == 0] = 0.


class NoFiniteTrajectory(RuntimeError):
    """All sampled force trajectories violated a rollout constraint."""


class PyMpcForceSolver:
    """Translate Genesis/Pinocchio state into PyMPC's world-frame contract."""

    def __init__(
        self,
        *,
        horizon: int = 12,
        dt: float = 0.02,
        friction: float = 0.55,
        max_normal_force_n: float = 180.0,
        solver_factory: Callable[[], object] | None = None,
        backend: str = "acados",
        gpu_samples: int = 4096,
        gpu_iterations: int = 2,
        gpu_seed: int = 42,
    ) -> None:
        if horizon < 2 or dt <= 0 or friction <= 0 or max_normal_force_n <= 0:
            raise ValueError("invalid PyMPC horizon, step, friction or force cap")
        self.horizon = int(horizon)
        self.dt = float(dt)
        self.friction = float(friction)
        self.max_normal_force_n = float(max_normal_force_n)
        if backend not in {"acados", "jax_mppi"}:
            raise ValueError(f"unknown PyMPC backend: {backend}")
        self.backend = backend
        self._last_simulation_time: float | None = None
        if backend == "jax_mppi" and solver_factory is None:
            from .pympc_jax import JaxMppiSolver

            solver_factory = lambda: JaxMppiSolver(
                horizon=self.horizon, dt=self.dt, friction=self.friction,
                max_normal_force_n=self.max_normal_force_n,
                samples=gpu_samples, iterations=gpu_iterations, seed=gpu_seed,
            )
        if solver_factory is None:
            if (
                self.horizon,
                self.dt,
                self.friction,
                self.max_normal_force_n,
            ) != (
                NOMINAL_HORIZON,
                NOMINAL_DT,
                NOMINAL_FRICTION,
                NOMINAL_MAX_NORMAL_FORCE_N,
            ):
                raise RuntimeError(
                    "PyMPC image contains a fixed horizon=12 dt=0.02 mu=0.55 "
                    "fz=180 solver; rebuild it before changing these parameters"
                )
            try:
                import quadruped_pympc.config as upstream_config
                import quadruped_pympc.controllers.gradient.nominal.centroidal_nmpc_nominal as nominal
                from acados_template import AcadosOcpSolver
            except ImportError as exc:
                raise RuntimeError(
                    "Quadruped-PyMPC/acados is not installed in the Sim image"
                ) from exc
            upstream_config.mpc_params.update(
                horizon=self.horizon,
                dt=self.dt,
                mu=self.friction,
                grf_max=self.max_normal_force_n,
                grf_min=0.0,
                use_foothold_optimization=False,
                use_foothold_constraints=False,
                # Align all horizon foot guesses with the current contact
                # geometry before solving. More SQP passes were much slower
                # than this warm start in the real Genesis gait comparison.
                use_warm_start=True,
                num_qp_iterations=NOMINAL_SQP_ITERATIONS,
                solver_mode=NOMINAL_HPIPM_MODE,
            )
            generated = Path(nominal.__file__).parent / "c_generated_code"
            if not (generated / "centroidal_nmpc.json").is_file():
                raise RuntimeError(
                    "PyMPC acados solver was not generated in the image; "
                    "rebuild the development/Sim image with PyMPC enabled"
                )

            class PrebuiltNominal(nominal.Acados_NMPC_Nominal):
                """Load build-time generated code without runtime writes/compiles."""

                def __init__(self) -> None:
                    cfg = upstream_config.mpc_params
                    self.horizon = cfg["horizon"]
                    self.dt = cfg["dt"]
                    self.T_horizon = self.horizon * self.dt
                    self.use_RTI = cfg["use_RTI"]
                    self.use_integrators = cfg["use_integrators"]
                    self.use_warm_start = cfg["use_warm_start"]
                    self.use_foothold_constraints = cfg["use_foothold_constraints"]
                    self.use_static_stability = cfg["use_static_stability"]
                    self.use_zmp_stability = cfg["use_zmp_stability"]
                    self.use_stability_constraints = (
                        self.use_static_stability or self.use_zmp_stability
                    )
                    self.use_DDP = cfg["use_DDP"]
                    self.verbose = cfg["verbose"]
                    self.previous_status = -1
                    self.previous_contact_sequence = np.zeros((4, self.horizon))
                    self.optimal_next_state = np.zeros(24)
                    self.previous_optimal_GRF = np.zeros(12)
                    self.integral_errors = np.zeros(6)
                    self.initial_base_position = np.zeros(3)
                    self.centroidal_model = nominal.Centroidal_Model_Nominal()
                    model = self.centroidal_model.export_robot_model()
                    self.states_dim = model.x.size()[0]
                    self.inputs_dim = model.u.size()[0]
                    self.ocp = self.create_ocp_solver_description(model)
                    self.ocp.code_export_directory = str(generated)
                    self.acados_ocp_solver = AcadosOcpSolver(
                        self.ocp,
                        json_file=str(generated / "centroidal_nmpc.json"),
                        generate=False,
                        build=False,
                    )
                    for stage in range(self.horizon + 1):
                        self.acados_ocp_solver.set(stage, "x", np.zeros(self.states_dim))
                    for stage in range(self.horizon):
                        self.acados_ocp_solver.set(stage, "u", np.zeros(self.inputs_dim))
                    if self.use_RTI:
                        self.acados_ocp_solver.options_set("rti_phase", 1)
                        status = self.acados_ocp_solver.solve()
                        if status != 0:
                            raise RuntimeError(f"PyMPC RTI preparation failed: {status}")

                def reset(self) -> None:
                    """Clear Python and acados warm-start state after a scene reset."""
                    self.previous_status = -1
                    self.previous_contact_sequence = np.zeros((4, self.horizon))
                    self.optimal_next_state = np.zeros(24)
                    self.previous_optimal_GRF = np.zeros(12)
                    self.integral_errors = np.zeros(6)
                    self.initial_base_position = np.zeros(3)
                    self.acados_ocp_solver.reset(reset_qp_solver_mem=True)
                    for stage in range(self.horizon + 1):
                        self.acados_ocp_solver.set(stage, "x", np.zeros(self.states_dim))
                    for stage in range(self.horizon):
                        self.acados_ocp_solver.set(stage, "u", np.zeros(self.inputs_dim))
                    if self.use_RTI:
                        self.acados_ocp_solver.options_set("rti_phase", 1)
                        status = self.acados_ocp_solver.solve()
                        if status != 0:
                            raise RuntimeError(f"PyMPC RTI reset preparation failed: {status}")

            solver_factory = PrebuiltNominal
        self._solver = solver_factory()
        self._maxiter_warning_logged = False

    def reset(self) -> None:
        """Reset a solver implementation's warm start when it supports it."""
        reset = getattr(self._solver, "reset", None)
        if callable(reset):
            reset()
        self._maxiter_warning_logged = False
        self._last_simulation_time = None

    def solve(self, sample: PyMpcInput) -> np.ndarray:
        receive, _ = self._prepare(sample, dispatch=False)
        return receive()

    def dispatch_measured(self, sample: PyMpcInput) -> Callable[[], np.ndarray]:
        """Submit this tick's measured state; receive validates and commits the force."""
        receive, _ = self._prepare(sample, dispatch=callable(getattr(self._solver, "dispatch_control", None)))
        return receive

    def prepare_prediction(self, sample: PyMpcInput):
        return self._prepare(sample, dispatch=True)

    def _prepare(self, sample: PyMpcInput, *, dispatch: bool):
        pos = _finite_array("com_position", sample.com_position, (3,))
        vel = _finite_array("com_velocity", sample.com_velocity, (3,))
        rpy = _finite_array("rpy", sample.rpy, (3,))
        omega = _finite_array("angular_velocity_body", sample.angular_velocity_body, (3,))
        feet = _finite_array("feet_world", sample.feet_world, (4, 3))
        ref_pos = _finite_array("desired_com_position", sample.desired_com_position, (3,))
        ref_vel = _finite_array("desired_com_velocity", sample.desired_com_velocity, (3,))
        ref_rpy = _finite_array("desired_rpy", sample.desired_rpy, (3,))
        ref_omega = _finite_array(
            "desired_angular_velocity_body", sample.desired_angular_velocity_body, (3,)
        )
        footholds = _finite_array("footholds_world", sample.footholds_world, (4, 3))
        preview = (_finite_array("preview_footholds_world", sample.preview_footholds_world, (4, 3))
                   if sample.preview_footholds_world is not None else footholds)
        contacts = _finite_array("contacts", sample.contacts, (4, self.horizon))
        if ((contacts != 0.0) & (contacts != 1.0)).any():
            raise ValueError("PyMPC contact schedule must be binary")
        inertia = _finite_array("inertia_body", sample.inertia_body, (3, 3))
        mass = float(sample.mass_kg)
        if (not np.isfinite(mass) or mass <= 0
                or not _symmetric_inertia(inertia)
                or np.linalg.eigvalsh(inertia).min() <= 0):
            raise ValueError("PyMPC mass and body inertia must be positive")

        state = dict(position=pos, linear_velocity=vel, orientation=rpy, angular_velocity=omega)
        reference = dict(
            ref_position=ref_pos,
            ref_linear_velocity=ref_vel,
            ref_orientation=ref_rpy,
            ref_angular_velocity=ref_omega,
        )
        for index, leg in enumerate(LEGS):
            state[f"foot_{leg}"] = feet[index]
            reference[f"ref_foot_{leg}"] = footholds[index : index + 1]
            if self.backend == "jax_mppi":
                reference[f"preview_foot_{leg}"] = preview[index : index + 1]
        parameters = dict(mass=mass, inertia=inertia.reshape(9))
        if self.backend == "jax_mppi":
            motor_fields = ('support_torque_maps', 'support_torque_offsets', 'support_torque_limits')
            present = [getattr(sample, name) is not None for name in motor_fields]
            if any(present) and not all(present):
                raise ValueError('support motor constraints require maps, offsets and limits together')
            if sample.motor_bounds is not None:
                if any(present):
                    raise ValueError('compact and dense motor constraints are mutually exclusive')
                reference['motor_bounds'] = sample.motor_bounds
            if all(present):
                for name, shape in zip(motor_fields, ((self.horizon, 4, 6, 3),
                                                      (self.horizon, 4, 6), (self.horizon, 4, 6))):
                    reference[name] = _finite_array(name, getattr(sample, name), shape)
                if np.any(reference['support_torque_limits'] <= 0.):
                    raise ValueError('support_torque_limits must be positive')
            floor = float(sample.support_force_floor_n)
            if not np.isfinite(floor) or not 0. <= floor <= self.max_normal_force_n:
                raise ValueError("PyMPC support_force_floor_n must be finite within the normal force cap")
            reference["support_force_floor_n"] = floor
            if sample.landing_search is not None:
                search = _finite_array("landing_search", sample.landing_search, (4,))
                if ((search != 0.) & (search != 1.)).any():
                    raise ValueError("PyMPC landing_search must be binary")
                reference["landing_search"] = search
            if sample.hip_offsets_com_body is not None:
                reference["hip_offsets_com_body"] = _finite_array(
                    "hip_offsets_com_body", sample.hip_offsets_com_body, (4, 3))
            if sample.support_loads is not None:
                reference["support_loads"] = _loads_for_binary_contacts(
                    contacts, sample.support_loads, self.dt)
            if sample.actuation_scales is not None:
                scales = _finite_array('actuation_scales', sample.actuation_scales, (self.horizon,))
                if ((scales < 0.) | (scales > 1.)).any():
                    raise ValueError('PyMPC actuation_scales must be within [0, 1]')
                loads = reference.get('support_loads', contacts.T)
                reference['support_loads'] = loads*scales[:, None]
            now = sample.simulation_time_s
            if now is not None and (not np.isfinite(now) or now < 0):
                raise ValueError("PyMPC simulation time must be finite and nonnegative")
            if (now is not None and self._last_simulation_time is not None
                    and now < self._last_simulation_time):
                raise ValueError("PyMPC simulation time went backwards without reset")
            parameters["elapsed_s"] = (now - self._last_simulation_time
                if now is not None and self._last_simulation_time is not None else 0.0)
        if dispatch:
            receive, wait = self._solver.dispatch_control(state, reference, contacts, **parameters)
        else:
            wait = None
            receive = lambda: self._solver.compute_control(state, reference, contacts, **parameters)

        def finish():
            force, _, _, status = receive()
            grf = self._validate_force(force, status, contacts)
            if self.backend == "jax_mppi":
                self._last_simulation_time = sample.simulation_time_s
            return grf

        return finish, wait

    def _validate_force(self, force, status, contacts):
        status_code = int(status)
        # A finite iterate remains useful when SQP reaches its iteration cap;
        # validate and bound it below. Other acados failures do not produce a
        # control input we are willing to apply.
        accepted_statuses = (0, 2) if self.backend == "acados" else (0,)
        if status_code not in accepted_statuses:
            raise RuntimeError(
                f"PyMPC {self.backend} solve failed with status {status_code}"
            )
        grf = _finite_array("GRF", force, (12,)).reshape(4, 3)
        clip_contact_forces(grf, contacts[:, 0], self.friction, self.max_normal_force_n)
        if status_code == 2 and not self._maxiter_warning_logged:
            print(
                "[go2_pympc] acados reached its iteration limit; "
                "using the finite, bounded force iterate"
            )
            self._maxiter_warning_logged = True
        return grf
