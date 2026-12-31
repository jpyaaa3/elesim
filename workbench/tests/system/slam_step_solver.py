"""Local probes for the Sim walk trial, attached after PyMPC warm-up.

Fields are inclusive milliseconds on the simulation thread, accumulated per
tick only when called. In particular:

* walk_sample includes walk_bridge, walk_pin, walk_payload and walk_foothold.
  walk_state_read includes all reads. Only walk_sample_read is nested
  inside walk_sample. The feedback prefetch may run before walk_step.
* walk_torques includes constraints, dispatch, swing, receive and projection.
  solver_overlap is the dispatch-return to receive-entry interval, including
  swing when solving. Swing also runs on ticks without a solve.
* solver_dispatch includes jax_dispatch (including jax_pack and jax_submit).
  solver_receive includes jax_result (existing host materialization and
  warm-start commit) and solver_validate. Wall minus thread CPU includes OS
  preemption as well as waits. These probes cannot measure kernel duration.
"""
from contextlib import ExitStack, contextmanager
from threading import get_ident
import time
from unittest.mock import patch


_CLOCK_PAIRS = ("solver_dispatch", "solver_overlap", "solver_receive",
                "jax_dispatch", "jax_pack", "jax_submit", "jax_result", "walk_sample", "walk_sample_read",
                "walk_state_read", "walk_gait", "walk_payload", "walk_bridge", "walk_pin", "walk_torques")
SOLVER_FIELDS = (
    "walk_step", "walk_foothold", "walk_constraints",
    "walk_swing", "walk_projection", "walk_force_write",
    "solver_validate",
    *_CLOCK_PAIRS, *(name + "_cpu" for name in _CLOCK_PAIRS),
)


@contextmanager
def profile_solver(timing):
    """Observe existing calls and callbacks without touching device buffers."""
    from elesim_sim.robot.go2 import pympc_controller as controller

    walk = timing.scene.go2._controller
    solver = getattr(walk, "_solver", None)
    if getattr(solver, "backend", None) != "jax_mppi":
        raise ValueError("solver profiling requires the Sim PyMPC jax_mppi controller")
    backend = solver._solver
    owner = get_ident()
    active = set()

    def add(name, seconds):
        row = timing.current
        row[name] = row.get(name, 0.) + seconds * 1000.

    def timed(method, name, parent=None):
        paired = name in _CLOCK_PAIRS

        def invoke(*args, **kwargs):
            # Pinocchio and the controller module can have other callers.
            # Payload.apply and observe_without_dynamics may call measure.
            if (get_ident() != owner or name in active
                    or (parent is not None and parent not in active)):
                return method(*args, **kwargs)
            active.add(name)
            start = time.perf_counter()
            if paired:
                cpu = time.thread_time()
            try:
                return method(*args, **kwargs)
            finally:
                if paired:
                    add(name + "_cpu", time.thread_time() - cpu)
                add(name, time.perf_counter() - start)
                active.remove(name)

        return invoke

    original_submit = backend.dispatch_control
    original_dispatch = solver.dispatch_measured
    submit = timed(original_submit, "jax_dispatch")
    dispatch = timed(original_dispatch, "solver_dispatch")

    def submit_measured(*args, **kwargs):
        if get_ident() != owner or "solver_dispatch" not in active:
            return original_submit(*args, **kwargs)
        finish, wait = submit(*args, **kwargs)
        return timed(finish, "jax_result", "solver_receive"), wait

    def dispatch_measured(*args, **kwargs):
        if get_ident() != owner:
            return original_dispatch(*args, **kwargs)
        finish = timed(dispatch(*args, **kwargs), "solver_receive")
        returned, cpu = time.perf_counter(), time.thread_time()

        def receive():
            if get_ident() == owner:
                add("solver_overlap", time.perf_counter() - returned)
                add("solver_overlap_cpu", time.thread_time() - cpu)
            return finish()

        return receive

    with ExitStack() as stack:
        def probe(obj, attr, name, parent=None):
            stack.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), name, parent)))

        probe(walk, "_step", "walk_step")
        probe(walk, "_sample", "walk_sample")
        probe(walk, "_torques", "walk_torques")
        probe(walk, "_airborne_torques", "walk_swing")
        probe(walk._entity, "control_dofs_force", "walk_force_write", "walk_step")
        # Entering walk replaces the gait instance after probes were attached.
        probe(controller.ContactGatedGait, "update", "walk_gait", "walk_sample")
        if walk._state_reader is not None:
            probe(walk._state_reader, "read", "walk_state_read")
            probe(walk._state_reader, "read", "walk_sample_read", "walk_sample")
        probe(walk._bridge, "read_pin_q_dq", "walk_bridge", "walk_sample")
        for method in ("forwardKinematics", "updateFramePlacement", "ccrba",
                       "computeJointJacobians", "centerOfMass", "getFrameJacobian"):
            probe(walk._pin, method, "walk_pin", "walk_sample")
        if walk._payload is not None:
            for method in ("apply", "measure", "observe_without_dynamics"):
                probe(walk._payload, method, "walk_payload", "walk_sample")
        probe(controller, "stance_end_foothold", "walk_foothold", "walk_sample")
        probe(controller, "support_actuator_constraints", "walk_constraints", "walk_torques")
        probe(controller, "project_support_motor_limits", "walk_projection", "walk_torques")
        probe(solver, "_validate_force", "solver_validate", "solver_receive")
        for method in ("pack", "pack_compact"):
            probe(backend._input_layout, method, "jax_pack", "jax_dispatch")
        probe(backend, "_optimize", "jax_submit", "jax_dispatch")
        stack.enter_context(patch.object(backend, "dispatch_control", submit_measured))
        stack.enter_context(patch.object(solver, "dispatch_measured", dispatch_measured))
        try:
            yield
        finally:
            # Any deferred callbacks are transparent once the trial closes.
            owner = None
