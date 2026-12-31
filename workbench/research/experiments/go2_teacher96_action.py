"""Teacher96 offline action adapter and single-state authority audit.

The public interface consumes the same delivered sample as RobustControl. All
forces are ground-on-foot in heading axes (world vertical), ordered FL FR RL RR.
A projected wrench is a local Jacobian estimate, never a measured body response.
This module owns neither a gait clock nor a motor writer.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

if __package__:
    from .go2_robust_control import JOINT_ORDER, LEG_ORDER, LIMIT, SLEW, bounded
else:
    from go2_robust_control import JOINT_ORDER, LEG_ORDER, LIMIT, SLEW, bounded

LIMITS = np.array([4., 4., 6., .8, .8, .6, .008, .008, 1.])
LIMITS.setflags(write=False)
LEGS = ("FL", "FR", "RL", "RR")
CHANNELS = ("Fx", "Fy", "Fz", "Mx", "My", "Mz", "landing_x", "landing_y", "brake")
MU = .55
NORMAL_CAP = 180.
TOL = 1.e-7


def _array(x, shape):
    a = np.asarray(x, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"expected finite {shape} values")
    return a


def clip_action(action):
    """Input is SI, except the last component which is a blend in [0,1]."""
    result = np.clip(_array(action, (9,)), -LIMITS, LIMITS)
    result[8] = max(0., result[8])
    return result


def feedback_row(sample, command):
    """Serialize a delivered HomeGait sample for the live research loop."""
    return _array(np.r_[command, sample.rpy[0], sample.world_velocity[0],
                        sample.omega[0], sample.loads[0], sample.q[0],
                        sample.dq[0], sample.feet[0].ravel()], (52,))


def target_row(k, position, requested, base, previous_delta):
    """Construct a nominal robust_targets row before replacing the servo target."""
    raw = _array(requested, (12,))
    prior = _array(previous_delta, (12,))
    delta = prior if k % 2 else bounded(raw, prior)
    base = _array(base, (12,))
    return np.r_[k, int(position), raw, delta, base, _apply(base, delta, position)]


def _apply(base, delta, position):
    return base + (delta[LEG_ORDER] if position else delta) if delta.any() else base


def confirmed_support(feedback, previous_feedback, phase, *, allowed=None, surface_z=0.,
                      stamps=None):
    """Two fresh loads and a foot near the surface. Never authorizes a lift.

    Callers with sensor delays must pass (prior, current) load timestamps.
    The live planner's support mask is an additional veto, never a substitute
    for the delivered measurements. z is in the same frame as the foot centers.
    """
    obs = _array(feedback, (52,))
    if previous_feedback is None:
        return np.zeros(4, dtype=bool)
    old = _array(previous_feedback, (52,))
    mask = (obs[12:16] > 5.) & (old[12:16] > 5.)
    ground = _array(np.broadcast_to(surface_z, (4,)), (4,))
    mask &= obs[40:].reshape(4, 3)[:, 2] <= ground + .030
    if stamps is not None:
        a, b = _array(stamps, (2,))
        if a < 0 or a > b or a % 1 or b % 1:
            raise ValueError("invalid load clock")
        mask &= b > a
    if phase.startswith("place_"):
        mask[LEGS.index(phase[6:])] = False
    elif phase not in ("walk", "decel", "catch", "transfer", "settle"):
        mask[:] = False
    if allowed is not None:
        veto = _array(allowed, (4,))
        if not np.isin(veto, [0., 1.]).all():
            raise ValueError("expected a binary planner mask")
        mask &= veto.astype(bool)
    return mask


def wrench_from_forces(arms, forces):
    r = _array(arms, (4, 3))
    f = _array(forces, (4, 3))
    return np.r_[f.sum(axis=0), np.cross(r, f).sum(axis=0)]


def _torque_maps(obs):
    # The original helper maps *foot-on-ground* force to leg torques.
    if __package__:
        from .go2_repair_finish import _reaction_torque
    else:
        from go2_repair_finish import _reaction_torque
    q = obs[16:28][LEG_ORDER].reshape(4, 3)
    axes = Rotation.from_euler("xyz", [*obs[3:5], 0.]).inv().apply(np.eye(3))
    return np.stack([_reaction_torque(q, np.tile(-axis, (4, 1))) for axis in axes], axis=2)


def _servo(obs, position, output):
    kp, kd = (90., 6.) if position else (20., .5)
    dq = obs[28:40]
    low = np.clip(23.5 * (-1. - dq / 30.), -23.5, 0.)
    high = np.clip(23.5 * (1. - dq / 30.), 0., 23.5)
    demand = kp * ((output[JOINT_ORDER] if position else output) - obs[16:28]) - kd * dq
    return kp, demand, low, high


def motor_write(feedback, position, output):
    """Leg-major *write*, not a measurement of position-servo torque.

    Force write parity requires a synchronous local q/dq and unit domain gains.
    This helper is for privileged offline verification, never actor features.
    """
    goal = _array(output, (12,))
    if position:
        return goal
    _, tau, low, high = _servo(_array(feedback, (52,)), position, goal)
    return np.clip(tau, low, high)[LEG_ORDER]


def _solve(A, b, origin, cap, maps, lo, hi):
    """Convex least squares on actual circular friction cones and torque boxes.

    x denotes forces for the nominal solve, force differences for the residual.
    The latter's feasible origin is the verified nominal distribution.
    """
    n = len(cap)
    normal = np.eye(3*n)[2::3]
    # Nominal constraints can bind within solver roundoff. A frozen joint is
    # one equality, not two opposing (and possibly inconsistent) inequalities.
    if lo.max() > TOL or hi.min() < -TOL:
        return None
    lo, hi = np.minimum(lo, 0.), np.maximum(hi, 0.)
    fixed = (hi-lo) <= 1.e-10
    free_maps = maps[~fixed]
    linear = np.vstack((normal, -normal, free_maps, -free_maps))
    offset = np.r_[origin[2::3], cap - origin[2::3], -lo[~fixed], hi[~fixed]]

    def constraints(x):
        f = (x + origin).reshape(n, 3)
        return np.r_[linear @ x + offset, MU*f[:, 2] - np.linalg.norm(f[:, :2], axis=1)]

    def jac(x):
        xy = (x + origin).reshape(n, 3)[:, :2]
        unit = xy / np.maximum(np.linalg.norm(xy, axis=1)[:, None], 1.e-12)
        out = MU * normal
        i = np.arange(n)
        out[i, 3*i] = -unit[:, 0]
        out[i, 3*i+1] = -unit[:, 1]
        return np.vstack((linear, out))

    gram, linear_term = A.T @ A, A.T @ b
    free = np.linalg.solve(gram, linear_term)
    if constraints(free).min() >= -1.e-10 and not fixed.any():
        return free
    rules = [{"type": "ineq", "fun": constraints, "jac": jac}]
    if fixed.any():
        pins = maps[fixed]
        rules.append({"type": "eq", "fun": lambda x: pins @ x, "jac": lambda x: pins})
    result = minimize(lambda x: .5*x @ gram @ x - linear_term @ x, np.zeros(3*n),
                      jac=lambda x: gram @ x - linear_term, method="SLSQP",
                      constraints=rules,
                      options={"ftol": 1.e-10, "maxiter": 80})
    if (not result.success or not np.isfinite(result.x).all() or constraints(result.x).min() < -TOL
            or np.max(abs(maps[fixed] @ result.x), initial=0.) > TOL):
        return None
    return result.x


@dataclass
class Projection:
    output: np.ndarray       # leg-major position or joint-major torque-mode PD goal
    delta: np.ndarray        # combined, rate-limited joint-major residual
    support: np.ndarray
    arms: np.ndarray
    nominal: np.ndarray
    forces: np.ndarray       # incremental forces only, in current heading axes
    achieved: np.ndarray     # modeled incremental wrench before the physics step
    error: np.ndarray
    active: np.ndarray       # decisions possible here, not proof of body motion
    reason: str
    unsupported: tuple[str, ...] = CHANNELS[6:]


def project_action(action, feedback, previous_feedback, phase, target, *,
                   base_position, previous_delta, previous_forces=None, allowed=None,
                   loads=None, surface_z=0., stamps=None):
    """One delivered state, using the same force adapter for teacher and student.

    base_position is sample.pos[0] in world metres. previous_delta is the actual
    combined residual, not a replay of the parent's unmodified delta. Rotate
    previous_forces to the current heading frame and clear newly joined legs
    before calling. Supply the planner's [0,1] load ramp in loads. Omitting it
    means already-at-full-load supports. Event channels need upstream planning
    and are explicitly inactive at this last-servo interface.
    """
    u = clip_action(action)
    obs = _array(feedback, (52,))
    row = _array(target, (50,))
    prior = _array(previous_delta, (12,))
    if row[0] < 0 or row[0] % 1 or row[1] not in (0, 1) or np.max(abs(prior)) > LIMIT:
        raise ValueError("invalid servo clock, mode or prior")
    position = bool(row[1])
    raw, base = row[2:14], row[26:38]
    if not np.array_equal(_apply(base, row[14:26], position), row[38:]):
        raise ValueError("inconsistent nominal servo order")
    old = np.zeros((4, 3)) if previous_forces is None else _array(previous_forces, (4, 3))
    ramp = np.ones(4) if loads is None else _array(loads, (4,))
    if np.min(ramp) < 0 or np.max(ramp) > 1:
        raise ValueError("invalid support ramp")
    support = confirmed_support(obs, previous_feedback, phase, allowed=allowed,
                                surface_z=surface_z, stamps=stamps) & (ramp > 0)
    origin = _array(base_position, (3,))
    arms = Rotation.from_euler("z", -obs[5]).apply(obs[40:].reshape(4, 3) - origin)
    delta = prior if row[0] % 2 else bounded(raw, prior)
    baseline = _apply(base, delta, position)
    out = Projection(baseline, delta, support, arms, np.zeros((4, 3)), np.zeros((4, 3)),
                     np.zeros(6), u[:6].copy(), np.zeros(9, dtype=bool), "hold")
    if row[0] % 2:
        return out
    if support.sum() < 2:
        out.reason = "insufficient_support"
        return out
    maps = _torque_maps(obs)[support]
    if np.max(np.linalg.cond(maps)) > 100.:
        out.reason = "ill_conditioned"
        return out
    n = len(maps)
    idx = LEG_ORDER.reshape(4, 3)[support].ravel()
    M = block_diag(*maps)
    cap = NORMAL_CAP * ramp[support]
    kp, demand, lo, hi = _servo(obs, position, baseline)
    tau = np.clip(demand, lo, hi)[idx]
    # 10 N load mismatch and 1 N m torque mismatch have equal weight.
    nominal = _solve(np.vstack((M, .1*np.eye(3*n)[2::3])),
                     np.r_[tau, .1*obs[12:16][support]], np.zeros(3*n), cap,
                     M, lo[idx], hi[idx])
    if nominal is None:
        out.reason = "nominal_infeasible"
        return out
    out.nominal[support] = nominal.reshape(n, 3)
    out.active[:6] = True
    if not u[:6].any():
        out.reason = "zero" if not u[6:].any() else "event_requires_planner"
        return out

    # Respect both the modeled foot torques and the actual nominal PD demand.
    # Saturated v10 joints cannot provide additional authority on this tick.
    lower = np.maximum(-LIMIT, prior-SLEW)
    upper = np.minimum(LIMIT, prior+SLEW)
    low = np.maximum(lo-demand, kp*(lower-delta))
    high = np.minimum(hi-demand, kp*(upper-delta))
    freeze = (demand < lo) | (demand > hi) | (raw != delta)
    low[freeze] = high[freeze] = 0.
    r = arms[support]
    A = np.vstack((np.tile(np.eye(3), (1, n)),
                   np.cross(r[:, None], np.eye(3)).reshape(-1, 3).T))
    ridge = np.sqrt(.02) / 6.
    smooth = np.sqrt(.05) / 6.
    design = np.vstack((A / LIMITS[:6, None], ridge*np.eye(3*n), smooth*np.eye(3*n)))
    rhs = np.r_[u[:6]/LIMITS[:6], np.zeros(3*n), smooth*old[support].ravel()]
    change = _solve(design, rhs, nominal, cap, M,
                    np.maximum(low[idx], lo[idx]-M@nominal),
                    np.minimum(high[idx], hi[idx]-M@nominal))
    if change is None:
        out.active[:] = False
        out.reason = "projection_failed"
        return out
    requested = raw.copy()
    requested[idx] += (M @ change) / kp
    combined = bounded(requested, prior)
    output = _apply(base, combined, position)
    _, new_tau, _, _ = _servo(obs, position, output)
    actual = np.clip(new_tau, lo, hi)[idx] - tau
    if np.max(abs(actual-M@change)) > TOL:
        out.active[:] = False
        out.reason = "motor_mismatch"
        return out
    out.output, out.delta = output, combined
    out.forces[support] = change.reshape(n, 3)
    out.achieved = wrench_from_forces(arms, out.forces)
    out.error = u[:6] - out.achieved
    out.reason = "projected" if np.max(abs(actual)) > TOL else "no_motor_change"
    return out


class LandingLatch:
    """Consume only a prepared offset at a planner-approved swing edge.

    The caller freezes the resulting target for this swing and retains its own
    IK, transfer veto, footprint registration and touchdown checks. No offsets
    are issued to an already loaded foot.
    """

    def __init__(self):
        self.pending = None

    def prepare(self, k, next_leg, action):
        if k < 0 or k % 2 or next_leg not in (None, 0, 1, 2, 3):
            raise ValueError("invalid swing decision")
        self.pending = None if next_leg is None else (k, next_leg, clip_action(action)[6:8])

    def consume(self, k, leg, target_world, yaw, *, authorized, loaded):
        destination = _array(target_world, (3,))
        ready, self.pending = self.pending, None
        if (not authorized or loaded or ready is None or ready[0] != k-k%2
                or ready[1] != leg or not ready[2].any()):
            return destination
        if not np.isfinite(yaw):
            raise ValueError("nonfinite swing heading")
        return destination + Rotation.from_euler("z", yaw).apply(np.r_[ready[2], 0.])


class BrakeBlend:
    """One causal decision per stop, with an unchanged 24-tick deadline."""

    def __init__(self):
        self.release = self.start = self.weight = None
        self.initial = self.previous = 1.

    def factor(self, k, release, nominal, action, *, moving=False):
        """Call at the CTS ramp, before inference. None means no valid decision."""
        if not 0. <= nominal <= 1. or k < 0 or k % 1:
            raise ValueError("invalid deceleration")
        if moving or release is None:
            self.__init__()
            return nominal
        if release < 0 or release > k or release % 1:
            raise ValueError("invalid release")
        if release != self.release:
            self.__init__()
            self.release = release
        if k >= release + 24:
            self.previous = 0.
            return 0.
        if self.weight is None and k % 2 == 0 and action is not None:
            self.weight = clip_action(action)[8]
            self.start = k
            self.initial = nominal
        if not self.weight or k == self.start:
            self.previous = nominal
            return nominal
        fraction = (release + 24 - k) / (release + 24 - self.start)
        gentler = self.initial * fraction
        result = nominal + self.weight * (gentler - nominal)
        self.previous = min(self.previous, result)
        return self.previous


def bounded_event(recompute, *, base, previous_delta, position, feedback):
    """Backtrack a planned event with a side-effect-free IK/CTS callback.

    recompute(scale) must return the *total* proposed target including v10 and
    any force correction, in servo order. Only commit its planner state once
    the returned scale is selected. Reject excess corrections before clipping
    could silently change their direction. Zero always delegates to the parent.
    """
    q = _array(base, (12,))
    prior = _array(previous_delta, (12,))
    obs = _array(feedback, (52,))
    for scale in (1., .5, .25, .125, .0625):
        goal = _array(recompute(scale), (12,))
        change = goal-q
        joint = change[JOINT_ORDER] if position else change
        _, tau, low, high = _servo(obs, position, goal)
        if (np.max(abs(joint)) <= LIMIT and np.max(abs(joint-prior)) <= SLEW
                and np.all((low <= tau) & (tau <= high))):
            return scale, goal
    return 0., _array(recompute(0.), (12,))


def _verify_tape(tape):
    """Prove the synchronous, unit-gain assumptions and all zero-action writes."""
    rows, obs, t, write = (tape[name] for name in ("rows", "robust_feedback", "robust_targets", "write"))
    n = len(t)
    rows = rows[:n]
    stamp = tape["rl_sensors"][:, :2]
    if (t.shape != (n, 50) or obs.shape != (n, 52) or rows.shape != (n, 59)
            or write.shape != (n, 19) or not np.isfinite(t).all() or not np.isfinite(obs).all()
            or not np.isfinite(write).all() or not np.isfinite(rows).all()
            or tape["servo_gain"].size or not np.array_equal(t[:, 0], np.arange(n))
            or not np.array_equal(rows[:, 0], t[:, 0]) or not np.all(stamp == t[:, :1])
            or not np.array_equal(obs[:, 16:], rows[:, 20:56])
            or not np.array_equal(obs[:, 12:16], rows[:, 10:14])
            or not np.array_equal(obs[:, 6:12], rows[:, 14:20])
            or not np.allclose(np.rad2deg(obs[:, 3:6]), rows[:, 4:7], rtol=0., atol=1.e-10)
            or not np.array_equal(write[:, 1], t[:, 1]) or not np.isin(t[:, 1], [0., 1.]).all()
            or not (write[:, 0] == 1).all()):
        raise ValueError("unsupported sensor delay, servo gain, or writer tape")
    # Vectorized replay of the same joint-major bound and odd-tick hold.
    prior = np.vstack((np.zeros(12), t[:-1, 14:26]))
    delta = np.clip(np.clip(t[:, 2:14], -LIMIT, LIMIT), prior-SLEW, prior+SLEW)
    delta[1::2] = prior[1::2]
    if not np.array_equal(delta, t[:, 14:26]):
        raise ValueError("different v10 limits or update clock")
    position = t[:, 1].astype(bool)
    delta[position] = delta[position][:, LEG_ORDER]
    goal = t[:, 26:38].copy()
    changed = delta.any(axis=1)
    goal[changed] += delta[changed]
    if (goal.tobytes() != t[:, 38:].tobytes()
            or not np.array_equal(goal[position], write[position, -12:])):
        raise ValueError("zero-action target or position write mismatch")
    dq = obs[:, 28:40]
    demand = 20.*(goal-obs[:, 16:28]) - .5*dq
    torque = np.clip(demand, np.clip(23.5*(-1.-dq/30.), -23.5, 0.),
                     np.clip(23.5*(1.-dq/30.), 0., 23.5))
    error = np.max(abs(torque[~position][:, LEG_ORDER] - write[~position, -12:]), initial=0.)
    if error > 3.e-6:
        raise ValueError("force write mismatch")
    return obs, t, rows, tape["robust_phase"], float(error)


def audit_authority(base, inventory_path, ranks=None):
    """Signed, single-step motor probes on pinned development traces only."""
    from collections import Counter, defaultdict
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path
    from .go2_teacher96_solver import inventory, support_trace

    groups = defaultdict(list)
    for entry in inventory(inventory_path, ranks):
        groups[entry["sha256"]].append(entry)
    ticks = fallback = found = 0
    max_error = 0.
    status = Counter()
    per_axis = {key: Counter() for key in CHANNELS[:6]}
    decisions = {}
    exceptions = []
    for pin, records in groups.items():
        data = (Path(base) / records[0]["relative_to_bound320"]).read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError("archive hash mismatch")
        with np.load(BytesIO(data), allow_pickle=False) as tape:
            obs, targets, rows, phase, error = _verify_tape(tape)
        max_error = max(max_error, error)
        ticks += len(targets)
        _, ramp = support_trace(obs, phase)
        for record in records:
            tick = int(record["tick"])
            if phase[tick] != record["controller_phase"] or len(targets) != int(record["end_exclusive"]):
                raise ValueError("mismatched event clock")
            start = tick - tick%2
            for k in range(start, max(-1, tick-49), -2):
                def probe(u):
                    return project_action(u, obs[k], obs[k-1] if k else None, phase[k], targets[k],
                                          base_position=rows[k, 1:4], loads=ramp[k],
                                          previous_delta=targets[k-1, 14:26] if k else np.zeros(12))
                neutral = probe(np.zeros(9))
                if neutral.output.tobytes() != targets[k, 38:].tobytes():
                    raise ValueError("zero probe changed the baseline")
                if neutral.active[:6].any():
                    break
            if not neutral.active.any():
                decisions[record["rank"]] = None
                continue
            decisions[record["rank"]] = k
            found += 1
            fallback += int(k != start)
            position = bool(targets[k, 1])
            before = motor_write(obs[k], position, neutral.output)
            for axis, name in enumerate(CHANNELS[:6]):
                for sign in (-1., 1.):
                    u = np.zeros(9)
                    u[axis] = sign * LIMITS[axis]
                    result = probe(u)
                    status[result.reason] += 1
                    after = motor_write(obs[k], position, result.output)
                    changed = (np.max(abs(after-before)) > TOL
                               and np.any(before.astype(np.float32) != after.astype(np.float32)))
                    if not changed:
                        verdict = "unchanged"
                    elif sign * result.achieved[axis] > TOL:
                        verdict = "aligned"
                    elif sign * result.achieved[axis] < -TOL:
                        verdict = "reversed"
                    else:
                        verdict = "cross_axis_only"
                    per_axis[name][verdict] += 1
                    if verdict != "aligned":
                        exceptions.append(dict(rank=int(record["rank"]), tick=k, channel=name,
                                               sign=sign, verdict=verdict, reason=result.reason))
    return dict(scope="single-state motor and modeled wrench only", tapes=len(groups),
                zero_target_ticks=ticks, max_force_write_error_Nm=max_error,
                anchors=len(decisions), direct=found-fallback, earlier=fallback,
                unavailable=len(decisions)-found, decision_ticks=decisions,
                probes=dict(status), by_axis=per_axis, exceptions=exceptions,
                unsupported=list(CHANNELS[6:]),
                body_response_verified=False, training_labels=0)


def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="workbench/evidence/generated/go2-gen2-1222g1/inc235/bound320")
    parser.add_argument("--inventory", default="workbench/evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv")
    parser.add_argument("--ranks", help="comma-separated subset, default all public anchors")
    args = parser.parse_args(argv)
    print(json.dumps(audit_authority(args.base, args.inventory, args.ranks), indent=2))


if __name__ == "__main__":
    main()
