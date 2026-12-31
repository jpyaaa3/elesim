"""Go2 single-scene perturbations. SI units, world vectors, torques about link COM."""

import numpy as np
from scipy.spatial.transform import Rotation


def _finite(values, shape):
    data = np.asarray(values, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"expected finite {shape} values")
    return data


def pulse(direction_world, impulse_ns, ticks):
    """One half-sine sampled at 10 ms midpoints. Reject infeasible durations."""
    direction = _finite(direction_world, (3,))
    if not isinstance(ticks, (int, np.integer)) or not 5 <= ticks <= 20:
        raise ValueError("duration must span 5 to 20 whole physics ticks")
    if not .1 <= impulse_ns <= 2. or not np.isclose(np.linalg.norm(direction), 1.):
        raise ValueError("expected 0.1–2 N s and a unit world direction")
    envelope = np.sin(np.pi * (np.arange(ticks) + .5) / ticks)
    magnitudes = envelope * (impulse_ns / (.01 * envelope.sum()))
    if magnitudes.max() > 40.:
        raise ValueError("peak exceeds 40 N, resample duration at the same impulse")
    return magnitudes[:, None] * (direction / np.linalg.norm(direction))


def apply_wrench(robot, ab, link_name, point_local_m, force_world_n):
    """Call once before scene.step. Merged links require the surviving parent's frame.

    None addresses the live COM, including any payload. All other points use
    the authored link origin and axes, even on a free root with inertial alignment.
    """
    force = _finite(force_world_n, (3,))
    if np.linalg.norm(force) > 40.:
        raise ValueError("force above 40 N")
    link = robot.get_link(link_name)
    if link.name != link_name:
        raise ValueError("resolve merged link and transform point to parent first")
    ids = [link.idx_local]
    frames = ab.gs.link_ref_frame
    com = _finite(ab.array(robot.get_links_pos(links_idx_local=ids, ref=frames.link_COM)), (3,))
    if point_local_m is None:
        point = com
    else:
        xyz = robot.get_links_pos(links_idx_local=ids, ref=frames.link_origin, relative=True)
        quat = robot.get_links_quat(links_idx_local=ids, relative=True)
        wxyz = _finite(ab.array(quat), (4,))
        rot = Rotation.from_quat(wxyz[[1, 2, 3, 0]])
        point = _finite(ab.array(xyz), (3,)) + rot.apply(_finite(point_local_m, (3,)))
    torque = _finite(np.cross(point - com, force), (3,))
    # Supplying pos as well would apply the lever arm twice.
    robot.apply_links_external_wrench(force=force[None], torque=torque[None], links_idx_local=ids,
                                      ref=frames.link_COM, local=False)
    return dict(link=link_name, point_world_m=point.tolist(), com_world_m=com.tolist(),
                force_world_n=force.tolist(), torque_world_nm=torque.tolist())


def audit_impulse(commands, measured, residual):
    """Audit one pulse with independent applied-wrench readbacks, never contact loads.

    measured[tick, substep, :] is (Fx, Fy, Fz, Tx, Ty, Tz) about the same
    tick-start link COM as the command. residual is the cleared solver buffer
    immediately after the last step. Do not tile commanded values as samples.
    """
    if not commands:
        raise ValueError("missing pulse")
    samples = _finite(measured, (len(commands), 4, 6))
    cleared = _finite(residual, (6,))
    desired = []
    for row in commands:
        lever = _finite(row['point_world_m'], (3,)) - _finite(row['com_world_m'], (3,))
        force = _finite(row['force_world_n'], (3,))
        torque = np.cross(lever, force)
        if not np.allclose(torque, _finite(row['torque_world_nm'], (3,)), atol=1e-9, rtol=1e-6):
            raise ValueError("inconsistent moment arm")
        desired.append(np.r_[force, torque])
    requested = np.asarray(desired)
    target = requested.sum(axis=0) * .01
    applied = samples.sum(axis=(0, 1)) * .0025
    norm = np.linalg.norm
    if not norm(target[:3]) > 0:
        raise ValueError("absent net impulse")
    error = applied - target
    force_error = norm(error[:3]) / norm(target[:3])
    torque_error = norm(error[3:])
    torque_norm = norm(target[3:])
    moment_limit = .02 * torque_norm if torque_norm > 1e-12 else .001
    # Check substeps too. Missing and doubled inputs can cancel in the total.
    delta = samples - requested[:, None, :]
    linear = norm(delta[:, :, :3], axis=2).sum() * .0025
    angular = norm(delta[:, :, 3:], axis=2).sum() * .0025
    # At the edge of a half-sine, losing an entire substep can still
    # satisfy the integrated 1% limit. Check delivery independently.
    expected = requested[:, None, :3]
    active = np.any(expected != 0., axis=2)
    projected = np.sum(samples[:, :, :3] * expected, axis=2)
    doubled = np.isclose(samples[:, :, :3], 2.*expected, rtol=1e-5, atol=1e-8).all(axis=2)
    bad_steps = int(np.count_nonzero(active & ((projected <= 0.) | doubled)))
    passed = (force_error <= .01 and torque_error <= moment_limit
              and linear <= .01 * norm(target[:3]) and angular <= moment_limit
              and not bad_steps and not np.any(cleared))
    return dict(passed=bool(passed), invalid_substeps=bad_steps, target=target.tolist(), applied=applied.tolist(),
                force_relative_error=float(force_error), moment_error_nms=float(torque_error),
                moment_limit_nms=float(moment_limit), residual=cleared.tolist(),
                integrated_force_deviation_ns=float(linear), integrated_moment_deviation_nms=float(angular))
