"""Post-step, pre-restoration external arm clearance on a level plane.

Each node has its own measured angle. The articulated collision spheres
include the full claw stroke, matching Sim's command admission geometry.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_gen2_arm_table import ARM_ORDER


def nodes(q, mount):
    """Link origins in base coordinates, and per-node cumulative pitch."""
    angle = np.cumsum(q[:, 2:], axis=1)
    c, s = np.cos(angle), np.sin(angle)
    x = mount[0] + q[:, :1] + .041 + .05*(np.cumsum(c, axis=1)-c)
    z = -.05*(np.cumsum(s, axis=1)-s)
    roll = q[:, 1:2]
    y = mount[1] - np.sin(roll)*z
    z = mount[2] + .103 + np.cos(roll)*z
    return np.stack([x, y, z], axis=-1), c, s


def margins(guard, boxes, q, base):
    """Return body and floor gaps in metres, one row per physical step."""
    if (q.ndim != 2 or not len(q) or q.shape[1] != 12 or base.shape != (len(q), 6)
            or not np.isfinite(q).all() or not np.isfinite(base).all() or len(boxes) != 3):
        raise ValueError("missing measured arm or body pose")
    rot = Rotation.from_euler("xyz", base[:, 3:], degrees=True).as_matrix()
    result = np.empty((len(q), 2))
    for a in range(0, len(q), 128):
        block = slice(a, a+128)
        origin, c, s = nodes(q[block], guard.mount)
        j = guard.node
        roll = q[block, 1:2]
        x = origin[:, j, 0] + c[:, j]*guard.dx + s[:, j]*guard.dz
        radial = c[:, j]*guard.dz - s[:, j]*guard.dx
        y = origin[:, j, 1] + np.cos(roll)*guard.dy - np.sin(roll)*radial
        z = origin[:, j, 2] + np.sin(roll)*guard.dy + np.cos(roll)*radial
        up = rot[block, 2, :]
        floor = base[block, 2:3] + up[:, :1]*x + up[:, 1:2]*y + up[:, 2:]*z
        body = np.full(len(x), np.inf)
        for center, half in boxes:
            squared = sum(np.maximum(abs(p-o)-r, 0.)**2
                          for p, o, r in zip((x, y, z), center, half, strict=True))
            body = np.minimum(body, (np.sqrt(squared)-guard.radius).min(axis=1))
        result[block, 0] = body
        result[block, 1] = (floor-guard.radius).min(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("invalid sphere distances")
    return result


def audit(z, guard, boxes):
    rows, q = z["rows"], z["arm_measured"]
    n = len(z["write"])
    if (n < 1 or rows.shape != (n+1, 59) or q.shape != (n, 12)
            or not np.array_equal(rows[:, 0], np.arange(n+1))
            or list(z["arm_joint_names"]) != ARM_ORDER):
        raise ValueError("inconsistent arm order or clock")
    base = rows[1:, 1:7]
    gaps = margins(guard, boxes, q.astype(float), base)
    result = dict(ticks=n, fault=str(z["fault"]), contacts=len(z["domain_contacts"]),
                  promote=False, substeps_verified=False)
    for i, name in enumerate(("body", "floor")):
        k = int(gaps[:, i].argmin())
        lost = np.flatnonzero(gaps[:, i] <= .020)
        result[name] = dict(minimum_mm=float(1000*gaps[k, i]), state_tick=k+1,
                            first_violation=int(lost[0])+1 if lost.size else None)
    if "held_samples" in z:
        ticks = z["held_ticks"]
        samples = z["held_samples"]
        names = list(z["links"])
        if (samples.shape != (len(ticks), 14+7*len(names))
                or not np.array_equal(ticks[-n:], np.arange(1, n+1))
                or not np.array_equal(samples[-n:, :12], q)):
            raise ValueError("unaligned measured link poses")
        pos = samples[-n:, 14:14+3*len(names)].reshape(n, -1, 3)
        links = pos[:, [names.index(f"node{i}") for i in range(10)]]
        rot = Rotation.from_euler("xyz", base[:, 3:], degrees=True).as_matrix()
        measured = (links-base[:, None, :3]) @ rot
        expected = nodes(q.astype(float), guard.mount)[0]
        error = np.linalg.norm(measured-expected, axis=2).max()
        if not np.isfinite(error) or error > 1.e-5:
            raise ValueError("link and joint measurements disagree")
        result["node_error_mm"] = float(error*1000)
    return result


def checkpoint_errors(z, lengths):
    """Compare the commanded turns to encoder feedback at the same post-step clock.

    Missing waypoints after a fall stay in the report. Do not credit a
    different crossing of the same angle in place of the prescribed turn.
    """
    if not lengths or not all(type(t) is int and t > 0 for t in lengths):
        raise ValueError("invalid segment duration")
    n = len(z["write"])
    target = np.asarray(z["arm_target"], dtype=float)
    measured = np.asarray(z["arm_measured"], dtype=float)
    if (not n or target.shape != (n, 4) or measured.shape != (n, 12)
            or not np.isfinite(target).all() or not np.isfinite(measured).all()):
        raise ValueError("invalid measured path")
    command = target * [1000., 180/np.pi, 900/np.pi, 900/np.pi]
    actual = np.column_stack([1000*measured[:, 0], np.rad2deg(measured[:, 1]),
                              np.rad2deg(measured[:, 2:7].sum(1)),
                              np.rad2deg(measured[:, 7:].sum(1))])
    points = []
    for k in np.cumsum([0, *lengths, *reversed(lengths)]).tolist():
        step = dict(command_tick=k, state_tick=k+1, observed=k < n)
        if k < n:
            delta = actual[k]-command[k]
            step.update(command=command[k].tolist(), measured=actual[k].tolist(),
                        error=delta.tolist(), within_tolerance=bool((abs(delta) <= 2).all()))
        points.append(step)
    return points
