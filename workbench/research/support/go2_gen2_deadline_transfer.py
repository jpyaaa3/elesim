"""Redistribute vertical forces during public stance transfers, with frozen cruise."""
from pathlib import Path

import numpy as np


LEGS = ("FL", "FR", "RL", "RR")
LEG_ORDER = np.arange(12).reshape(3, 4).T.ravel()
PHASES = {"transfer", *("place_" + name for name in LEGS)}
EVERY = "transfer-m2impact"
STUDIES = {"transfer-m2", "transfer-impact", EVERY}


def reaction(obs, phase):
    """Desired upward reactions, in N. Axes are horizontal, aligned with yaw."""
    zero = np.zeros(4)
    if phase not in PHASES:
        return zero
    loads = obs[12:16]
    reserve = np.maximum(loads - 5., 0.)
    if phase.startswith("place_"):
        reserve[LEGS.index(phase[6:])] = 0.
    if np.count_nonzero(reserve) < 3:
        return zero
    roll, pitch, yaw = obs[3:6]
    sr, sp, sy = np.sin(obs[3:6])
    cr, cp, cy = np.cos(obs[3:6])
    wx, wy, wz = obs[9:12]
    # Rotate the body gyro into the level heading frame before mixing axes.
    omega = np.array([cp*wx + sp*(sr*wy + cr*wz), cr*wy - sr*wz])
    angle = np.array([roll, pitch])
    projected = angle + .06*omega
    # Use the existing attitude/gyro gains and a 60 ms (half swing) lookahead.
    # No upright demand on an axis already moving back towards level.
    gain = np.clip((np.abs(projected) - .12)/.06, 0., 1.) * (angle*omega > 0.)
    if not gain.any():
        return zero
    desired = -gain*(20.*angle + np.array([2., 3.5])*omega)
    xy = obs[40:52].reshape(4, 3)[:, :2] @ np.array([[cy, -sy], [sy, cy]])
    xy -= np.average(xy, weights=reserve, axis=0)
    # Weighted least effort under exactly zero net vertical force. A nearly
    # collinear triangle cannot deliver two independent moments.
    arms = np.stack((xy[:, 1], -xy[:, 0]))
    gram = (arms * reserve) @ arms.T
    if np.linalg.det(gram) < 1.e-6:
        return zero
    fraction = arms.T @ np.linalg.solve(gram, desired)
    return reserve * fraction * min(1., .20 / max(1.e-12, np.max(np.abs(fraction[reserve > 0.]))))


def joint_request(obs, force):
    """J^T times the force on the floor, in the same order as the actor."""
    roll, pitch = obs[3:5]
    up = np.array([-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)])
    fx, fy, fz = -np.outer(up, force)
    hip, thigh, calf = obs[16:28].reshape(3, 4)
    side = .0955 * np.array([1., -1., 1., -1.])
    depth = .213*(np.cos(thigh) + np.cos(thigh + calf))
    reach = -.213*(np.sin(thigh) + np.sin(thigh + calf))
    c, s = np.cos(hip), np.sin(hip)
    dz = s*fy - c*fz
    tau = np.stack(((depth*c-side*s)*fy + (side*c+depth*s)*fz,
                    -depth*fx + reach*dz,
                    -.213*np.cos(thigh+calf)*fx - .213*np.sin(thigh+calf)*dz))
    return tau.ravel() / 90.


class Transfer:
    """100 Hz logging, 50 Hz actuation. Keep the original policy row intact."""

    def __init__(self, release):
        self.release = release
        self.rows = []
        self.bases = []
        self.previous = np.zeros(12)
        self.last = np.zeros(12)

    def apply(self, tick, phase, position, obs, base, learned):
        if tick != len(self.rows):
            raise ValueError("noncontiguous transfer clock")
        self.bases.append(base.copy())
        if tick % 2 == 0:
            fixed = np.zeros(12)
            if position and tick >= self.release and phase in PHASES:
                force = reaction(obs, phase)
                if force.any():
                    fixed = joint_request(obs, force)
            if fixed.any() or self.last.any():
                goal = np.clip(learned + fixed, -.04, .04)
                self.previous = np.clip(goal, self.previous-.01, self.previous+.01)
                self.last = self.previous - learned
            else:
                self.previous = learned.copy()
        if self.last.any() and (not position or tick < self.release):
            raise ValueError("intervention outside final position control")
        self.rows.append(self.last.copy())
        return self.last


def overlay(expected, entries, config):
    from . import go2_gen2_deadline_release_window as release
    mode, scenes = config
    expected_count = 32 if mode == EVERY else 16
    if (mode not in STUDIES or len(scenes) != expected_count or not entries
            or any(row["scene"] not in scenes or "gen2_terrain" in row for row in entries)):
        raise ValueError("unregistered transfer panel")
    files = expected.copy()
    files[Path(__file__).name] = Path(__file__).read_bytes()
    trial, actor = "go2_compound_trial.py", "go2_robust_control.py"
    for name in (trial, actor):
        release.check_namespace(files[name].decode(), {"cts_transfer", "cts_transfer_extra"})
    # Only the original final-stop experiment sees the fixture's release tick.
    # In the continuous trial, position mode and the current phase are sufficient.
    begin = "0" if mode == EVERY else "n"
    for name, old, new in (
        (trial, "    roll_log=[]", f"""    roll_log=[]
    from go2_gen2_deadline_transfer import Transfer
    robust.cts_transfer = Transfer({begin})"""),
        (actor, "        offset = self.delta[LEG_ORDER] if position else self.delta",
         """        offset = self.delta[LEG_ORDER] if position else self.delta
        cts_transfer_extra = self.cts_transfer.apply(k, phase, position, obs, q, self.delta)
        if cts_transfer_extra.any():
            q = q + cts_transfer_extra[LEG_ORDER]"""),
        (trial, "    if replay:\n        evidence.update(replay.finish())",
         """    evidence["cts_transfer_guard"] = np.asarray(robust.cts_transfer.rows).reshape(-1,12)
    evidence["cts_transfer_base"] = np.asarray(robust.cts_transfer.bases).reshape(-1,12)
    if replay:
        evidence.update(replay.finish())"""),
    ):
        source = files[name].decode()
        if source.count(old) != 1:
            raise ValueError("unrecognized transfer interface " + name)
        source = source.replace(old, new)
        compile(source, name, "exec")
        files[name] = source.encode()
    return files


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def verify(case, z, config):
    mode, scenes = config
    if (mode not in STUDIES or case["scene"] not in scenes or "gen2_terrain" in case
            or type(case["n"]) is not int or case["n"] <= 0):
        raise ValueError("unregistered transfer score")
    extra, base = z["cts_transfer_guard"], z["cts_transfer_base"]
    targets, phases, obs = z["robust_targets"], z["robust_phase"], z["robust_feedback"]
    n = len(phases)
    if (not n or phases.shape != (n,) or targets.shape != (n, 50) or obs.shape != (n, 52)
            or extra.shape != (n, 12) or base.shape != extra.shape
            or not all(np.isfinite(a).all() for a in (obs, extra, targets, base))
            or not np.array_equal(targets[:, 0], np.arange(n))
            or not np.isin(targets[:, 1], [0., 1.]).all()):
        raise ValueError("invalid transfer evidence")
    begin = 0 if mode == EVERY else case["n"]
    replay = Transfer(begin)
    for k, row in enumerate(targets):
        replay.apply(k, phases[k], bool(row[1]), obs[k], base[k], row[14:26])
    combined = targets[:, 14:26] + extra
    if (not np.allclose(replay.rows, extra, atol=1.e-12, rtol=0.)
            or extra[targets[:, 1] == 0].any() or extra[:begin].any()
            or extra[phases == "walk"].any()
            or not np.array_equal(base + extra[:, LEG_ORDER], targets[:, 26:38])
            or not np.array_equal(combined[1::2], combined[:n-1:2])
            or np.max(abs(combined)) > .040000000001
            or np.max(abs(np.diff(combined[::2], axis=0, prepend=np.zeros((1,12))))) > .010000000001):
        raise ValueError("unexplained transfer motor intervention")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    verify(case, z, config)
    return bare.score(case, z, stand)
