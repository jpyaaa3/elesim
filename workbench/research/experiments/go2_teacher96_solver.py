"""Teacher96 offline paired force queries on pinned, public Gen2 tapes.

These are counterfactual SRBD proposals at recorded states, never actuator
commands or proof of closed-loop success. No JAX imports in packet-only mode.
Run with the repo root and payload/runtime/docker/sim/app on PYTHONPATH.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_sim.robot.go2 import pympc_jax, pympc_solver
from elesim_sim.robot.go2.pympc_solver import (
    LEGS, MotorBounds, NoFiniteTrajectory, PyMpcForceSolver, PyMpcInput,
    support_load_horizon,
)
from .go2_gen2_deadline_training_worker import _verify_inertia


INVENTORY_SHA = "79c3d6e5162fb855e2349c63f903046b668bead1b2590125036c32a7dd19079e"
BUDGETS = ((4096, 2), (32768, 8))
H, DT, MU, CAP = 12, .02, .55, 180.
TICK = .01


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def inventory(path, ranks=None):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != INVENTORY_SHA:
        raise ValueError("teacher96 requires the signed public inventory")
    items = {int(r["rank"]): r for r in csv.DictReader(io.StringIO(raw.decode()))}
    if set(items) != set(range(1, 97)):
        raise ValueError("incomplete inventory")
    if ranks is None:
        return list(items.values())
    chosen = [int(token) for token in ranks.split(",")]
    if len(set(chosen)) != len(chosen) or not set(chosen) <= items.keys():
        raise ValueError("provide distinct ranks 1..96")
    return [items[k] for k in chosen]


def support_trace(feedback, phase):
    """Conservative two-tick delivered support proxy. Never use future labels."""
    loads = feedback[:, 12:16]
    near = feedback[:, 40:].reshape(-1, 4, 3)[:, :, 2] <= .030
    active = (loads > 5.) & near
    active[1:] &= loads[:-1] > 5.
    active[0] = False
    for i, leg in enumerate(LEGS):
        active[phase == "place_" + leg, i] = False
    # Ramp from the second loaded tick. The first, unconfirmed tick gets no GRF.
    n = np.arange(len(active))[:, None]
    ages = n - np.maximum.accumulate(np.where(active, -1, n), axis=0)
    return active, np.minimum(1., ages * (TICK / .06))


def replan_ticks(feedback, phase, active, b, e):
    """Invalidate even a transient one-tick change at the next policy decision."""
    if b % 2 or not 0 <= b < e <= len(feedback):
        raise ValueError("invalid local teacher clock")
    previous = None
    for t in range(b, e):
        key = (phase[t], *active[t], *(feedback[t, 12:16] > 5.), *feedback[t, :3])
        if key != previous:
            due = t
        if t % 2 == 0 and t >= due:
            yield t
            due = t + 8
        previous = key


def composite(xyz, rot, centers, tensors, mass):
    """Link-frame inertias to a single composite inertia at the measured COM."""
    centers_world = xyz + np.einsum("lij,lj->li", rot, centers)
    com = np.average(centers_world, axis=0, weights=mass)
    arms = centers_world - com
    second = arms.T @ (mass[:, None] * arms)
    inertia = (rot @ tensors @ rot.transpose(0, 2, 1)).sum(axis=0)
    inertia += np.eye(3) * np.trace(second) - second
    return com, rot[0].T @ inertia @ rot[0]


def _joint_data(xml, links):
    model = ElementTree.fromstring(xml)
    ix, axes, effort, speed = [], [], [], []
    for leg in LEGS:
        for segment in ("hip", "thigh", "calf"):
            name = f"{leg}_{segment}"
            joint = model.find(f"joint[@name='{name}_joint']")
            if joint is None or joint.find("child").get("link") != name:
                raise ValueError("unexpected leg joint metadata")
            ix.append(links.index(name))
            axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))
            effort.append(float(joint.find("limit").get("effort")))
            speed.append(float(joint.find("limit").get("velocity")))
    return (np.array(ix).reshape(4, 3), np.array(axes).reshape(4, 3, 3),
            np.array(effort).reshape(4, 3), np.array(speed).reshape(4, 3))


def motor_maps(joints, xyz, rot, feet, dq, active):
    """Measured -Jᵀ with runtime .9 torque scale and a conservative speed derate."""
    ix, axes, effort, speed = joints
    axis_world = np.einsum("flij,flj->fli", rot[ix], axes)
    neg_jt = -np.cross(axis_world, feet[:, None] - xyz[ix])
    rates = dq.reshape(3, 4).T
    remaining = 1. - np.abs(rates) / speed
    limits = .9 * effort * np.maximum(remaining, 1.e-7)
    bias = np.where(active[:, None], -.5 * rates, 0.)
    # This tape doesn't contain the PyMPC startup gain or auxiliary PD.
    bounds = MotorBounds(neg_jt[None], neg_jt, bias, bias[None], limits)
    return bounds.expanded(np, H), bool(np.any((remaining <= 0.) & active[:, None]))


class Tape:
    def __init__(self, base, record):
        path = (Path(base) / record["relative_to_bound320"]).resolve(strict=True)
        if not path.is_relative_to(Path(base).resolve(strict=True)):
            raise ValueError("tape outside public root")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"tape hash mismatch for rank {record['rank']}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            case = json.loads(str(z["case"]))
            if (case["name"] != record["source"] or case["split"] != record["split"]
                    or case["robust"]["sha256"] != record["actor_sha256"]):
                raise ValueError("tape identity mismatch")
            _verify_inertia(case["gen2_carry"], z)
            links = z["links"].tolist()
            if links[0] != "base":
                raise ValueError("unexpected root")
            self.joints = _joint_data(case["gen2_carry"]["robot_xml"], links)
            self.mass = z["g2_mass"].astype(float)
            self.centers, self.tensors = z["held_centers"], z["held_tensors"]
            self.rows = z["rows"]
            self.fb, self.phase = z["robust_feedback"], z["robust_phase"]
            self.mu, ticks = z["gen2_material"], z["held_ticks"]
            self.samples = z["held_samples"]
        self.start = int(-ticks[0])
        t = int(record["tick"])
        if (len(self.fb) != int(record["end_exclusive"])
                or self.phase[t] != record["controller_phase"]
                or not np.array_equal(self.rows[:-1, 0], np.arange(len(self.fb)))
                or self.start < 1 or not np.array_equal(ticks, np.arange(-self.start, len(self.fb)+1))
                or not np.allclose(self.samples[self.start:, 14:17], self.rows[:, 1:4], atol=1e-6)
                or not np.isfinite(self.fb).all()):
            raise ValueError("inconsistent tape clock or measurements")
        self.active, self.ramp = support_trace(self.fb, self.phase)
        self.height = self.pose(0)[2][2]

    def pose(self, k):
        row = self.samples[k + self.start, 14:]
        xyz = row[:3*len(self.mass)].astype(float).reshape(-1, 3)
        quat = row[3*len(self.mass):].reshape(-1, 4)
        rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
        com, inertia = composite(xyz, rot, self.centers, self.tensors, self.mass)
        return xyz, rot, com, inertia

    def sample(self, k):
        xyz, rot, com, inertia = self.pose(k)
        velocity = (com - self.pose(k-1)[2]) / TICK
        row, fb = self.rows[k], self.fb[k]
        rpy = np.deg2rad(row[4:7])
        if not np.allclose(Rotation.from_euler("xyz", rpy).as_matrix(), rot[0], atol=1.e-5):
            raise ValueError("base orientation does not match link poses")
        feet = row[44:56].reshape(4, 3)
        # Held inertias and state use the measured physics clock. Command,
        # contact confirmation and mode come from the delivered controller tape.
        command = Rotation.from_euler("z", rpy[2]).apply([fb[0], fb[1], 0.])
        contact = np.repeat(self.active[k, :, None], H, axis=1).astype(float)
        bounds, overspeed = motor_maps(self.joints, xyz, rot, feet, row[32:44], self.active[k])
        return PyMpcInput(
            com_position=com, com_velocity=velocity, rpy=rpy, angular_velocity_body=row[17:20],
            feet_world=feet, desired_com_position=np.array([*com[:2], self.height]),
            desired_com_velocity=command, desired_rpy=np.array([0., 0., rpy[2]]),
            desired_angular_velocity_body=rot[0].T @ [0., 0., fb[2]],
            footholds_world=feet, contacts=contact, mass_kg=float(self.mass.sum()),
            inertia_body=inertia, simulation_time_s=k*TICK, support_loads=self.ramp[k],
            hip_offsets_com_body=(xyz[self.joints[0][:, 0]] - com) @ rot[0],
            support_torque_maps=bounds[0], support_torque_offsets=bounds[1],
            support_torque_limits=bounds[2],
        ), overspeed


class _FiniteCounts:
    """Observe the existing optimizer's candidate mask, leaving scores intact."""
    def __init__(self, jax, numpy, samples):
        self.jax, self.numpy, self.samples = jax, numpy, samples
        self.values = []

    def __getattr__(self, name):
        return getattr(self.numpy, name)

    def isfinite(self, array):
        valid = self.numpy.isfinite(array)
        if valid.shape == (self.samples,):
            self.jax.debug.callback(self._record, self.numpy.sum(valid), ordered=True)
        return valid

    def _record(self, count):
        self.values.append(int(count) / self.samples)


class _Instrumented(pympc_jax.JaxMppiSolver):
    """Same runtime packet, XLA scorer and optimizer at both sample budgets."""
    def __init__(self, jax, device, samples, iterations):
        import jax.numpy as jnp
        self._jax, self._jnp = jax, _FiniteCounts(jax, jnp, samples)
        self.device, self.horizon, self.dt = device, H, DT
        self.samples, self.iterations, self.seed = samples, iterations, 0
        self._input_layout = pympc_jax._MppiInputLayout(H)
        self._batch_score = None  # Both budgets must use the same XLA scoring path.
        self.compiled = jax.jit(self._make_packed_optimizer(MU, CAP), device=device)
        self.reset()

    def _optimize(self, packet, mean, key):
        result = self.compiled(packet, mean, key)
        self.packet = np.asarray(packet)
        self.sequence, self.next_key, self.feedback = map(np.asarray, result)
        self._jax.effects_barrier()
        if len(self._jnp.values) != self.iterations:
            raise RuntimeError("JAX instrumentation no longer matches optimizer iterations")
        return result


class Query:
    def __init__(self, jax, device, samples, iterations):
        self.engine = _Instrumented(jax, device, samples, iterations)
        self.solver = PyMpcForceSolver(backend="jax_mppi", solver_factory=lambda: self.engine,
                                       horizon=H, dt=DT, friction=MU, max_normal_force_n=CAP)

    def run(self, sample, seed):
        engine = self.engine
        engine.seed = seed
        engine._jnp.values.clear()
        self.solver.reset()
        try:
            first = self.solver.solve(sample)
        except NoFiniteTrajectory:
            return "no_finite_trajectory", None
        if (not np.array_equal(engine.feedback[:12], engine.sequence[0].reshape(12))
                or not np.allclose(first, engine.sequence[0], atol=1.e-5, rtol=0.)):
            raise RuntimeError("first force differs from the returned optimizer sequence")
        return "finite", engine.sequence[0]


def audit(sample, force, loads):
    """Check runtime friction box separately from the stricter circular cone."""
    f = np.asarray(force, dtype=float)
    normal = f[..., 2]
    torque = np.einsum("hfij,hfj->hfi", sample.support_torque_maps, f*loads[..., None])
    torque += sample.support_torque_offsets
    inactive = sample.contacts.T == 0
    torque_excess = np.where(inactive[..., None], 0., np.abs(torque)-sample.support_torque_limits)
    excess = max(float(np.max(torque_excess)), float(np.max(-normal)), float(np.max(normal-CAP)),
                 float(np.max(np.abs(f[..., :2])-MU*normal[..., None])),
                 float(np.max(np.where(inactive[..., None], np.abs(f), 0.))))
    cone = float(np.max(np.linalg.norm(f[..., :2], axis=-1)-MU*normal))
    return bool(np.isfinite(f).all() and excess <= 1.1e-4), cone


def evaluate(tape, k, queries):
    sample, overspeed = tape.sample(k)
    loads = support_load_horizon(sample.contacts, sample.support_loads, DT)
    # A fixed cold seed for every packet prevents rank/identity from reaching the optimizer.
    seed = 42
    data = dict(tick=k, phase=tape.phase[k], contacts=sample.contacts.T, loads=loads,
                feet_world=sample.feet_world, origin_world=sample.com_position,
                velocity_world=sample.com_velocity, inertia_body=sample.inertia_body,
                mass_kg=sample.mass_kg, physical_mu=tape.mu[k], angular_body=sample.angular_velocity_body,
                rpy=sample.rpy, ref_position=sample.desired_com_position,
                ref_velocity=sample.desired_com_velocity, ref_rpy=sample.desired_rpy,
                ref_angular_body=sample.desired_angular_velocity_body,
                hip_offsets_com_body=sample.hip_offsets_com_body, motor_maps=sample.support_torque_maps,
                motor_offsets=sample.support_torque_offsets, motor_limits=sample.support_torque_limits,
                key=np.array([0, seed], np.uint32), warm_start=False, overspeed=overspeed,
                valid=np.zeros(2, bool), cost=np.full(2, np.inf), cone_excess_n=np.full(2, np.nan),
                status=np.full(2, "packets_only", dtype="<U32"), first=np.full((2, 4, 3), np.nan),
                forces=np.full((2, H, 4, 3), np.nan), finite_fraction=np.full((2, 8), np.nan),
                next_key=np.zeros((2, 2), np.uint32))
    if overspeed or sample.contacts[:, 0].sum() < 2:
        data["status"][:] = "overspeed" if overspeed else "insufficient_support"
        return data
    packet = None
    for i, query in enumerate(queries):
        status, first = query.run(sample, seed)
        engine = query.engine
        if packet is not None and not np.array_equal(packet, engine.packet):
            raise RuntimeError("paired optimizer input mismatch")
        packet = engine.packet
        data["finite_fraction"][i, :engine.iterations] = engine._jnp.values
        data["next_key"][i] = engine.next_key
        data["cost"][i] = float(engine.feedback[12])
        data["status"][i] = status
        if first is not None:
            ok, cone = audit(sample, engine.sequence, loads)
            data["first"][i], data["forces"][i] = first, engine.sequence
            data["cone_excess_n"][i] = cone
            data["valid"][i] = ok
            if not ok:
                data["status"][i] = "bound_violation"
    return data


def make_queries(backend):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if backend == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    device = jax.devices(backend)[0]
    if device.platform != backend:
        raise RuntimeError("explicit JAX backend unavailable")
    print(f"teacher96 on {device}, XLA {BUDGETS}", flush=True)
    return [Query(jax, device, *budget) for budget in BUDGETS], dict(
        device=str(device), device_kind=device.device_kind, jax=jax.__version__)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "inventory", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--ranks", help="comma-separated ranks, default all")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="gpu")
    parser.add_argument("--packets-only", action="store_true", help="no JAX, do not solve")
    parser.add_argument("--limit-queries", type=int, help="diagnostic prefix per rank")
    args = parser.parse_args(argv)
    if args.limit_queries is not None and args.limit_queries <= 0:
        parser.error("limit-queries must be positive")
    records = inventory(args.inventory, args.ranks)
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.output / f"rank-{int(r['rank']):03d}.npz" for r in records]
    if any(path.exists() for path in paths):
        parser.error("preserve existing results, use a fresh output or select missing ranks")
    queries, env = ([], {}) if args.packets_only else make_queries(args.backend)
    meta = dict(schema="teacher96.offline_grf.v1", inventory_sha256=INVENTORY_SHA,
                runner_sha256=_digest(__file__), solver_sha256=_digest(pympc_solver.__file__),
                optimizer_sha256=_digest(pympc_jax.__file__), budgets=BUDGETS, applied=False,
                backend="none" if args.packets_only else args.backend, scorer="xla", **env,
                horizon=H, dt=DT, mu=MU, cap_n=CAP, legs=LEGS, force="world requested GRF N before loads",
                model="composite at measured poses, backward COM difference, initial COM height",
                support="two delivered ticks >5N, z<=30mm, exclude place leg, frozen measured stance",
                motors="measured -J.T, 0.9 effort speed-derated, gain 1, -0.5dq, no auxiliary",
                limit_queries=args.limit_queries)
    for r, path in zip(records, paths):
        tape = Tape(args.base, r)
        ticks = list(replan_ticks(tape.fb, tape.phase, tape.active, int(r["local_begin"]),
                                  int(r["local_end_exclusive"])))
        rows = [evaluate(tape, k, queries) for k in ticks[:args.limit_queries]]
        arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        metadata = json.dumps(dict(meta, rank=int(r["rank"]), source_sha256=r["sha256"],
                                   full_queries=len(ticks)), sort_keys=True)
        with NamedTemporaryFile(dir=args.output, suffix=".npz") as stream:
            np.savez_compressed(stream, metadata=metadata, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
        print(f"{path.name} queries={len(rows)}/{len(ticks)} valid={arrays['valid'].sum(0).tolist()}",
              flush=True)


if __name__ == "__main__":
    main()
