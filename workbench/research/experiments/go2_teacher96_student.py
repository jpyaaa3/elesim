"""Causal Teacher96 residual and supervised-data contract, offline only.

No environment, optimizer, model writer, teacher invocation or v10 parameters.
One physical episode owns one Encoder and one recurrent state. Observations
and teacher labels use different interfaces. The public 96 never train a head.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from .go2_teacher96_action import LIMITS

PHASES = ("walk", "decel", "catch", "transfer", "place_FL", "place_FR", "place_RL",
          "place_RR", "settle", "hold", "blend")
# No world coordinates, absolute yaw, episode clock, release schedule or IDs.
WIDTHS = dict(feedback=52, arm=8, sensor_ages=4, valid=4, supports=4, support_ages=4,
              oscillator=2, phase=len(PHASES), planned_leg=4, previous_command=3,
              previous_residual=9, limited=9, delivered_arm_goal=5)
INPUTS = sum(WIDTHS.values())
WINDOW, BURN_IN = 64, 16
ARM_SCALE = np.array([.12, 1.53, .6, .6])
INVENTORY = (Path(__file__).resolve().parents[2] /
             "evidence/curated/planning/go2_wrench_map/teacher96_inventory.csv")
PIN = "79c3d6e5162fb855e2349c63f903046b668bead1b2590125036c32a7dd19079e"


def _finite(value, shape):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"expected finite {shape} values")
    return array


def _bits(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype != np.bool_:
        raise ValueError(f"expected boolean {shape} mask")
    return x


def arm_axes(joints):
    """Use the measured linear, roll and two mean five-node bend coordinates."""
    x = _finite(joints, (12,))
    return np.r_[x[:2], x[2:7].mean(), x[7:12].mean()]


def leg_fk(joints):
    """Joint-major encoders to four body-frame foot centers, ordered FL FR RL RR."""
    hip, thigh, knee = _finite(joints, (12,)).reshape(3, 4)
    side, front = np.array([1, -1, 1, -1]), np.array([1, 1, -1, -1])
    depth = .213*(np.cos(thigh)+np.cos(thigh+knee))
    return np.column_stack((.1934*front-.213*(np.sin(thigh)+np.sin(thigh+knee)),
                            .0465*side+.0955*side*np.cos(hip)+depth*np.sin(hip),
                            .0955*side*np.sin(hip)-depth*np.cos(hip)))


@dataclass(frozen=True)
class Frame:
    features: np.ndarray
    decision: np.ndarray


class Encoder:
    """Consume delivered signals once per 10 ms, including preparation and holds.

    Timestamps and eligibility are control metadata, never input features.
    planned_leg describes the planner's current intention. swing_event is an
    opaque monotonically increasing opportunity ID, including odd-start swings
    prepared on the preceding even tick. No guessed preparation from future logs.
    """

    def __init__(self, first_tick=0):
        self.tick = first_tick
        self.previous_command = np.zeros(3)
        self.yaw = self.release = self.swing_event = self.load_stamp = None
        self.previous_load = np.zeros(4)
        self.support_age = np.zeros(4, dtype=int)
        self.brake_chosen = False

    def step(self, k, *, feedback, arm_q, arm_dq, sensor_stamps, valid, support,
             phase, previous_residual, limited, eligible, cts_phase=None,
             planned_leg=None, swing_event=None, delivered_arm_goal=None):
        if k != self.tick or not isinstance(k, (int, np.integer)) or phase not in PHASES:
            raise ValueError("invalid physical tick or mode")
        obs = _finite(feedback, (52,))
        valid = _bits(valid, (4,))
        stamps = _finite(sensor_stamps, (4,))
        if (np.any(stamps % 1) or np.any(stamps > k)
                or np.any(valid & ((k-stamps) > 2))):
            raise ValueError("future or stale sensor marked valid")
        joints, load, arm, imu = valid
        eligible = _bits(eligible, (9,)).copy()
        support = _bits(support, (4,)).copy()
        limited = _bits(limited, (9,))
        residual = _finite(previous_residual, (9,))
        posture = np.r_[_finite(arm_q, (4,))/ARM_SCALE,
                        _finite(arm_dq, (4,))/[.12, 2., 1., 1.]]
        goal = np.zeros(5)
        if delivered_arm_goal is not None:
            stamp, target = delivered_arm_goal
            if not isinstance(stamp, (int, np.integer)) or not 0 <= k-stamp <= 2:
                raise ValueError("undelivered arm goal")
            goal = np.r_[_finite(target, (4,))/ARM_SCALE, 1.]
        clock = np.zeros(2)
        if cts_phase is not None:
            angle = _finite(cts_phase, ())
            clock = np.array([np.sin(angle), np.cos(angle)])
        planned = np.zeros(4)
        if planned_leg is not None:
            if type(planned_leg) is not int or not 0 <= planned_leg < 4:
                raise ValueError("invalid planned leg")
            planned[planned_leg] = 1.
        if swing_event is not None and (type(swing_event) is not int or swing_event < 0
                                        or planned_leg is None):
            raise ValueError("invalid swing opportunity")

        # Only the original command and local body observables survive.
        local = np.zeros(52)
        local[:3] = obs[:3]
        if imu:
            local[3:5] = obs[3:5]
            if self.yaw is not None:
                d = obs[5]-self.yaw
                local[5] = np.arctan2(np.sin(d), np.cos(d))
            local[6:9] = Rotation.from_euler("xyz", obs[3:6]).inv().apply(obs[6:9])
            local[9:12] = obs[9:12]
        if joints:
            local[16:28] = obs[16:28]
            local[28:40] = obs[28:40]/30.
            local[40:] = leg_fk(obs[16:28]).ravel()
        if load:
            if self.load_stamp is not None and (stamps[1] < self.load_stamp or
                    (stamps[1] == self.load_stamp and not np.array_equal(self.previous_load, obs[12:16]))):
                raise ValueError("invalid load history")
            local[12:16] = obs[12:16]/180.
            support &= (obs[12:16] > 5.) & (self.previous_load > 5.)
            if stamps[1] == self.load_stamp:
                support &= self.support_age > 0
        else:
            support[:] = False
        if phase.startswith("place_"):
            support[PHASES.index(phase)-PHASES.index("place_FL")] = False
        self.support_age = np.where(support, self.support_age+1, 0)
        if not arm:
            posture[:] = 0.
        x = np.concatenate((local, posture, np.where(valid, (k-stamps)/2., 0.), valid,
                            support, np.minimum(self.support_age/48., 1.), clock,
                            np.eye(len(PHASES))[PHASES.index(phase)], planned,
                            self.previous_command, residual/LIMITS, limited, goal))
        if x.shape != (INPUTS,) or not np.isfinite(x).all():
            raise ValueError("invalid observation")
        if obs[:3].any():
            self.release, self.brake_chosen = None, False
        elif self.previous_command.any():
            self.release = k
        if k % 2 or not valid.all() or phase in ("hold", "blend"):
            eligible[:] = False
        eligible[:6] &= support.sum() >= 2
        if swing_event is None or (self.swing_event is not None and swing_event <= self.swing_event):
            eligible[6:8] = False
        if eligible[6:8].any():
            self.swing_event = swing_event
        if (self.release is None or k-self.release >= 24 or self.brake_chosen or phase != "decel"):
            eligible[8] = False
        if eligible[8]:
            self.brake_chosen = True
        self.previous_command = obs[:3].copy()
        self.yaw = obs[5] if imu else None
        self.load_stamp = stamps[1] if load else None
        self.previous_load = obs[12:16].copy() if load else np.zeros(4)
        self.tick += 1
        return Frame(x.astype(np.float32), eligible)


@dataclass
class PolicyOutput:
    hidden: torch.Tensor
    wrench: torch.Tensor
    log_variance: torch.Tensor
    value: torch.Tensor
    latent: torch.Tensor
    action: torch.Tensor
    decision: torch.Tensor


def transform(latent, mask):
    """From unbounded policy coordinates to the shared physical action."""
    norm = torch.cat((latent[..., :8].tanh(), latent[..., 8:].clamp(0., 1.)), dim=-1)
    return torch.where(mask, norm * latent.new_tensor(LIMITS), 0.)


class Student(nn.Module):
    """One unidirectional 100 Hz GRU. Only approved 50 Hz decisions may act."""

    def __init__(self, *, approved=None, observable_wrench=None):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(INPUTS, 64), nn.ELU())
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.aux = nn.Linear(64, 24)
        self.actor = nn.Linear(64 + 12, 9)
        self.critic = nn.Linear(64, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)
        # Both authority and unvalidated estimates are disabled by default.
        for name, bits, n in (("approved", approved, 9), ("observable_wrench", observable_wrench, 12)):
            enabled = np.zeros(n, bool) if bits is None else _bits(bits, (n,))
            self.register_buffer(name, torch.tensor(enabled, dtype=torch.bool))

    def forward(self, features, decision, *, first_tick, hidden=None):
        if (features.ndim != 3 or features.shape[-1] != INPUTS or not features.shape[1]
                or decision.shape != (*features.shape[:2], 9) or decision.dtype != torch.bool
                or type(first_tick) is not int or not torch.isfinite(features).all()
                or decision[:, (first_tick+1) % 2::2].any()):
            raise ValueError("invalid recurrent batch or odd-tick decision")
        states, memory = self.gru(self.encoder(features), hidden)
        wrench, log_var = self.aux(states).chunk(2, dim=-1)
        estimate = torch.where(self.observable_wrench, wrench, 0.)
        latent = self.actor(torch.cat((states, estimate), dim=-1))
        active = decision & self.approved
        return PolicyOutput(memory, wrench, log_var.clamp(-8., 6.), self.critic(states).squeeze(-1),
                            latent, transform(latent, active), active)


def draw(output, sigma, generator):
    """Sample only active latent coordinates. Reuse the draw for the PPO ratio."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("invalid exploration scale")
    latent = output.latent.detach().clone()
    selected = latent[output.decision]
    if selected.numel():
        noise = torch.randn(selected.shape, device=latent.device, dtype=latent.dtype, generator=generator)
        latent[output.decision] = selected + sigma*noise
    return latent, transform(latent, output.decision)


def log_probability(output, latent, sigma, executed):
    """Per-decision log density before squashing. Unconsumed events have zero weight."""
    if (latent.shape != output.latent.shape or executed.shape != output.decision.shape
            or executed.dtype != torch.bool or (executed & ~output.decision).any()
            or not np.isfinite(sigma) or sigma <= 0 or not torch.isfinite(latent).all()):
        raise ValueError("invalid sampled or executed action")
    lp = torch.distributions.Normal(output.latent, sigma).log_prob(latent.detach())
    return torch.where(executed, lp, 0.).sum(dim=-1)


def wrench_supervision(central):
    """t uses central differences up to t-1. Mask unavailable windows separately."""
    x = np.asarray(central, dtype=float)
    if x.ndim != 2 or x.shape[1] != 6:
        raise ValueError("expected six measured force/moment components")
    target, valid = np.zeros((len(x), 12)), np.zeros((len(x), 12), dtype=bool)
    for i, width in enumerate((5, 20)):
        if len(x) <= width:
            continue
        span = np.lib.stride_tricks.sliding_window_view(x[:-1], width, axis=0)
        ok = np.isfinite(span).all(axis=2)
        cols = slice(6*i, 6*i+6)
        valid[width:, cols] = ok
        target[width:, cols] = np.where(ok, np.where(np.isfinite(span), span, 0.).mean(axis=2), 0.)
    return target, valid


def _pin(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def public_sources():
    data = INVENTORY.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unsigned development inventory")
    return frozenset(r["sha256"] for r in csv.DictReader(StringIO(data.decode())))


@dataclass(frozen=True)
class Approval:
    """One entry of an externally verified independent training registry.

    The registry belongs to the acquisition verifier. A self-declared split or
    scene hash on an NPZ is insufficient. The extra lineage covers physical
    prototypes including mirrors, time shifts and noise variants.
    """
    source: str
    scene: str
    family: str
    lineage: str
    replay: str
    verdict: str


class TrainingRegistry:
    """Verify the old denylist *and* require a separately cleared family ledger."""

    def __init__(self, base, prototypes, approvals, *, cleared_lineages):
        from ..analysis.go2_gen2_deadline_teacher_exclusions import check_candidates
        from ..support.go2_gen2_deadline_training import family, physical_id
        prototypes, approvals = list(prototypes), list(approvals)
        if not prototypes or len(prototypes) != len(approvals):
            raise ValueError("missing training registration")
        self._approved = {}
        public, seen = public_sources(), set()
        for case, record in zip(prototypes, approvals, strict=True):
            if (case.get("split") != "train" or not isinstance(record, Approval)
                    or record.source in public or record.replay in public
                    or not all(map(_pin, (record.source, record.scene, record.family,
                                         record.lineage, record.replay)))
                    or record.scene != physical_id(case) or record.family != family(case)
                    or record.verdict not in ("recovery", "improvement", "preserve")
                    or cleared_lineages.get(record.scene) != record.lineage
                    or record.lineage in seen or record.source in self._approved):
                raise ValueError("public, duplicate, unresolved, or unverified training lineage")
            seen.add(record.lineage)
            self._approved[record.source] = record
        check_candidates(base, prototypes)

    def labels(self, record, *, chosen, executed, saturated, action, first_tick):
        """BC targets only. This function does not authorize or perform a fit."""
        if not isinstance(record, Approval) or self._approved.get(record.source) != record:
            raise ValueError("unregistered source")
        shape = (WINDOW, 9)
        mask = _bits(chosen, shape)
        used = _bits(executed, shape)
        blocked = _bits(saturated, shape)
        u = _finite(action, shape)
        if (type(first_tick) is not int or mask[(first_tick+1) % 2::2].any()
                or (used & ~mask).any() or (abs(u) > LIMITS).any() or (u[:, 8] < 0.).any()
                or (record.verdict == "preserve" and u.any())):
            raise ValueError("invalid decision, authority or label")
        active = used & ~blocked
        active[:BURN_IN] = False
        return np.where(active, u / LIMITS, 0.), active


def imitation_loss(output, normalized, active, *, joint_map, joint_valid, wrench,
                   wrench_valid, verdict):
    """One event window. Inputs use fixed training-only wrench standardization.

    joint_map is the verified local 12x9 map in units of the shared slew
    budget per normalized action. Its validity requires identical supports.
    Normalize by channel before averaging to avoid over-weighting long stances.
    """
    if (output.action.shape != (1, WINDOW, 9) or normalized.shape != output.action.shape
            or active.shape != output.action.shape or active.dtype != torch.bool
            or (active & ~output.decision).any() or active[:, :BURN_IN].any()
            or not active.any() or joint_map.shape != (1, WINDOW, 12, 9)
            or joint_valid.shape != (1, WINDOW) or joint_valid.dtype != torch.bool
            or wrench.shape != (1, WINDOW, 12) or wrench_valid.shape != wrench.shape
            or wrench_valid.dtype != torch.bool or verdict not in ("recovery", "improvement", "preserve")):
        raise ValueError("invalid supervised window")
    predicted = output.action / output.action.new_tensor(LIMITS)
    point = F.smooth_l1_loss(predicted, normalized, reduction="none")
    counts = active.sum(dim=(0, 1))
    action_loss = ((point * active).sum(dim=(0, 1)) / counts.clamp_min(1))[counts > 0].mean()
    diff = torch.where(active, predicted-normalized, 0.)
    joints = torch.einsum("btij,btj->bti", joint_map, diff)
    good = joint_valid & active.any(dim=-1)
    joint_loss = joints[good].square().mean() if good.any() else joints.new_zeros(())
    complete = wrench_valid.clone()
    complete[:, :BURN_IN] = False
    err = (wrench-output.wrench).square()
    nll = .5 * (output.log_variance + err * (-output.log_variance).exp())
    aux = nll[complete].mean() if complete.any() else nll.new_zeros(())
    weight = {"recovery": 2., "improvement": 1., "preserve": .5}[verdict]
    return weight * (action_loss + .5*joint_loss + .1*aux)
