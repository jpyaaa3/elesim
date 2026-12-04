"""Reward terms for wrap grasping.

Each term is a separate function so its sign and magnitude can be unit-tested
in isolation, and :class:`RewardBook` keeps a per-episode sum of every term for
the logger.  Aggregate return alone cannot say whether a policy learned to
wrap or merely learned to stop moving; the per-term breakdown can.

Term definitions follow the task spec:

======================  ===========================================  ======
term                    definition                                   weight
======================  ===========================================  ======
coverage_progress       delta(wrap angle about the object's           +2.0
                        *current* centre) / 2*pi
enclosure_progress      delta(bearing span the arm gets around        +1.0
                        the object) / 2*pi -- distance-free, so it
                        pays for putting the open coil round the
                        object before closing it
approach_shaping        delta(-dist(nearest arm link, surface))       +0.5
                        / d0, and identically zero once that env
                        has made its first contact
step_cost               constant                                     -0.05
non_target_collision    arm vs floor / support / quadruped, plus the     -1.0
                        backbone folding into its own housing, judged
                        over the whole substep window.  Hitting the
                        world terminates; folding into the housing is
                        charged every step it lasts but does not, so
                        the arm can back out of it.  Node-against-node
                        is not a collision at all: see
                        reward.self_contact
object_disturbance      pre-wrap object displacement, continuous      -0.5
object_topple           displacement or tilt over threshold ->       -2.0
                        terminate
success                 success.criterion met -> terminate            +5.0
                        (`geometric`: contact-anchored wrap angle at
                        or past success.coverage_target_rad)
======================  ===========================================  ======
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional

import torch

from ..configs.loader import RewardConfig

_TWO_PI = 2.0 * math.pi

#: Term names, fixed so the logger's keys never drift from the weights.
TERM_NAMES: tuple[str, ...] = (
    "coverage_progress",
    "enclosure_progress",
    "approach_shaping",
    "step_cost",
    "non_target_collision",
    "object_disturbance",
    "object_topple",
    "success",
    "lift_too_shallow",
    "contact_progress",
    "unsupported_lift",
    "failed_lift",
)


def coverage_progress(phi: torch.Tensor, phi_prev: torch.Tensor) -> torch.Tensor:
    """Fraction of a full turn gained since the previous macro step.

    Signed on purpose: giving back coverage costs what gaining it paid, so the
    policy cannot farm reward by wrapping and unwrapping repeatedly.
    """
    return (phi - phi_prev) / _TWO_PI


def enclosure_progress(
    enclosure: torch.Tensor, enclosure_prev: torch.Tensor
) -> torch.Tensor:
    """Fraction of a full turn of bearing enclosure gained since the last step.

    The other shaping term is a distance, and a distance is minimised by poking
    the object with the nearest link: a policy trained on coverage plus approach
    alone plateaus at a wrap angle of 27 deg, two adjacent links grazing.
    Getting the open coil *around* the object is the step that graze never
    becomes a wrap without, and bearing is the part of it that does not need
    contact.

    Signed, for the same reason coverage_progress is: giving the enclosure back
    costs what gaining it paid.
    """
    return (enclosure - enclosure_prev) / _TWO_PI


def approach_shaping(
    dist: torch.Tensor,
    dist_prev: torch.Tensor,
    *,
    d0: float,
    touched: torch.Tensor,
) -> torch.Tensor:
    """Normalised progress towards the object surface, off after first contact.

    `touched` is sticky per env: once that env has made contact the term is
    zero for the rest of the episode, so shaping cannot compete with the wrap
    objective during the part of the task that actually matters.
    """
    delta = (dist_prev - dist) / max(float(d0), 1e-9)
    return torch.where(touched, torch.zeros_like(delta), delta)


def step_cost(n_envs: int, *, device: torch.device) -> torch.Tensor:
    """Constant per-macro-step cost (weight carries the sign)."""
    return torch.ones(n_envs, device=device, dtype=torch.float32)


def object_disturbance(
    displacement: torch.Tensor, *, deadband_m: float
) -> torch.Tensor:
    """Displacement beyond a dead-band, in metres.

    The dead-band keeps contact-induced jitter from being punished as if the
    policy had shoved the object.
    """
    return (displacement - float(deadband_m)).clamp_min(0.0)


@dataclass
class RewardInputs:
    """Everything a reward step needs, already aggregated over substeps."""

    phi: torch.Tensor                  # (n,) wrap angle now
    enclosure: torch.Tensor            # (n,) bearing span the arm surrounds
    surface_dist: torch.Tensor         # (n,) segment-2 mid link to surface
    object_touch: torch.Tensor         # (n,) bool, contact during this step
    non_target_collision: torch.Tensor  # (n,) bool, over the substep window
    terminating_collision: torch.Tensor  # (n,) bool, the subset that ends it
    object_displacement: torch.Tensor  # (n,) metres since reset
    object_tilt: torch.Tensor          # (n,) radians from the reset axis
    success: torch.Tensor              # (n,) bool, lift/geometric gate passed
    lift_armed: Optional[torch.Tensor] = None  # (n,) bool, lift started here
    #: Envs whose success test has armed and is now moving the object itself.
    #: `None` means no test is running.  While it is, the object is *supposed*
    #: to move -- the lift lays a standing pole down into the coil, which is
    #: 90 deg of tilt and far more displacement than `object_topple` allows --
    #: so the topple and disturbance terms would otherwise punish the test for
    #: doing its job and terminate the episode mid-lift.
    under_test: Optional[torch.Tensor] = None
    contact_quality: Optional[torch.Tensor] = None
    test_failed: Optional[torch.Tensor] = None


@dataclass
class RewardOutputs:
    total: torch.Tensor
    terms: dict[str, torch.Tensor]
    terminate: torch.Tensor
    termination_reason: dict[str, torch.Tensor]


@dataclass
class _EpisodeState:
    phi_prev: torch.Tensor
    enclosure_prev: torch.Tensor
    dist_prev: torch.Tensor
    touched: torch.Tensor
    wrapped: torch.Tensor
    contact_prev: torch.Tensor
    sums: dict[str, torch.Tensor] = field(default_factory=dict)


class RewardBook:
    """Evaluates the reward terms and accumulates their episode sums."""

    def __init__(
        self,
        cfg: RewardConfig,
        *,
        n_envs: int,
        device: torch.device,
        wrap_threshold_rad: float,
        shallow_lift_reference_rad: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.n_envs = int(n_envs)
        self.device = device
        self.wrap_threshold_rad = float(wrap_threshold_rad)
        self.shallow_lift_reference_rad = float(shallow_lift_reference_rad)
        self.weights = {name: float(getattr(cfg.weights, name)) for name in TERM_NAMES}
        self._state = _EpisodeState(
            phi_prev=torch.zeros(n_envs, device=device, dtype=torch.float32),
            enclosure_prev=torch.zeros(n_envs, device=device, dtype=torch.float32),
            dist_prev=torch.zeros(n_envs, device=device, dtype=torch.float32),
            touched=torch.zeros(n_envs, device=device, dtype=torch.bool),
            wrapped=torch.zeros(n_envs, device=device, dtype=torch.bool),
            contact_prev=torch.zeros(n_envs, device=device, dtype=torch.float32),
            sums={
                name: torch.zeros(n_envs, device=device, dtype=torch.float32)
                for name in TERM_NAMES
            },
        )

    # -- lifecycle ---------------------------------------------------------

    def reset(
        self,
        env_ids: Optional[torch.Tensor],
        *,
        phi0: torch.Tensor,
        dist0: torch.Tensor,
        enclosure0: torch.Tensor,
        contact_quality0: Optional[torch.Tensor] = None,
    ) -> None:
        st = self._state
        if env_ids is None:
            st.phi_prev[:] = phi0
            st.enclosure_prev[:] = enclosure0
            st.dist_prev[:] = dist0
            st.touched[:] = False
            st.wrapped[:] = False
            st.contact_prev[:] = 0 if contact_quality0 is None else contact_quality0
            for name in TERM_NAMES:
                st.sums[name][:] = 0.0
            return
        if env_ids.numel() == 0:
            return
        st.phi_prev[env_ids] = phi0[env_ids] if phi0.numel() == self.n_envs else phi0
        st.enclosure_prev[env_ids] = (
            enclosure0[env_ids] if enclosure0.numel() == self.n_envs else enclosure0
        )
        st.dist_prev[env_ids] = dist0[env_ids] if dist0.numel() == self.n_envs else dist0
        st.touched[env_ids] = False
        st.wrapped[env_ids] = False
        st.contact_prev[env_ids] = (0 if contact_quality0 is None else
            contact_quality0[env_ids] if contact_quality0.numel() == self.n_envs
            else contact_quality0)
        for name in TERM_NAMES:
            st.sums[name][env_ids] = 0.0

    @property
    def touched(self) -> torch.Tensor:
        return self._state.touched

    def episode_sums(self) -> Mapping[str, torch.Tensor]:
        return self._state.sums

    # -- evaluation --------------------------------------------------------

    def step(self, inputs: RewardInputs) -> RewardOutputs:
        st = self._state
        cfg = self.cfg
        dist_cfg = cfg.disturbance

        raw: dict[str, torch.Tensor] = {}
        raw["coverage_progress"] = coverage_progress(inputs.phi, st.phi_prev)
        raw["enclosure_progress"] = enclosure_progress(
            inputs.enclosure, st.enclosure_prev
        )
        raw["approach_shaping"] = approach_shaping(
            inputs.surface_dist,
            st.dist_prev,
            d0=cfg.approach_d0,
            touched=st.touched,
        )
        raw["step_cost"] = step_cost(self.n_envs, device=self.device)
        raw["non_target_collision"] = inputs.non_target_collision.to(torch.float32)

        # Disturbance is only charged before the object is wrapped: once the arm
        # is around it, moving it is the point of the task.
        under_test = (
            inputs.under_test
            if inputs.under_test is not None
            else torch.zeros_like(st.wrapped)
        )
        pre_wrap = ~(st.wrapped | under_test)
        disturb = object_disturbance(
            inputs.object_displacement, deadband_m=dist_cfg.deadband_m
        )
        raw["object_disturbance"] = torch.where(
            pre_wrap, disturb, torch.zeros_like(disturb)
        )

        toppled = (
            inputs.object_displacement > float(dist_cfg.max_displacement_m)
        ) | (inputs.object_tilt > float(dist_cfg.max_tilt_rad))
        toppled = toppled & pre_wrap
        raw["object_topple"] = toppled.to(torch.float32)
        raw["success"] = inputs.success.to(torch.float32)

        # Asking for a lift while barely wrapped.
        #
        # The lift used to be gated on the wrap angle, and that gate was doing
        # two jobs: keeping a shallow grasp out of the retention test, and
        # pressing the policy to keep closing.  Removing it -- the robot cannot
        # compute a wrap angle -- left the second job undone, and a shallow
        # early lift became the cheaper option: it ends the episode, which
        # stops paying step cost and dodges the chance of a collision.
        #
        # Charged here instead, graded by how far short of the reference the
        # wrap was, so there is a gradient toward closing further rather than a
        # cliff.  This is a training signal only: nothing has to measure phi at
        # run time, because by then the policy has learnt when to ask.
        armed = (
            inputs.lift_armed
            if inputs.lift_armed is not None
            else torch.zeros_like(st.wrapped)
        )
        reference = float(self.shallow_lift_reference_rad)
        if reference > 0.0:
            short = ((reference - inputs.phi) / reference).clamp(min=0.0, max=1.0)
        else:
            short = torch.zeros_like(inputs.phi)
        raw["lift_too_shallow"] = armed.to(torch.float32) * short
        quality = (torch.zeros_like(inputs.phi) if inputs.contact_quality is None
                   else inputs.contact_quality)
        # Quality is simultaneous opposing contact, irrespective of the chain
        # forming C or S. Signed progress cannot reward touch/release cycling.
        active = ~under_test | armed
        raw["contact_progress"] = torch.where(
            active, quality - st.contact_prev, torch.zeros_like(quality))
        raw["unsupported_lift"] = armed.to(torch.float32) * (1 - quality)
        failed = (torch.zeros_like(inputs.success) if inputs.test_failed is None
                  else inputs.test_failed)
        raw["failed_lift"] = failed.to(torch.float32)

        terms = {name: raw[name] * self.weights[name] for name in TERM_NAMES}
        total = torch.stack([terms[name] for name in TERM_NAMES], dim=0).sum(dim=0)

        for name in TERM_NAMES:
            st.sums[name] += terms[name]

        # State carried to the next macro step.
        st.phi_prev = inputs.phi.clone()
        st.enclosure_prev = inputs.enclosure.clone()
        st.dist_prev = inputs.surface_dist.clone()
        st.touched = st.touched | inputs.object_touch
        st.wrapped = st.wrapped | (inputs.phi >= self.wrap_threshold_rad)
        st.contact_prev = quality.clone()

        reasons = {
            "collision": inputs.terminating_collision.clone(),
            "topple": toppled,
            "success": inputs.success.clone(),
            "retention": failed.clone(),
        }
        terminate = reasons["collision"] | reasons["topple"] | reasons["success"] | failed
        return RewardOutputs(
            total=total, terms=terms, terminate=terminate, termination_reason=reasons
        )
