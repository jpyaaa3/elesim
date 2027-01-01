"""Causal 100 Hz contact observer and 20 ms MPPI preview for the flat public study.

Stance is measured at stage zero. The predictor never grants a physical lift,
touchdown or force permission. Only world foot centres are passed to the solver.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .go2_teacher96_action import LEGS, LIMITS


@dataclass(frozen=True)
class Landing:
    leg: int
    remaining: int
    goal: np.ndarray

    @classmethod
    def read(cls, finish):
        leg = finish.leg
        if leg is None or not hasattr(finish, "targets"):
            return None
        return cls(int(leg), max(0, int(finish.swing_ticks - finish.step)),
                   np.asarray(finish.targets[leg], dtype=float).copy())


@dataclass(frozen=True)
class Preview:
    contacts: np.ndarray
    footholds: np.ndarray
    touchdown: np.ndarray
    release: np.ndarray

    def apply(self, sample):
        contacts = self.contacts
        if (contacts.shape != sample.contacts.shape or not np.isin(contacts, (0, 1)).all()
                or not np.array_equal(contacts[:, 0], sample.contacts[:, 0])
                or self.footholds.shape != (4, 3) or not np.isfinite(self.footholds).all()):
            raise ValueError("invalid forecast or altered measured support")
        return replace(sample, contacts=contacts.astype(float), footholds_world=self.footholds,
                       preview_footholds_world=self.footholds)

    def record(self):
        return dict(contacts=self.contacts.T.astype(int), footholds=self.footholds,
                    touchdown=self.touchdown, release=self.release)


class RestartTransfer:
    """After a pause let the nominal gait complete its first diagonal transfer.

    Count a real unload only after one full loading interval (60 ms). Brief
    chatter at Stand exit and the feet already loaded in Stand do not qualify.
    The ordinary support test must confirm both receiving feet together.
    """
    def __init__(self, *, one_cycle=False):
        self.one_cycle = one_cycle
        self.walked = False
        self.waiting = False
        self.off = np.zeros(4, dtype=int)
        self.unloaded = np.zeros(4, dtype=bool)
        self.first = None
        self.opposite = False
        self.returned = False
        self.finished = False

    def update(self, obs, phase, support):
        if not obs[:3].any():
            self.waiting = self.walked
            self.off.fill(0)
            self.unloaded.fill(False)
            self.first = None
            self.opposite = self.returned = self.finished = False
        elif phase == "walk":
            self.walked = True
            if self.waiting or (self.one_cycle and self.first is not None and not self.finished):
                self.off = np.where(obs[12:16] <= 5., self.off+1, 0)
                self.unloaded |= self.off >= 6
                ready = self.unloaded & support
                pairs = (ready[0] and ready[3], ready[1] and ready[2])
                if self.waiting and any(pairs):
                    self.waiting = False
                    self.first = int(not pairs[0])
                    self.unloaded.fill(False)
                elif self.returned:
                    # Yield after the returning diagonal breaks. No access
                    # to future commands, target duration, rank or seed.
                    self.finished = not (support[self.first] and support[3-self.first])
                elif self.opposite:
                    self.returned = bool(pairs[self.first])
                elif self.first is not None and pairs[1-self.first]:
                    self.opposite = True
                    self.unloaded.fill(False)
        return not (self.waiting or self.finished)


class ContactObserver:
    """Estimate liftoff and touchdown from past measurements, not the rank clock."""
    def __init__(self):
        self.last = None
        self.velocity = np.zeros((4, 3))
        self.floor = np.full(4, .022)
        self.air = np.zeros(4, dtype=int)
        self.duration = np.full(4, 23.)
        self.air_peak = np.zeros(4)
        self.foot = None
        self.force = None
        self.phase = None
        self.landing = None
        self.command = None

    def observe(self, tick, obs, phase, landing=None):
        if tick != (0 if self.last is None else self.last + 1):
            raise ValueError("contact history must be contiguous")
        self.last = tick
        foot = obs[40:].reshape(4, 3)
        if self.foot is not None:
            self.velocity = .55*self.velocity + 45.*(foot-self.foot)
        self.foot = foot.copy()
        self.force = obs[12:16].copy()
        self.phase = phase
        self.landing = landing
        self.command = obs[:3].copy()
        on = (self.force > 5.) & (foot[:, 2] <= .030)
        # Reject load chatter when learning swing duration. Only a completed,
        # elevated swing updates the clock, independently for each foot.
        complete = on & (self.air >= 6) & (self.air <= 42) & (self.air_peak >= .012)
        self.duration[complete] = .6*self.duration[complete] + .4*self.air[complete]
        self.floor[on] = .85*self.floor[on] + .15*foot[on, 2]
        self.air = np.where(on, 0, self.air+1)
        self.air_peak = np.where(on, 0., np.maximum(self.air_peak, foot[:, 2]-self.floor))

    def forecast(self, support, ages, horizon=12):
        if self.last is None:
            raise ValueError("no delivered contact sample")
        current = np.asarray(support, dtype=bool)
        moving = self.phase in ("walk", "decel")
        feet = self.foot.copy()
        height = np.maximum(0., feet[:, 2]-self.floor)
        vz = self.velocity[:, 2]
        if moving:
            # A loaded front axle has shorter swings. These priors split a
            # 48-tick stride into swing (18/27) and stance (30/21). A shallow
            # unloaded front foot may still be travelling fast horizontally.
            duration = np.maximum(self.duration, [18., 18., 27., 27.])
            eta = np.maximum(3., duration-self.air)
            # Optimistic travel time under 25 m/s² downward toe acceleration.
            # A rising foot must first reverse. On descent prefer measured closing speed.
            eta = np.maximum(eta, 100.*(vz+np.sqrt(vz*vz+50.*height))/25.)
            descending = vz < -.18
            eta[descending] = np.maximum(2., np.minimum(
                eta[descending], 100.*height[descending]/-vz[descending]))
            eta[(self.force > 5.) & (feet[:, 2] <= .030)] = 0.
        else:
            eta = np.where(self.force > 5., 0., 3.)
        # Limit lateral extrapolation to the final portion of a swing.
        # These are centres on a flat floor, not terrain contact points.
        approaching = ~current
        dt = np.minimum(eta*.01, .06)
        feet[approaching, :2] += np.clip(
            self.velocity[approaching, :2]*dt[approaching, None], -.08, .08)
        feet[approaching, 2] = self.floor[approaching]
        if self.landing is not None and self.phase == "place_"+LEGS[self.landing.leg]:
            i = self.landing.leg
            eta[i] = self.landing.remaining
            feet[i] = self.landing.goal
        touch = np.where(current, 0, np.maximum(1, np.ceil((eta+1.)/2.).astype(int)))
        release = (self._release(current, ages, touch, horizon) if moving
                   else np.full(4, horizon, dtype=int))
        t = np.arange(horizon)[None, :]
        contacts = (touch[:, None] <= t) & (t < release[:, None])
        return Preview(contacts, feet, touch, release)

    def _release(self, current, ages, touch, horizon):
        release = np.full(4, horizon, dtype=int)
        # A receiver can replace one contact only once it has ramped to
        # 2/3 load. In an overlapping stance keep the newer leg of each axle.
        ready = np.where(current, np.maximum(0, np.ceil((4-ages)/2.)), touch+1)
        for i, stance in ((0, 30), (2, 21)):
            if not current[i:i+2].any():
                continue
            leaving = i + int(ages[i+1] > ages[i])
            other = leaving ^ 1
            if current[other]:
                if ages[leaving] == ages[other]:
                    continue
                earliest = max(2, ready[other])
            else:
                earliest = max(1, min(ready[other], ready[leaving ^ 2]))
            due = int(np.ceil((stance-ages[leaving])/2.))
            release[leaving] = min(horizon, max(earliest, due))
        for stage in range(1, horizon):
            # An already supported leg can stay even at partial load.
            usable = (current | (ready <= stage)) & (release > stage)
            if usable.sum() < 2:
                for leg in np.argsort(-self.force, kind="stable"):
                    if current[leg] and release[leg] <= stage:
                        release[leg] = stage+1
                        usable[leg] = True
                        if usable.sum() >= 2:
                            break
        return release

    def request(self, wrench, position):
        """D2 owns placement. In motion retain the frozen six-axis limits."""
        if position or self.phase != "walk" or not self.command.any():
            return np.zeros(6)
        return np.clip(wrench, -LIMITS[:6], LIMITS[:6])


def limited_mppi(request, args, options, packet, stage, mass):
    """Short residual MPPI on the exact feasible actions at the current state.

    Hold the measured Jacobian, PD operating point and nominal velocity for
    at most four 20 ms intervals. Truncate on a predicted change of support.
    Only the first command is used, then all projections are rebuilt.
    """
    from . import go2_teacher96_action as a
    obs, _, _, target = args
    active = options['allowed']
    future = packet['preview']['contacts'][stage:stage+4]
    changed = np.flatnonzero(np.any(future != active, axis=1))
    horizon = int(changed[0]) if len(changed) else len(future)
    if horizon < 1 or target[1] or not np.any(obs[:3]):
        raise ValueError('no support for residual planning')
    c, s = np.cos(obs[5]), np.sin(obs[5])
    velocity = np.array([c*obs[6]+s*obs[7], c*obs[7]-s*obs[6], obs[11]])
    error = obs[:3]-velocity
    # Include the original request, a neutral action, planar thrust in
    # either direction, and thrust combined with the original moments.
    push = np.zeros(9)
    push[:2] = 4.*error[:2]/max(np.linalg.norm(error[:2]), .04)
    mixed = request.copy()
    mixed[:2] = push[:2]
    candidates = np.stack([np.zeros(9), request, .5*request, push, mixed,
                           .5*(push+request), *np.diag(a.LIMITS)[:2], *-np.diag(a.LIMITS)[:2]])
    bank = [a.project_action(u, *args, **options) for u in candidates]
    valid = np.array([d.active[0] for d in bank])
    if not valid[0]:
        raise ValueError('nominal projection unavailable')
    delta = np.stack([d.delta for d in bank])
    legal = np.max(abs(delta[:, None]-delta[None]), axis=2) <= a.SLEW+1.e-10
    w = np.stack([d.achieved for d in bank])
    # Local velocity error dynamics. The yaw inertia is estimated from
    # the current composite body in the force solver.
    dv = .02*w[:, [0, 1, 5]]/[mass, mass, packet['yaw_inertia']]
    rng = np.random.default_rng(42)
    n = len(bank)
    probs = np.full((horizon, n), 1./n)
    best = np.inf
    for _ in range(3):
        paths = np.column_stack([rng.choice(n, 512, p=p) for p in probs])
        paths[:n] = np.arange(n)[:, None]
        admissible = valid[paths].all(1) & legal[paths[:, :-1], paths[:, 1:]].all(1)
        remaining = error - np.cumsum(dv[paths], axis=1)
        tracking = np.sum((remaining/[.12, .12, .18])**2, axis=2)
        balance = np.sum(((w[paths, 2:5]-w[1, 2:5])/a.LIMITS[2:5])**2, axis=2)
        cost = np.where(admissible, np.mean(tracking+.025*balance, axis=1), np.inf)
        i = int(cost.argmin())
        if cost[i] < best:
            best, chosen = cost[i], int(paths[i, 0])
        weights = np.exp(-(cost-cost[i])/.01)
        freq = np.array([np.bincount(column, weights=weights, minlength=n)
                         for column in paths.T])
        probs = .9*freq/weights.sum()+.1/n
    packet.setdefault('limited', []).append(dict(stage=stage, horizon=horizon,
        input=request, chosen=chosen, cost=best, nominal_cost=cost[0],
        teacher_cost=float(cost[1]) if np.isfinite(cost[1]) else None,
        predicted=w[chosen], delta=delta[chosen]))
    return candidates[chosen]
