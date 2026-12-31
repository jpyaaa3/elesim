"""Offline perturbation plans for measured, link-local surface points.

The scene builder owns surface exposure checks. Keep these plans out of policy
observations. Each pulse has its own force audit and fixed recovery deadline.
"""
from dataclasses import dataclass
from math import cos, sin, sqrt, pi

import numpy as np

if __package__:
    from .go2_gen2_wrench import pulse
else:
    from go2_gen2_wrench import pulse


REGIONS = ("body", "plate", "housing", "arm", "front_leg", "rear_leg")


def direction(rng, *, spherical):
    azimuth = rng.uniform(0, 2*pi)
    z = rng.uniform(-1., 1.) if spherical else 0.
    radius = sqrt(1.-z*z)
    return (radius*cos(azimuth), radius*sin(azimuth), z)


@dataclass(frozen=True)
class Impact:
    region: str
    link: str
    point_local_m: tuple[float, float, float]
    start: int
    requested_ticks: int
    impulse_ns: float
    direction_world: tuple[float, float, float]

    outward_local: tuple[float, float, float] | None = None

    def forces(self, stage):
        if type(stage) is not int or stage not in (4, 5, 6):
            raise ValueError("unexpected impact stage")
        if self.region not in REGIONS or not isinstance(self.link, str) or not self.link.strip():
            raise ValueError("missing surface link")
        point = np.asarray(self.point_local_m, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("missing link-local surface point")
        if type(self.start) is not int or self.start < 0:
            raise ValueError("invalid start tick")
        ticks = self.requested_ticks
        if type(ticks) is not int or not (10 if stage == 4 else 5) <= ticks <= 20:
            raise ValueError("invalid requested duration")
        if not .1 <= self.impulse_ns <= (.9 if stage == 4 else 2.):
            raise ValueError("impulse outside stage")
        vector = np.asarray(self.direction_world, dtype=float)
        if vector.shape != (3,) or (stage == 4 and vector[2] != 0):
            raise ValueError("invalid world direction")
        # Evaluate the discrete midpoint peak before normalizing the pulse.
        for duration in range(ticks, 21):
            envelope = np.sin(pi * (np.arange(duration) + .5) / duration)
            if envelope.max() * (self.impulse_ns / (.01 * envelope.sum())) <= 40.:
                return pulse(vector, self.impulse_ns, duration)
        raise ValueError("no feasible duration")


def schedule(events, stage, ticks):
    """Return per-pulse forces and exclusive recovery ends, in physics ticks."""
    if type(ticks) is not int or ticks < 1:
        raise ValueError("invalid scene length")
    if stage == 6:
        if ticks != 3000 or not 2 <= len(events) <= 4:
            raise ValueError("expected two to four impacts in 30 seconds")
    elif len(events) != 1:
        raise ValueError("expected a single impact")
    result = []
    previous_end = 0
    for event in events:
        forces = event.forces(stage)
        end = event.start + len(forces) + 50
        if event.start < previous_end or end > ticks:
            raise ValueError("overlapping or truncated recovery")
        result.append((forces, end))
        previous_end = end
    return result


def parse_plan(profile, ticks):
    if (not isinstance(profile, dict) or set(profile) != {"events", "stage", "trace_substeps"}
            or type(profile["trace_substeps"]) is not bool or not isinstance(profile["events"], list)):
        raise ValueError("invalid registered impact schedule")
    try:
        events = [Impact(**row) for row in profile["events"]]
    except TypeError as exc:
        raise ValueError("invalid impact fields") from exc
    for event in events:
        ray = np.asarray(event.outward_local, dtype=float)
        if ray.shape != (3,) or not np.isclose(np.linalg.norm(ray), 1.):
            raise ValueError("missing registered exposure ray")
    return events, schedule(events, profile["stage"], ticks)
