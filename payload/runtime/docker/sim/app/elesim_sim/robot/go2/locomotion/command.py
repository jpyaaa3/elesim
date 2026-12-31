"""Smooth planar velocity commands and settle trot stops on support."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from elesim_sim.robot.go2.locomotion.kinematics import TROT_PHASE_OFFSET
from elesim_sim.robot.go2.locomotion.types import ALL_LEGS, Go2Command


_TROT_PHASE_OFFSETS = tuple(float(TROT_PHASE_OFFSET[leg]) for leg in ALL_LEGS)
_MOTION_NODES, _MOTION_WEIGHTS = np.polynomial.legendre.leggauss(8)
_MOTION_NODES = .5 * (_MOTION_NODES + 1.)
_MOTION_WEIGHTS = .5 * _MOTION_WEIGHTS


def trot_all_stance(time_s: float, *, gait_hz: float, duty: float) -> bool:
    """Whether the diagonal trot has its brief four-foot support window."""

    frequency = float(gait_hz)
    stance_duty = float(duty)
    timestamp = float(time_s)
    if (
        not math.isfinite(frequency)
        or not math.isfinite(stance_duty)
        or not math.isfinite(timestamp)
        or frequency <= 0.0
        or not 0.0 < stance_duty < 1.0
    ):
        raise ValueError(
            "trot support check needs finite time, positive gait_hz, and duty in (0, 1)"
        )
    phase = (timestamp * frequency) % 1.0
    return all((phase + offset) % 1.0 < stance_duty for offset in _TROT_PHASE_OFFSETS)


@dataclass
class Go2CommandShaper:
    """Acceleration-limit velocity changes and avoid stopping mid-swing.

    A zero request brakes the current command before the controller returns to
    its stand pose. A nonzero reversal keeps the gait active while the shaped
    command passes through zero.
    """

    linear_accel_mps2: float = 1.2
    yaw_accel_radps2: float = 3.0
    stop_dwell_s: float = 0.2
    current: Go2Command = field(default_factory=Go2Command)
    target: Go2Command = field(default_factory=Go2Command)
    _zero_since_s: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.linear_accel_mps2 = self._positive_finite(
            self.linear_accel_mps2, "linear_accel_mps2"
        )
        self.yaw_accel_radps2 = self._positive_finite(
            self.yaw_accel_radps2, "yaw_accel_radps2"
        )
        self.stop_dwell_s = self._non_negative_finite(self.stop_dwell_s, "stop_dwell_s")

    @staticmethod
    def _positive_finite(value: float, name: str) -> float:
        result = float(value)
        if not math.isfinite(result) or result <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
        return result

    @staticmethod
    def _non_negative_finite(value: float, name: str) -> float:
        result = float(value)
        if not math.isfinite(result) or result < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
        return result

    def set_target(self, command: Go2Command) -> None:
        self.target = command
        # is_idle uses a strict threshold: is_idle(0) is false even at zero.
        # Runtime refreshes zero every tick; preserve the braking dwell then.
        if any((command.vx, command.vy, command.yaw_rate)):
            self._zero_since_s = None

    def reset(self) -> None:
        self.current = Go2Command()
        self.target = Go2Command()
        self._zero_since_s = None

    def update(self, dt: float) -> Go2Command:
        self.current = self.preview(dt)
        return self.current

    def preview(self, dt: float) -> Go2Command:
        """Forecast the held target without advancing command or stop dwell."""
        step_s = float(dt)
        if not math.isfinite(step_s) or step_s < 0.0:
            raise ValueError("command-shaper dt must be finite and non-negative")

        dx = float(self.target.vx) - float(self.current.vx)
        dy = float(self.target.vy) - float(self.current.vy)
        distance = math.hypot(dx, dy)
        max_linear_delta = self.linear_accel_mps2 * step_s
        if distance > max_linear_delta and distance > 0.0:
            scale = max_linear_delta / distance
            dx *= scale
            dy *= scale

        dw = float(self.target.yaw_rate) - float(self.current.yaw_rate)
        max_yaw_delta = self.yaw_accel_radps2 * step_s
        dw = max(-max_yaw_delta, min(max_yaw_delta, dw))
        return Go2Command(
            vx=float(self.current.vx) + dx,
            vy=float(self.current.vy) + dy,
            yaw_rate=float(self.current.yaw_rate) + dw,
        )

    def preview_planar_displacement(self, dt: float) -> tuple[float, float]:
        """Integrate the same acceleration limit, including target saturation."""
        step_s = self._non_negative_finite(dt, "command preview dt")
        dx = float(self.target.vx) - float(self.current.vx)
        dy = float(self.target.vy) - float(self.current.vy)
        distance = math.hypot(dx, dy)
        ramp_s = min(step_s, distance / self.linear_accel_mps2)
        travel = self.linear_accel_mps2 * ramp_s * (step_s - .5 * ramp_s)
        scale = travel / distance if distance > 0.0 else 0.0
        return (float(self.current.vx) * step_s + dx * scale,
                float(self.current.vy) * step_s + dy * scale)

    def preview_yaw_displacement(self, times_s) -> np.ndarray:
        """Integrate the bounded yaw acceleration without advancing state."""
        times = np.asarray(times_s, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0.):
            raise ValueError('yaw preview requires finite nonnegative 1D times')
        delta = float(self.target.yaw_rate) - float(self.current.yaw_rate)
        ramp = np.minimum(times, abs(delta)/self.yaw_accel_radps2)
        return (float(self.current.yaw_rate)*times
                + math.copysign(self.yaw_accel_radps2, delta)*ramp*(times-.5*ramp))

    def preview_planar_motion(self, times_s) -> tuple[np.ndarray, np.ndarray]:
        """Forecast XY travel and yaw relative to the current body heading.

        Velocity commands remain body aligned while heading changes. Split
        quadrature at the two acceleration saturation times; steady commands
        use an exact circular arc and straight commands an exact ramp integral.
        The requested times are evaluated together without advancing the shaper.
        """
        times = np.asarray(times_s, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(times < 0.):
            raise ValueError('motion preview requires finite nonnegative 1D times')
        current = np.array([self.current.vx, self.current.vy], dtype=float)
        delta = np.array([self.target.vx, self.target.vy], dtype=float) - current
        distance = float(np.linalg.norm(delta))
        linear_ramp = distance / self.linear_accel_mps2
        w = float(self.current.yaw_rate)
        dw = float(self.target.yaw_rate) - w
        yaw_ramp = abs(dw) / self.yaw_accel_radps2
        yaw_accel = math.copysign(self.yaw_accel_radps2, dw)
        ramp = np.minimum(times, yaw_ramp)
        headings = w*times + yaw_accel*ramp*(times-.5*ramp)
        if distance == 0. and dw == 0.:
            # Stable also as w approaches zero: avoid subtracting cos(theta)
            # from one or dividing the displacement by a small yaw rate.
            if w == 0.:
                # sinc(0) is exactly one. Keep the cross term for signed zero.
                along, across = times, .5*times*headings
            else:
                along = times*np.sinc(headings/np.pi)
                across = .5*times*headings*np.sinc(headings/(2.*np.pi))**2
            travel = np.empty((len(times), 2))
            travel[:, 0] = along*current[0]-across*current[1]
            travel[:, 1] = across*current[0]+along*current[1]
            return travel, headings
        if w == 0. and dw == 0.:
            ramp = np.minimum(times, linear_ramp)
            scale = self.linear_accel_mps2*ramp*(times-.5*ramp)/max(distance, 1e-12)
            return times[:, None]*current + scale[:, None]*delta, headings
        edges = np.sort(np.stack((np.zeros_like(times), np.minimum(times, linear_ramp),
                                  np.minimum(times, yaw_ramp), times), axis=1), axis=1)
        widths = np.diff(edges, axis=1)
        nodes = edges[:, :-1, None] + widths[..., None]*_MOTION_NODES
        velocity = current + np.minimum(nodes/max(linear_ramp, 1e-12), 1.)[..., None]*delta
        ramp = np.minimum(nodes, yaw_ramp)
        angle = w*nodes + yaw_accel*ramp*(nodes-.5*ramp)
        sine, cosine = np.sin(angle), np.cos(angle)
        rotated = np.stack((cosine*velocity[..., 0]-sine*velocity[..., 1],
                            sine*velocity[..., 0]+cosine*velocity[..., 1]), axis=-1)
        travel = np.sum(rotated*(widths[..., None]*_MOTION_WEIGHTS)[..., None], axis=(1, 2))
        return travel, headings

    def braking_ready(self, *, time_s: float, threshold: float) -> bool:
        """Finish command braking/dwell; actual contact owns the support gate."""
        now = float(time_s)
        idle_threshold = float(threshold)
        if not math.isfinite(now) or not math.isfinite(idle_threshold) or idle_threshold < 0.0:
            raise ValueError("stop readiness needs finite time and non-negative threshold")
        if not self.target.is_idle(idle_threshold) or not self.current.is_idle(idle_threshold):
            self._zero_since_s = None
            return False

        if self._zero_since_s is None:
            self._zero_since_s = now
        return now - self._zero_since_s >= self.stop_dwell_s

    def stop_ready(
        self,
        *,
        time_s: float,
        threshold: float,
        gait_hz: float,
        gait_duty: float,
    ) -> bool:
        """Retain the nominal support-window rule for the legacy gait."""
        now = float(time_s)
        if not self.braking_ready(time_s=now, threshold=threshold):
            return False
        if trot_all_stance(now, gait_hz=gait_hz, duty=gait_duty):
            return True
        period_s = 1.0 / float(gait_hz)
        return now - self._zero_since_s >= period_s
