"""Oct 27 fixed-fixture policy, paced by the existing trajectory DDS tick."""
from hashlib import sha256

import numpy as np

from elesim_protocol.hug_linear import TRAVEL_BUDGET_M
from .wrap import WrapGraspConfig
from .wrap_policy import DeployedPolicy, LiftScript


GEOMETRY = (.05, 1.1, .368, .160, .55, 0., 0.)
DT = .01


class WrapDemo:
    def __init__(self, directory, home, mapping, *, abort_roll_current_ma=None):
        policy, manifest = directory / "policy.pt", directory / "interface.json"
        for path, digest in (
            (policy, "9712131dbe7fa474af7dd36c2fd01dc1830b0b14ce5dac91dfbf70d5bf109683"),
            (manifest, "55e1807b9af0d36c7a4058b32589921f30594980d8500edfe8755ef482e10442"),
        ):
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Oct 27 Wrap policy digest mismatch")
        self.cfg = WrapGraspConfig(object_geometry=GEOMETRY, abort_roll_current_ma=abort_roll_current_ma)
        self.policy = DeployedPolicy(policy, manifest, mapping=mapping, demo_home=home)
        self.reset()

    def reset(self):
        self.policy.reset()
        self.last = np.array(self.policy.waypoint)
        self.move = self.lift = None
        self.hold = self.wait = self.travel = 0
        self.request = False
        self.done = False

    def advance(self, measured, currents):
        cfg = self.cfg
        if any(cfg.exceeds_abort_current(motor, float(current)) for motor, current in currents.items()):
            raise RuntimeError("Wrap demo current limit")
        loaded = any(abs(float(currents.get(k, 0))) >= cfg.grasp_current_ma
                     for k in cfg.grasp_current_motor_ids)
        q = self._next(measured, loaded)
        self.travel += abs(q[0] - self.last[0])
        if (not np.isfinite(q).all() or self.travel > TRAVEL_BUDGET_M + 1e-9
                or np.any(q < self.policy.iface.lower) or np.any(q > self.policy.iface.upper)):
            raise RuntimeError("Wrap demo travel or joint limit")
        self.last = q
        return q

    def _next(self, measured, loaded):
        cfg = self.cfg
        if self.lift is not None:
            if self.lift.phase == "rolling":
                q = self.last.copy()
                q[1] = self.lift.advance()
                return q
            self.hold += 1
            self.done = self.hold * DT >= cfg.lift_hold_s
            return self.last

        if self.move is not None:
            if not loaded and self.step < self.steps:
                self.step += 1
                return self.origin + (self.move-self.origin) * (self.step/self.steps)
            if not loaded and np.any(abs(measured-self.move) > [cfg.settle_linear_tol_m,
                                                                *([cfg.settle_angle_tol_rad]*3)]):
                self.wait += 1
                if self.wait * DT > cfg.step_timeout_s:
                    raise RuntimeError("Wrap policy waypoint not reached")
                return self.last
            self.move = None
            if self.request and (loaded or np.all(measured[2:] <= cfg.wrap_gate_theta_max_rad)):
                self.lift = LiftScript(self.policy.iface)
                self.lift.start(float(measured[1]))
                return self.last
            if loaded:
                raise RuntimeError("Wrap contact before lift request")

        if self.policy.step_index >= self.policy.iface.max_steps:
            raise RuntimeError("Wrap policy step budget exhausted")
        target, self.request = self.policy.act(joint_estimate=measured,
                                              object_geometry=cfg.object_geometry,
                                              load_proxy=self.policy.ZERO_LOAD)
        self.origin = self.last
        self.move = np.array(target)
        self.move[2:] = np.clip(self.move[2:], -cfg.theta_command_max_rad, cfg.theta_command_max_rad)
        # Preserve the old approach time, interpolating at the Pilot tick rate.
        self.steps = round(cfg.approach_substeps * cfg.approach_substep_s / DT)
        self.step = self.wait = 0
        return self.last

    def preview(self, cancelled):
        points = [self.last]
        while not self.done:
            if cancelled() or len(points) >= 6000:
                raise RuntimeError("Wrap demo preview cancelled or timed out")
            points.append(self.advance(points[-1], {}))
        self.reset()
        return np.asarray(points), DT
