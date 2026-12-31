"""Short measured walks for the loopback room probe, in Genesis step time."""
import os

import numpy as np


# 100 Hz. Leave a second for standing, then at least 1.5 s for braking.
# The stock PyMPC idle threshold is .05 m/s. The .8 m/s Home shortcut is
# intentionally not a request in this test.
_BEGIN, _END = 100, 350
_SPEED = .09
_BRAKE_M = .22


def require_loopback(settings, source, peer):
    if (os.environ.get("ROS_LOCALHOST_ONLY") != "1" or settings.network_interface != "lo"
            or settings.discovery_mode != "static" or settings.static_peers != ("127.0.0.1",)
            or not settings.system_id.startswith("slam_step_")
            or source != "sim_" + settings.system_id or peer != "pilot_" + settings.system_id):
        raise ValueError("walking requires an isolated loopback Sim and probe Pilot")


def require_profile(args, bundle, cfg):
    gait = bundle.go2_locomotion_config
    if (args.fixed or not args.media or args.steps < 500 or cfg.use_hardware or not cfg.use_go2
            or bundle.sim_param.dt != .01 or gait.mirror_from_host or gait.mode != "pympc"
            or gait.mpc_solver_backend != "jax_mppi" or not 0. < gait.command_idle_threshold < _SPEED):
        raise ValueError("walking requires mobile Sim with media, deployed PyMPC and >=500 steps")


class Walk:
    """Gate each burst on fresh body feedback and latch its measured stop."""

    def __init__(self, phase_start):
        self.phase_start = phase_start
        self._start = -1
        self._origin = None
        self._braking = False

    def sample(self, body):
        step = body["sim_step_count"]
        stage = body["go2_locomotion_stage"]
        base = np.asarray([body["go2_base_pos"], body["go2_base_rpy"],
                           body["go2_base_lin_vel_body"], body["go2_base_ang_vel"]], float)
        if (type(step) is not int or step < 0 or not np.isfinite(body["sim_time_s"])
                or stage not in {"stand", "to_ready", "ready_hold", "walk", "to_stand"}
                or base.shape != (4, 3) or not np.isfinite(base).all()):
            raise ValueError("invalid simulated walk feedback")
        position, angles, linear, angular = base
        # The generated room extends to x=2 and y=-1.4..1.5. Keep all
        # passes close to spawn and leave clearance for the mounted arm.
        if (not -.1 <= position[0] <= .65 or abs(position[1]) > .3
                or not .18 <= position[2] <= .5 or np.max(abs(angles)) > .5
                or np.linalg.norm(linear) > 1.5 or np.linalg.norm(angular) > 6.):
            raise ValueError("simulated walk left the short straight room path")

        start = self.phase_start.value
        if start != self._start:
            self._start, self._origin, self._braking = start, None, False
        speed = 0.
        if start >= 0 and _BEGIN <= step-start < _END and not self._braking:
            if self._origin is None and stage == "stand" and np.linalg.norm(linear) < .08:
                self._origin = position[:2].copy()
            if self._origin is not None:
                self._braking = np.linalg.norm(position[:2]-self._origin) >= _BRAKE_M
                if not self._braking:
                    speed = _SPEED
        return [speed, 0., 0.], dict(stage=stage, position=position.tolist(), rpy=angles.tolist(),
                                    linear=linear.tolist(), angular=angular.tolist(), phase_step=start)


def summarize(phase, samples, commands):
    """Use measured travel and controller stage, independent of requested distance."""
    if any(c.get("go2_vel") not in ([_SPEED, 0., 0.], [0., 0., 0.]) for c in commands):
        raise AssertionError("unexpected Sim walk command")
    forward = [c for c in commands if c["go2_vel"][0] > 0.]
    stages = [s["stage"] for s in samples]
    positions = np.asarray([s["position"] for s in samples])
    travel = positions[:, :2] - positions[0, :2]
    distance = np.linalg.norm(travel, axis=1)
    if phase in ("quiet", "off", "on"):
        if (len(forward) < 2 or stages.count("walk") < 2 or travel[-1, 0] < .02
                or distance.max() > .30 or commands[0]["go2_vel"][0] or commands[-1]["go2_vel"][0]
                or stages[-1] != "stand"):
            raise AssertionError(f"missing measured forward walk or settled stop during {phase}")
    elif forward or "walk" in stages:
        raise AssertionError("walk outside the measurement windows")
    return dict(forward_commands=len(forward), walk_samples=stages.count("walk"),
                forward_m=float(travel[-1, 0]), max_distance_m=float(distance.max()),
                max_lateral_m=float(np.max(abs(travel[:, 1]))), final_stage=stages[-1],
                final_speed_mps=float(np.linalg.norm(samples[-1]["linear"])))
