"""Public Gen2 arm geometry probe. No Servo, DDS or Genesis execution.

Run with Pilot, Sim and protocol project roots on PYTHONPATH. The sample
generator itself only depends on numpy and the legacy arm pose constants.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from workbench.research.experiments.go2_compound_domains import CAPTURE, HOME, TRACKING


DT = .01
PEAK = {
    "hold": HOME,
    "linear": (-.110, *HOME[1:]),
    "roll": (HOME[0], .15, *HOME[2:]),
    "four": (-.110, .10, HOME[2]+.02, HOME[3]-.02),
    "capture": CAPTURE,
}


def samples(name: str, half_ticks: int = 150) -> np.ndarray:
    """Return Home → peak → Home targets in metres, roll and per-node radians.

    Both endpoints are present. Sample k is applied at k*DT. The prior
    arm_target uses cubic interpolation. Use the same poses with zero
    analytical velocity AND acceleration at each end of the quintic.
    """
    if name not in PEAK or type(half_ticks) is not int or half_ticks < 1:
        raise ValueError("unknown path or invalid half_ticks")
    u = np.arange(half_ticks+1, dtype=float)/half_ticks
    s = u**3*(10.+u*(-15.+6.*u))
    outward = np.asarray(HOME)+s[:, None]*(np.asarray(PEAK[name])-HOME)
    outward[-1] = PEAK[name]
    return np.concatenate([outward, outward[-2::-1]])


def _check_segments(guard, world, body, q):
    for k, (start, target) in enumerate(zip(q, q[1:]), 1):
        try:
            guard.require_path(start, target, world, body)
        except ValueError as error:
            return dict(accepted=False, first_rejected_segment=k, reason=str(error))
    return dict(accepted=True)


def diagnose(half_ticks=150, *, paths_in=None):
    """Compare static model checks for direct and tickwise goals on level floor."""
    import yaml
    from elesim_pilot.robot.arm.manual_collision import ManualArmCollision
    from elesim_pilot.robot.arm.mounts.go2_mount import Go2ArmMount
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
    from elesim_sim.config.schema import SpawnConfig
    from elesim_sim.simulation.arm_clearance import ArmClearance

    payload = Path(__file__).resolve().parents[3]/"payload"
    models = payload/"data/models"
    plan = models/"planning/zed-mini"
    assembly = models/"assemblies/zed-mini"
    config = yaml.safe_load((payload/"config/sim/config.yaml").read_text())["robot"]
    spawn = config["go2"]["spawn"]
    arm = config["arm"]["spawn"]
    base = SpawnConfig(go2_spawn_height=spawn["spawn_height"],
                       go2_mount_offset_m=tuple(spawn["mount_offset_m"]),
                       go2_spawn_euler_deg=tuple(spawn["spawn_euler_deg"]),
                       pitch=arm["pitch"], n_seg=arm["n_seg"])
    sim = ArmClearance(plan, base, assembly=assembly)
    mount = Go2ArmMount.from_context(
        use_go2=True, spawn_xyz=arm["xyz"], go2_spawn_height=base.go2_spawn_height,
        go2_spawn_euler_deg=base.go2_spawn_euler_deg, mount_offset_body_m=base.go2_mount_offset_m,
        ik_context=dict(spawn_euler_deg=arm["euler_deg"]))
    world = mount.arm_base_world_transform(*mount.default_go2_pose())
    body = mount.arm_base_world_transform((0.,)*3, (0.,)*3)
    if not np.allclose(body[:3, :3], np.eye(3)):
        raise ValueError("Sim clearance model assumes axis-aligned mount")
    pilot = ManualArmCollision(plan)
    legacy = ArmSelfCollision(plan, joint_uncertainty=TRACKING)
    paths = {}
    for name in (PEAK if paths_in is None else paths_in):
        q = samples(name, half_ticks) if paths_in is None else paths_in[name]
        if q.shape != (2*half_ticks+1,4) or not np.isfinite(q).all():
            raise ValueError("invalid sweep")
        # Include all four linear substep interpolation endpoints within each tick.
        grid = q[:-1, None, :] + np.diff(q, axis=0)[:, None, :]*np.arange(4)[None, :, None]/4
        grid = np.vstack((grid.reshape(-1, 4), q[-1]))
        gaps = np.concatenate([sim.gaps(grid[i:i+128]) for i in range(0, len(grid), 128)], axis=1)
        try:
            sim.check(grid)
            checked = dict(accepted=True)
        except ValueError as error:
            checked = dict(accepted=False, reason=str(error))
        paths[name] = dict(
            sim_samples=checked, body_floor_min_mm=(1000*gaps.min(axis=1)).tolist(),
            legacy_segment=legacy.certify_segment(q[0], q[half_ticks]),
            pilot_direct=_check_segments(pilot, world, body, q[::half_ticks]),
            pilot_tickwise=_check_segments(pilot, world, body, q),
            peak_abs_speed=(np.abs(np.diff(q, axis=0)).max(axis=0)/DT).tolist(),
            peak=q[half_ticks].tolist(), target_sha256=sha256(q.astype("<f8").tobytes()).hexdigest(),
        )
    return dict(scope="static_geometry_only", verified_dynamic=False, verified_servo=False,
                verified_operator_admission=False, dt=DT, half_ticks=half_ticks,
                base_height_m=base.go2_spawn_height, assembly="zed-mini", paths=paths)


if __name__ == "__main__":
    print(json.dumps(diagnose(), allow_nan=False, indent=2))
