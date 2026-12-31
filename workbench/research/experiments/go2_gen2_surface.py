"""Flat floor, sampled per foot in the world frame at 100 Hz.

The plane is the low-friction substrate in the shared flat-ground assembly.
Use the absolute coefficient at the spherical foot center projected onto it.
Never supply the spatial map as an input to the gait or residual actor.
"""
import numpy as np

if __package__:
    from .go2_compound_boot import FEET, _forces, read_foot_friction
else:
    from go2_compound_boot import FEET, _forces, read_foot_friction


def surface(case):
    spec = case["gen2_surface"]
    if (not isinstance(spec, dict) or set(spec) != {"normal", "offset_m", "before", "after"}
            or case.get("path") != "D2" or not case.get("arm_diagnostics")
            or any(k in case for k in ("mu", "physical", "events", "suite", "terrain", "push"))):
        raise ValueError("invalid or competing stage-three material")
    normal = np.asarray(spec["normal"], dtype=float)
    pair = np.asarray([spec["before"], spec["after"]], dtype=float)
    offset = float(spec["offset_m"])
    fourth = case.get("gen2_stage_four") is True
    if "gen2_stage_four" in case and (not fourth or "gen2_stage_three" in case):
        raise ValueError("ambiguous material stage")
    low, high = (.50, 1.05) if fourth else (.65, .95)
    if (normal.shape != (2,) or pair.shape != (2,) or not np.isfinite(offset)
            or not np.isclose(np.linalg.norm(normal), 1., atol=1e-9, rtol=0)
            or not ((pair >= low) & (pair <= high)).all()):
        raise ValueError("invalid unit boundary or friction")
    return normal, offset, pair


class SurfaceTrace:
    def __init__(self, case, robot, floor, initial):
        self.normal, self.offset, self.mu = surface(case)
        self.robot, self.floor = robot, floor
        self.links = [robot.get_link(name) for name in FEET]
        self.previous = np.full(4, .8)
        np.testing.assert_allclose(initial, self.previous, rtol=0, atol=1e-6)
        self.material = []
        self.force = []

    def before(self, tick, raw):
        if tick != len(self.force) or tick != len(self.material):
            raise ValueError("unpaired material tick")
        xy = np.asarray(raw.feet)[0, :, :2]
        if xy.shape != (4, 2) or not np.isfinite(xy).all():
            raise ValueError("invalid foot positions")
        target = self.mu[(xy @ self.normal >= self.offset).astype(int)]
        for i in np.flatnonzero(target != self.previous):
            self.links[i].set_friction(float(target[i]))
        self.material.append(read_foot_friction(self.robot, target))
        self.previous = target

    def after(self, tick):
        if tick != len(self.force) or len(self.material) != tick+1:
            raise ValueError("unpaired contact tick")
        force = _forces(self.robot, self.floor, self.links)
        if force.shape != (4, 3) or not np.isfinite(force).all():
            raise ValueError("invalid ground reaction")
        self.force.append(force.copy())

    def export(self):
        if len(self.force) != len(self.material):
            raise ValueError("missing contact evidence")
        read_foot_friction(self.robot, self.previous)
        return dict(gen2_material=np.asarray(self.material).reshape(-1, 4),
                    gen2_reaction=np.asarray(self.force).reshape(-1, 4, 3))
