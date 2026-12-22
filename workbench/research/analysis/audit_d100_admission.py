"""Read-only comparison of archived D100 trials and Pilot admission, without DDS."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from elesim_pilot.reconstruction.hug import HugModel

DATA = Path("payload/data")
EVIDENCE = Path("workbench/evidence/generated")


class BatchAdmission(HugModel):
    """Collect the same geometry checks as capture_solution, amortizing Node startup."""

    def __init__(self):
        super().__init__(DATA / "policies/hug-d100")
        self.checks = []
        self.body = None

    def _kernel(self, payload, body):
        if self.body is not None and body != self.body:
            raise ValueError("Unexpected second geometry kernel")
        self.body = body
        self.checks.append(payload)

    def results(self):
        if not self.checks:
            return []
        script = self.kernel + "\nfor (const INPUT of " + json.dumps(self.checks) + ") {\n" + self.body + "\n}"
        output = subprocess.run(["node"], input=script, text=True, capture_output=True,
                                check=True, timeout=60)
        return [json.loads(line) for line in output.stdout.splitlines()]


def placements(folder, paths):
    model = BatchAdmission()
    selected = []
    counts = Counter()
    with (folder / "trials.csv").open() as stream:
        for trial in csv.DictReader(stream):
            group = ("center" if float(trial["radius_mm"]) == 0 else "offset", trial["reason"])
            xy = [float(trial[key]) for key in ("actual_x_mm", "actual_y_mm")]
            row = model.capture_solution(xy, 1.)
            if row is None:
                counts[group + ("outside_capture",)] += 1
            else:
                selected.append((group, row["point"]))
    for (group, point), rejection in zip(selected, model.results(), strict=True):
        counts[group + (rejection or paths[point],)] += 1
    for key, n in sorted(counts.items()):
        print(folder.name, *key, n)


def sweep_paths():
    """Fixed level Go2, ZED Mini, exact Home. Stop at the first failed transition."""
    from elesim_pilot.robot_hug import HugCollision, RobotHug
    from elesim_protocol import SimMappingConfig

    root = DATA / "policies/hug-d100"
    model = HugModel(root)
    body = np.eye(4)
    body[:3, 3] = [.315, 0., .087]
    base = body.copy()
    base[2, 3] += .32
    mount = SimpleNamespace(arm_base_world_transform=lambda *_: body)
    fixture = SimpleNamespace(model_dir=DATA / "models/planning/zed-mini",
                              world_path=Path("payload/config/pilot/world.yaml"),
                              _context=lambda _: {"base_world_T": base},
                              connection=SimpleNamespace(mapping=SimMappingConfig()),
                              service=SimpleNamespace(_go2_arm_mount=mount))
    hug = RobotHug(fixture, root, None, [.4, .1, .55], 100)
    model.validate_robot(hug.model_dir / "arm.urdf")
    # This historical comparison intentionally sweeps the uncorrected references
    # on CPU. Production uses the calibrated commands and mounted CUDA validator.
    def sweep(path, *, start, max_step):
        guard = HugCollision(hug.model_dir)
        guard.require_path(start, path[0], base, body)
        for left, right in zip(path, path[1:]):
            if not np.array_equal(left, right):
                guard.require_path(left, right, base, body)

    for row in model.capture.rows:
        try:
            hug._certify(np.array(model.meta["home"]), model.commands(row),
                         model.meta["dt_s"], model, lambda: False, sweep)
            reason = "pass"
        except (ValueError, RuntimeError) as exc:
            reason = str(exc)
        print(json.dumps([row["point"], reason]), flush=True)


def rank_changes():
    table = HugModel(DATA / "policies/hug-d100").capture
    for radius in (1, 3, 5, 10):
        counts = Counter()
        for center in table.centers:
            initial = table.select(center, 1.)["point"]
            for theta in np.arange(16) * np.pi / 8:
                xy = center + radius * np.array([np.cos(theta), np.sin(theta)])
                pinned = table.select(xy, 1., planned_point=initial)
                if pinned is None:
                    counts["left_region"] += 1
                elif table.select(xy, 1.)["point"] != pinned["point"]:
                    counts["rank_changed"] += 1
                else:
                    counts["unchanged"] += 1
        print(radius, dict(counts))


def trace_mesh(folder, *, nominal=False, closed=False):
    """Discrete triangle intersection at one assumed claw stop, four-axis FK only."""
    import coal
    from elesim_pilot.robot.arm.self_collision import ArmSelfCollision

    class RecordedPose(ArmSelfCollision):
        def _q(self, q):
            # Trace FK only. Preserve even small servo overshoots and float32
            # rounding at stops; clipping the log would change the geometry.
            q = np.asarray(q, dtype=float)
            if q.shape != (4,) or not np.isfinite(q).all():
                raise ValueError("Invalid recording")
            return q

    arm = RecordedPose(DATA / "models/planning/zed-mini")
    assets = DATA / "models/assemblies/zed-mini/assets"
    names = ("housing", "gripper_claw_left", "gripper_claw_right")
    meshes = {n: coal.MeshLoader().load(str(assets / n / f"{n}_mesh.obj")) for n in names}
    def recordings():
        if nominal:
            model = HugModel(DATA / "policies/hug-d100")
            for row in model.capture.rows:
                yield row["point"], [{"tick": i, "command": q}
                                     for i, q in enumerate(model.commands(row))]
        else:
            for path in sorted(folder.glob("anchor-*/trace.json")):
                yield path.parent.name, json.loads(path.read_text())

    for label, frames in recordings():
        for field in (("command",) if nominal else ("command", "actual")):
            hits = {n: [] for n in names[1:]}
            outside = 0
            for frame in frames:
                q = np.asarray(frame[field])
                outside += int(np.any(abs(q - np.clip(q, *arm.bounds.T)) > 1e-7))
                poses = arm.link_poses(q)
                if closed:
                    # Apply local prismatic displacements without touching cached poses.
                    poses = poses.copy()
                    for name, dz in zip(names[1:], (-.02, .02)):
                        poses[name] = poses[name].copy()
                        poses[name][:3, 3] += poses[name][:3, 2] * dz
                tf = {n: coal.Transform3s(poses[n][:3, :3], poses[n][:3, 3]) for n in names}
                for n in hits:
                    if coal.collide(meshes["housing"], tf["housing"], meshes[n], tf[n],
                                    coal.CollisionRequest(), coal.CollisionResult()):
                        hits[n].append(frame["tick"])
            print(json.dumps(dict(label=label, field=field, closed=closed, ticks=len(frames),
                                  outside=outside, hits=hits)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mesh", action="store_true")
    mode.add_argument("--nominal-mesh", action="store_true")
    mode.add_argument("--closed-mesh", action="store_true")
    mode.add_argument("--sweep", action="store_true")
    mode.add_argument("--rank", action="store_true")
    mode.add_argument("--paths", type=Path)
    args = parser.parse_args()
    if args.sweep:
        sweep_paths()
    elif args.rank:
        rank_changes()
    elif args.mesh or args.nominal_mesh or args.closed_mesh:
        trace_mesh(EVIDENCE / "d100-contact-handoff-01", nominal=not args.mesh, closed=args.closed_mesh)
    else:
        paths = {row["point"]: "geometry_pass" for row in BatchAdmission().capture.rows}
        if args.paths:
            with args.paths.open() as stream:
                results = dict(json.loads(line) for line in stream)
            if results.keys() != paths.keys():
                raise ValueError("Incomplete D100 path sweep")
            paths = results
        for prefix in ("d100", "d100-free"):
            placements(EVIDENCE / f"{prefix}-offsets-20261213", paths)
