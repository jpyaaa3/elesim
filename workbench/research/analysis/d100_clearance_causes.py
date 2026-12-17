"""Offline experiments on D100 housing/claw separation. No command transport."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from elesim_pilot.reconstruction.hug import HugModel
from elesim_pilot.robot_hug import HugCollision

DATA = Path("payload/data")
ARM = DATA / "models/planning/zed-mini"
ROOT = DATA / "policies/hug-d100"
CLAWS = ("gripper_claw_left", "gripper_claw_right")


def paths():
    model = HugModel(ROOT)
    for row in model.capture.rows:
        q = model.commands(row)
        bounded = np.clip(q, model.meta["lower"], model.meta["upper"])
        if np.max(abs(q-bounded)) > 1e-7:
            raise ValueError("Unexpected joint overrun")
        yield row["point"], bounded


def first_stop(item):
    point, q = item
    guard = HugCollision(ARM)
    body = np.eye(4)
    body[:3, 3] = [.315, 0., .087]
    world = body.copy()
    world[2, 3] += .32
    for i in range(1, len(q)):
        if np.array_equal(q[i-1], q[i]):
            continue
        start = time.monotonic()
        try:
            guard.require_path(q[i-1], q[i], world, body)
        except ValueError as exc:
            return dict(point=point, tick=i, reason=str(exc), elapsed=time.monotonic()-start,
                        start=q[i-1].tolist(), end=q[i].tolist())
    return dict(point=point, tick=None)


def transforms(arm, qs, claw):
    # The linear slide is common to the housing and both claws.
    pose = np.broadcast_to(np.eye(4), (len(qs), 4, 4))
    for index in arm.ancestry[claw]:
        joint = arm.joints[index]
        if joint["child"] == "housing":
            continue
        pose = pose @ joint["t"]
        if joint["index"] is not None:
            assert joint["kind"] == "revolute"
            angles = qs[:, joint["index"]] * joint["multiplier"] + joint["offset"]
            rot = Rotation.from_rotvec(angles[:, None]*joint["axis"]).as_matrix()
            pose[:, :3, :3] = pose[:, :3, :3] @ rot
    return pose


class Geometry:
    def __init__(self):
        import coal
        from scipy.spatial import ConvexHull
        self.coal = coal
        guard = HugCollision(ARM)
        self.arm = guard.geometry.arm
        self.identity = coal.Transform3s()
        self.tri, self.hull = {}, {}
        for name in ("housing", *CLAWS):
            path = DATA / "models/assemblies/zed-mini/assets" / name / f"{name}_mesh.obj"
            self.tri[name] = coal.MeshLoader().load(str(path))
            self.tri[name].computeLocalAABB()
            vertices = guard.mesh.vertices[name]
            faces = ConvexHull(vertices).simplices
            mesh = coal.BVHModelOBBRSS()
            mesh.beginModel(len(faces), 3*len(faces))
            for face in faces:
                mesh.addTriangle(*vertices[face])
            mesh.endModel()
            self.hull[name] = mesh
        self.req = coal.DistanceRequest()
        self.req.enable_signed_distance = False

    def distance(self, pose, claw, stroke=0., *, hull=False):
        meshes = self.hull if hull else self.tri
        dz = stroke if claw == CLAWS[1] else -stroke
        tf = self.coal.Transform3s(pose[:3,:3], pose[:3,3] + dz*pose[:3,2])
        return self.coal.distance(meshes["housing"], self.identity, meshes[claw], tf,
                                  self.req, self.coal.DistanceResult())

    def nominal(self, item):
        point, qs = item
        result = dict(point=point)
        for claw in CLAWS:
            poses = transforms(self.arm, qs, claw)
            for i in (0, 821, 1000):
                fk = self.arm.link_poses(qs[i])
                np.testing.assert_allclose(poses[i], np.linalg.inv(fk["housing"]) @ fk[claw], atol=1e-10)
            out = {}
            for name, stroke in (("open", 0.), ("mid", .01), ("closed", .02), ("hull", None)):
                gaps = np.array([self.distance(p, claw, stroke or 0., hull=stroke is None) for p in poses])
                out[name] = [float(gaps.min()*1000), int(gaps.argmin()), int(sum(gaps <= 1e-10))]
            result[claw] = out
        return result


def nominal(item):
    return Geometry().nominal(item)


def witnesses(item):
    """Find actual triangle intersections at sparse errors; absence is inconclusive."""
    point, qs = item
    geo = Geometry()
    arm = geo.arm
    coal = geo.coal
    req = coal.CollisionRequest()
    # Test each angular axis, each pair, and the eight box corners.
    signs = sorted(product((-1, 0, 1), repeat=3), key=lambda v: sum(map(abs, v)))
    errors = np.array([(0, *s) for s in signs]) * arm.uncertainty
    outcomes = {}
    for mode in ("bounded", "raw"):
        grid = qs[None, :, :] + errors[:, None, :]
        bounded = np.clip(grid, *arm.bounds.T)
        valid = np.any(abs(bounded-grid) > 1e-10, axis=2)
        if mode == "bounded":
            grid = bounded
            valid = np.ones_like(valid)
        mode_hits = {}
        base = transforms(arm, grid.reshape(-1, 4), "gripper_base")
        for claw in CLAWS:
            pose = base @ arm.joints[arm.ancestry[claw][-1]]["t"]
            local = np.array([line.split()[1:] for line in
                              (DATA / "models/assemblies/zed-mini/assets" / claw /
                               f"{claw}_mesh.obj").read_text().splitlines() if line.startswith("v ")], float)
            half = np.ptp(local, axis=0)/2
            center = local.min(0) + half
            extent = np.abs(pose[:, :3, :3]) @ half
            housing = np.asarray([geo.tri["housing"].aabb_local.min_, geo.tri["housing"].aabb_local.max_])
            assert np.all(housing[1] > housing[0])
            for mm in (0, 10, 20):
                dz = mm * (.001 if claw == CLAWS[1] else -.001)
                pos = pose[:, :3, 3] + pose[:, :3, :3] @ (center + [0, 0, dz])
                possible = (np.all(pos+extent >= housing[0]-1e-9, axis=1) &
                            np.all(pos-extent <= housing[1]+1e-9, axis=1) & valid.ravel())
                hits = mode_hits.setdefault(mm, {})
                for j in np.flatnonzero(possible):
                    i, tick = divmod(int(j), len(qs))
                    key = ''.join(str(k) for k, value in enumerate(signs[i], 1) if value)
                    if key in hits:
                        continue
                    p = pose[j]
                    tf = coal.Transform3s(p[:3,:3], p[:3,3] + dz*p[:3,2])
                    if coal.collide(geo.tri["housing"], geo.identity, geo.tri[claw], tf,
                                    req, coal.CollisionResult()):
                        hits[key] = dict(tick=tick, claw=claw, delta=(grid[i,tick]-qs[tick]).tolist())
        outcomes[mode] = mode_hits
    return dict(point=point, **outcomes)


def ablate(record):
    """Replay the first refused transition with the production 128-cell limit."""
    guard = HugCollision(ARM)
    arm = guard.geometry.arm
    q = np.array([record["start"], record["end"]])
    mid, span = q.mean(0), np.ptp(q, axis=0)/2
    err = arm.uncertainty
    gaps = arm.centers_and_clearances(mid)[1]
    ids = np.flatnonzero(gaps <= arm.pair_lipschitz @ (span+err) + 1e-9)
    claws = [i for i in ids if arm.pairs[i][0] == "housing" and arm.pairs[i][1] in CLAWS]
    out = dict(point=record["point"], pairs=len(ids))
    for key, width, pairs in (("full", span+err, ids), ("claws", span+err, claws),
                              ("motion", span, claws), ("static", err, claws)):
        start = time.monotonic()
        try:
            guard.mesh.require(mid, width, pairs, float("inf"))
            failure = None
        except ValueError as exc:
            failure = str(exc)
        out[key] = [failure, round(time.monotonic()-start, 5)]
    return out


def segment_boxes(item):
    """Enclose whole transitions, all claw openings, no servo error.

    Distance changes by at most downstream reach times each joint excursion.
    Use an independent bound from the actual extreme vertices, including
    both stroke endpoints. The linear slide cancels in the housing frame.
    """
    point, qs = item
    geo = Geometry()
    arm = geo.arm
    mesh = HugCollision(ARM).mesh
    result = dict(point=point)
    for claw in CLAWS:
        reach = mesh.radius[claw]
        lip = np.zeros(4)
        for k in reversed(arm.ancestry[claw]):
            j = arm.joints[k]
            if j["child"] == "housing":
                break
            if j["index"] is not None:
                assert j["kind"] == "revolute"
                lip[j["index"]] += abs(j["multiplier"]) * reach
            reach += np.linalg.norm(j["t"][:3, 3])
        # First group runs of ticks. Subdivide until single transitions.
        runs = [(0, len(qs)-1)]
        cells = []
        tests = 0
        unresolved = []
        while runs or cells:
            boxes = []
            for first, last in runs:
                sub = qs[first:last+1]
                boxes.append((first, last, sub.min(0), sub.max(0), 0))
            boxes.extend(cells)
            runs, cells = [], []
            centers = np.array([(lo+hi)/2 for _, _, lo, hi, _ in boxes])
            for pose, (first, last, lo, hi, depth) in zip(transforms(arm, centers, claw), boxes, strict=True):
                gap = geo.distance(pose, claw, hull=True)
                tests += 1
                if gap > lip @ ((hi-lo)/2) + 1e-7:
                    continue
                if last-first > 1:
                    mid = (first+last)//2
                    runs.extend([(first, mid), (mid, last)])
                elif depth >= 12 or gap <= 1e-7:
                    unresolved.append(last)
                else:
                    axis = np.argmax(lip * (hi-lo))
                    left, right = hi.copy(), lo.copy()
                    left[axis] = right[axis] = (lo[axis]+hi[axis])/2
                    cells.extend([(first,last,lo,left,depth+1), (first,last,right,hi,depth+1)])
        # A failed bound alone is not a triangle collision. Check synchronized
        # interpolation separately at both limits and at the half stroke.
        hits = {}
        for tick in sorted(set(unresolved)):
            blend = np.linspace(0., 1., 101)[:, None]
            samples = qs[tick-1] + blend*(qs[tick]-qs[tick-1])
            poses = transforms(arm, samples, claw)
            for mm in (0, 10, 20):
                samples_hit = [i for i, p in enumerate(poses)
                               if geo.distance(p, claw, .001*mm) <= 1e-10]
                if samples_hit:
                    hits[f"{tick}/{mm}"] = samples_hit
        result[claw] = dict(tests=tests, unresolved=sorted(set(unresolved)), hits=hits)
    return result


def interior(item):
    """Probe the error-box interior near lift; keep an explicit witness for each hit."""
    point, q = item
    geo = Geometry()
    c = geo.coal
    ticks = np.arange(740, 981)
    offsets = np.array([(0, a, b, d) for a, b, d in product(
        (-1., 0., 1.), np.linspace(-1., 1., 9), np.linspace(-1., 1., 9))])
    grid = q[ticks, None, :] + offsets * geo.arm.uncertainty
    grid = np.clip(grid, *geo.arm.bounds.T)
    ordered = grid.reshape(-1,4)
    base = transforms(geo.arm, ordered, "gripper_base")
    rows = {}
    for claw in reversed(CLAWS):
        poses = base @ geo.arm.joints[geo.arm.ancestry[claw][-1]]["t"]
        for mm in (20, 10, 0):
            if mm in rows:
                continue
            dz = mm * (.001 if claw == CLAWS[1] else -.001)
            req = c.CollisionRequest()
            for i, p in enumerate(poses):
                tf = c.Transform3s(p[:3,:3], p[:3,3] + dz*p[:3,2])
                if c.collide(geo.tri["housing"], geo.identity, geo.tri[claw], tf,
                             req, c.CollisionResult()):
                    tick = int(ticks[i//len(offsets)])
                    rows[mm] = dict(claw=claw, tick=tick, delta=(ordered[i]-q[tick]).tolist())
                    break
    return dict(point=point, hits=rows)


def fixed_error(item):
    """Single common bend offset, no roll or slide errors, all ticks."""
    point, q = item
    geo = Geometry()
    delta = np.array([0., 0., -.015, .0075])
    trial = q+delta
    inside = np.all((trial>=geo.arm.bounds[:,0]) & (trial<=geo.arm.bounds[:,1]), axis=1)
    out = dict(point=point, hits={})
    for claw in reversed(CLAWS):
        poses = transforms(geo.arm, trial, claw)
        for mm in (0,10,20):
            if mm in out["hits"]:
                continue
            dz = mm * (.001 if claw == CLAWS[1] else -.001)
            c = geo.coal
            req = c.CollisionRequest()
            for tick in np.flatnonzero(inside):
                p = poses[tick]
                tf = c.Transform3s(p[:3,:3], p[:3,3] + dz*p[:3,2])
                if c.collide(geo.tri["housing"], geo.identity, geo.tri[claw], tf,
                             req, c.CollisionResult()):
                    out["hits"][mm] = dict(claw=claw, tick=int(tick), delta=delta.tolist())
                    break
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = {"stops": first_stop, "nominal": nominal, "witnesses": witnesses,
             "ablate": ablate, "segments": segment_boxes, "interior": interior, "fixed": fixed_error}
    parser.add_argument("--mode", choices=modes, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--point", type=int, help="one capture point for a focused replay")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        data = paths()
        if args.mode == "ablate":
            if args.records is None:
                parser.error("ablate requires --records from stops")
            data = map(json.loads, args.records.read_text().splitlines())
        if args.point is not None:
            data = [r for r in data if (r["point"] if args.mode=="ablate" else r[0]) == args.point]
            if len(data) != 1:
                parser.error("point must identify one path")
        for row in pool.map(modes[args.mode], data):
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
