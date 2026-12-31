"""Conservative nominal geometry checks for the synthetic vent inspection.

Run with python3 -m workbench.research.analysis.slam_vent_clearance OUTPUT.
No control, physical calibration or contact simulation is involved.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from elesim_pilot.robot.arm.self_collision import ArmSelfCollision
from elesim_pilot.slam.geometry import Wrist, inverse, transform
from workbench.research.experiments.slam import pipe


_LINKS = ("plate", "housing", "wedge", *(f"node{i}" for i in range(10)),
          "gripper_base", "gripper_claw_left", "gripper_claw_right", "camera")
_BOXES = ("room", *(f"furniture_{i}" for i in range(1, 6)), "floor", "ceiling",
          "negative_y", "positive_y", "cap", "support", "wall_left", "wall_right",
          "wall_below", "wall_above")
_LENSES = np.array([[-.025, .03025, 0.], [.038, .03025, 0.]])


def _vector(text):
    values = np.array(text.split(), dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("invalid model vector")
    return values


def _geometry(data, model):
    root = data / "models/assemblies/zed-mini"
    bundle = json.loads((root / "bundle.json").read_text())

    def read(name):
        raw = (root / name).read_bytes()
        digest = sha256(raw).hexdigest()
        if (digest != bundle["files"][name]["sha256"]
                or model.source_hashes.get(name, digest) != digest):
            raise ValueError(f"planning/assembly model mismatch for {name}")
        return raw

    robot = ElementTree.fromstring(read("robot.urdf"))
    mount = robot.find("./joint[@name='j_go2_base_arm_plate']/origin")
    plate = np.eye(4)
    plate[:3, 3] = _vector(mount.get("xyz"))
    if (not np.array_equal(plate[:3, 3], [.315, 0., .087])
            or np.any(_vector(mount.get("rpy")) != 0.)):
        raise ValueError("vent fixture assumes the stock Go2 mount")
    arm = ElementTree.fromstring(read("arm.urdf"))
    if (model.base != "plate" or set(model.names) != set(_LINKS) - {"camera"}
            or sorted(link.get("name") for link in arm.findall("link")) != sorted(_LINKS)):
        raise ValueError("incomplete ZED Mini arm model")
    vertices = {}
    for name in _LINKS:
        link = arm.find(f"./link[@name='{name}']")
        # There is no URDF collision primitive or planning sphere for the ZED.
        # Include its complete shipped housing and lens mesh explicitly.
        kind = "visual" if name == "camera" else "collision"
        geometry, = link.findall(kind)
        origin = geometry.find("origin")
        mesh, = geometry.findall("geometry/mesh")
        if (any(np.any(_vector(origin.get(k)) != 0.) for k in ("xyz", "rpy"))
                or np.any(_vector(mesh.get("scale", "1 1 1")) != 1.)):
            raise ValueError(f"unexpected mesh transform for {name}")
        lines = read(mesh.get("filename")).decode().splitlines()
        v = np.array([_vector(line[2:]) for line in lines if line.startswith("v ")])
        if v.ndim != 2 or len(v) < 4:
            raise ValueError(f"missing mesh vertices for {name}")
        if name.startswith("gripper_claw_"):
            # The planner fixes both claw slides at zero. The union of the
            # endpoint vertices bounds all linear interpolants at any opening.
            joint, = [j for j in arm.findall("joint") if j.find("child").get("link") == name]
            if joint.get("type") != "prismatic":
                raise ValueError("expected sliding claws")
            axis = _vector(joint.find("axis").get("xyz"))
            ends = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
            expected = [-.02, 0.] if name.endswith("left") else [0., .02]
            if ends != expected or not np.array_equal(axis, [0., 0., 1.]):
                raise ValueError("claw stroke differs from the planning model")
            v = np.vstack([v + axis * amount for amount in ends])
        vertices[name] = v
    return plate, vertices, bundle["bundle_id"]


def _rates(straight):
    # d(10u³ - 15u⁴ + 6u⁵)/du = 30u²(1-u)² <= 1.875. Use |cos| <= 1
    # for the insertion arch and the two scan sinusoids in pipe.arm_q_at.
    if straight:
        return np.array([.13, 0., 0., 0.]) * 1.875/5
    insert = np.array([.13, 0., .009*np.pi, .006*np.pi]) * 1.875/2
    scan = np.array([0., .28*2*np.pi, .013*4*np.pi, .034*4*np.pi]) * 1.875/3
    return np.maximum(insert, scan)


def _speeds(model, vertices, rates, relative_to=None):
    """Sum velocity bounds along each chain, excluding any rigid common prefix."""
    def bound(name, exclude):
        reach = np.linalg.norm(vertices[name], axis=1).max()
        speed = 0.
        for i in reversed(model.ancestry[name]):
            if i in exclude:
                break
            joint = model.joints[i]
            idx = joint["index"]
            if idx is not None:
                sliding = joint["kind"] == "prismatic"
                speed += abs(joint["multiplier"]) * rates[idx] * (1. if sliding else reach)
                if sliding:
                    reach += np.abs(model.bounds[idx]).max()
            reach += np.linalg.norm(joint["t"][:3, 3])
        return speed

    if relative_to is None:
        return np.array([bound(name, ()) for name in vertices])
    return np.array([bound(name, model.ancestry[relative_to])
                     + bound(relative_to, model.ancestry[name]) for name in vertices])


def _bounds(vertices, poses, reference):
    result = []
    for name, points in vertices.items():
        moved = transform(reference @ poses[name], points)
        result.append([moved.min(axis=0), moved.max(axis=0)])
    return np.asarray(result)


def _separation(links, obstacles):
    """A positive AABB distance certifies separation, overlap is inconclusive."""
    delta = np.maximum(links[:, None, 0] - obstacles[None, :, 1],
                       obstacles[None, :, 0] - links[:, None, 1])
    return np.linalg.norm(np.maximum(delta, 0.), axis=2)


def _external(links, boxes):
    # The enclosure contains the robot, unlike all remaining solid boxes.
    inside = np.minimum(links[:, 0] - boxes[0, 0], boxes[0, 1] - links[:, 1]).min(axis=1)
    return np.column_stack((inside, _separation(links, boxes[1:])))


def _minimum(clearance, times, names, obstacles, speed):
    # Every t has a sampled neighbour no farther than half the step. Distance
    # between material points can decrease by at most their relative travel.
    slack = speed * np.diff(times).max() * .5
    lower = clearance - slack[None, :, None]
    k, link, obstacle = np.unravel_index(lower.argmin(), lower.shape)
    a, b = (names[link], obstacles[obstacle]) if obstacles else names[link]
    return dict(link=a, obstacle=b, sample_s=float(times[k]), sampled_min_m=float(clearance.min()),
                witness_gap_m=float(clearance[k, link, obstacle]), travel_bound_m=float(slack[link]),
                lower_bound_m=float(lower[k, link, obstacle]), separated=bool(lower.min() > 0))


def check(data=Path("payload/data"), *, hz=200, seed=17, straight=False):
    if type(hz) is not int or not 4 <= hz <= 1000 or hz % pipe._HZ:
        raise ValueError("expected 4..1000 Hz divisible by camera rate")
    model = ArmSelfCollision(data / "models/planning/zed-mini", cover_claw_travel=True)
    plate, vertices, bundle = _geometry(data, model)
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", plate)
    if wrist.arm.model_digest != model.source_hashes["arm_model.json"]:
        raise ValueError("arm model differs from planning input")
    times = np.linspace(0., 5., 5*hz + 1)
    joints = np.stack([pipe.arm_q_at(t, straight=straight) for t in times])
    rates = _rates(straight)
    frames = list(pipe.trajectory(straight=straight))
    if (not np.allclose(joints[::hz // pipe._HZ], frames, atol=1e-12)
            or np.any(np.abs(np.diff(joints, axis=0)) * hz > rates + 1e-9)):
        raise ValueError("fixture differs from the evaluated trajectory")
    boxes = pipe._duct(seed).boxes
    if len(boxes) != len(_BOXES):
        raise ValueError("unexpected fixture geometry")
    world, camera, pairs, lens_errors, fronts = [], [], [], [], []
    with_camera = list(vertices)
    for q in joints:
        poses = model.link_poses(q)
        bounds = _bounds(vertices, poses, plate)
        world.append(_external(bounds, boxes))
        fronts.append(bounds[:, 1, 0] - pipe._MOUTH)
        # Camera-relative axes avoid a spurious overlap as the wrist rolls.
        local = _bounds(vertices, poses, inverse(poses["camera"]))
        camera.append(_separation(local[:-1], local[-1:]))
        pairs.append(model.pair_clearances(q))
        lenses = transform(plate @ poses["camera"], _LENSES)
        optical = transform(wrist(q), np.array([[0., 0., 0.], [pipe._BASELINE, 0., 0.]]))
        lens_errors.append(np.linalg.norm(lenses - optical, axis=1))
    world, fronts = np.asarray(world), np.asarray(fronts)
    speeds = _speeds(model, vertices, rates)
    relative = _speeds(model, vertices, rates, relative_to="camera")
    external = _minimum(world, times, with_camera, _BOXES, speeds)
    housing = _minimum(np.asarray(camera), times, with_camera[:-1], ["camera"], relative[:-1])
    internal = _minimum(np.asarray(pairs)[:, :, None], times, model.pairs, None,
                        model.pair_lipschitz @ rates)
    links = {}
    for i, name in enumerate(with_camera):
        row = _minimum(world[:, i:i+1], times, [name], _BOXES, speeds[i:i+1])
        row.update(initial_front_past_mouth_m=float(fronts[0, i]),
                   max_front_past_mouth_m=float(fronts[:, i].max()))
        links[name] = row
    return dict(
        fixture="synthetic capped duct, fixed Go2, rigid arm and ZED Mini",
        hz=hz, samples=len(times), duration_s=5., camera_hz=pipe._HZ, seed=seed,
        profile="straight" if straight else "survey",
        bundle=bundle, wrist_digest=wrist.digest, planning_digests=model.artifacts,
        joint_speed_upper_m_rad_s=rates.tolist(), max_lens_fk_error_m=float(np.max(lens_errors)),
        aperture_width_m=2*pipe._SIDE, aperture_height_m=pipe._ROOF-pipe._FLOOR,
        claw_travel_m=.02, external=external, camera_to_arm=housing, planning_pairs=internal,
        links=links, separated=all(r["separated"] for r in (external, housing, internal)),
        limitations=["nominal CAD and analytical trajectory only", "planning pair exclusions retained",
                     "no cable, flex, servo error, base motion, leg collision or physical contact test"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--hz", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--straight", action="store_true", help="use only the 130 mm slide stroke")
    args = parser.parse_args()
    result = check(args.data, hz=args.hz, seed=args.seed, straight=args.straight)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "links"}, allow_nan=False))
    raise SystemExit(0 if result["separated"] else 1)
