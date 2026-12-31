"""Render a measured, uninterrupted Go2 carry trial at its recorded 25 Hz.

The held cylinder or sphere represents the inertia added to
gripper_base. No physics, control inputs or controller decisions are rerun.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from . import go2_compound_movie as movie
from .go2_gen2_surface import _trace, exposure
from .go2_robust_acceptance_registry import digest, require
from ..experiments import go2_gen2_phase_roles as phase


mesh = movie.mesh


def _pulse_proof(case, expected, review, report):
    """Match the ordinary run to both the force readback and follow-up assessment."""
    actor, name = case["gen2_screen"], case["name"]
    profile = case["gen2_impacts"]
    recipe = report["recipe"]
    require(name.endswith("-plain") and profile["trace_substeps"] is False
            and profile["events"] == [recipe["event"]], "Different impact trial")
    original = {k: v for k, v in case.items() if k not in (
        "boot", "robust", "gen2_screen", "gen2_impacts", "gen2_replay")}
    original["name"] = name[len(actor)+1:-len("-plain")]
    key = phase._source(original)
    checked = review.with_name("comparison.json").read_bytes()
    follow = json.loads(checked)["actors"][actor]
    row = report["actors"][actor]
    delivery = follow["delivery"]
    require(key in phase.BATCHES["wq"] and row["normal"] == expected
            and row["reference"] == recipe["references"][actor] and row["trace"] != expected
            and delivery["passed"] and delivery["complete_impulse"] and delivery["observed_recovery"]
            and all(delivery[k] == v for k, v in row["delivery"].items())
            and delivery["start"] == recipe["event"]["start"]
            and delivery["target_impulse_ns"] == recipe["event"]["impulse_ns"]
            and follow["issued_during_transfer"] and follow["four_axes_followed"]
            and follow["issues"] == [] and follow["stop"] == row["stop"]
            and row["stop"]["strict"]["ok"] and row["stop"]["functional"]["ok"],
            "Missing verified impact, movement or Stand recovery")
    return dict(review_sha256=sha256(review.read_bytes()).hexdigest(),
                comparison_sha256=sha256(checked).hexdigest(), reference_sha256=row["reference"],
                trace_sha256=row["trace"], impact=delivery, braking_overlap="gen2_brake_sweep" in original)


def _grip_proof(case, data, expected, review):
    """Bind the film to the independent replay without opening server paths."""
    require(review is not None, "Gripper motion needs the scored phase review")
    raw = review.read_bytes()
    report = json.loads(raw)
    actor, name = case["gen2_screen"], case["name"]
    require(actor in phase.WEIGHTS and name.startswith(actor+"-")
            and case["robust"]["sha256"] == phase.WEIGHTS[actor] and case["boot"] is True,
            "Unexpected gripper actor")
    if "gen2_impacts" in case:
        return _pulse_proof(case, expected, review, report)
    original = {k: v for k, v in case.items() if k not in ("boot", "robust", "gen2_screen")}
    original["name"] = name[len(actor)+1:]
    key = phase._source(original)
    require(key in phase.BATCHES[report["batch"]] and report["plan_hash"] == str(data["plan_hash"])
            and name in report["records"] and name in report["replay"], "Different gripper plan")
    row, replay = report["records"][name], report["replay"][name]
    require(row["evidence_sha256"] == digest({k: v for k, v in row.items() if k != "evidence_sha256"})
            and row["name"] == name and row["public_sha256"] == phase.ROWS[key]
            and row["weight"] == phase.WEIGHTS[actor] and row["actor"] == replay["actor"] == actor
            and row["sha256"] == replay["sha256"] == expected and replay["complete"]
            and not replay["protected"] and not replay["fault"]
            and replay["physical_ticks"] == case["n"]+case["tail"]
            and row["walking"]["success"] and row["motion"]["motion_verified"],
            "Expected a successful gripper trial with verified motion and replay")
    return dict(review_sha256=sha256(raw).hexdigest(), evidence_sha256=row["evidence_sha256"],
                braking_overlap=row["motion"]["braking_overlap"])


def _grip_info(case, data, expected, review):
    proof = _grip_proof(case, data, expected, review)
    payload = case["gen2_carry"]["expected"]["payload"]
    radius = .020
    np.testing.assert_allclose(payload["inertia_kg_m2"],
                               np.eye(3)*(2*payload["mass_kg"]*radius**2/5), atol=1.e-10)
    trace = _trace(data, case)
    loaded = trace.material[trace.loaded]
    require(loaded.size and (not trace.boundary or
            (trace.side[trace.loaded].any() and (~trace.side[trace.loaded]).any())),
            "Missing loaded contact on a planned surface")
    if trace.boundary:
        proof["surface"] = case["gen2_surface"]
    return dict(**proof, render="recorded_link_poses_with_virtual_inertial_sphere",
                sphere_radius_m=radius, loaded_material_range=[float(loaded.min()), float(loaded.max())])


def _wrap_surface(case, data, expected, review):
    """Show the material boundary only after loaded feet actually reached it."""
    spec = case.get("gen2_surface")
    if not spec:
        return {}
    if spec["before"] == spec["after"]:
        material = data["gen2_material"] if "gen2_material" in data else data["mu"]
        np.testing.assert_allclose(material, spec["before"], atol=1.e-6)
        return {}
    require(review is not None, "Missing variable-friction wrap review")
    raw = review.read_bytes()
    report = json.loads(raw)
    row = report["records"][case["name"]]
    ground = exposure(data, case)
    require(report["plan_hash"] == str(data["plan_hash"]) and row["sha256"] == expected
            and row["success"] and row["load"]["bounded"] and row["stop"]["strict"]["ok"]
            and ground["reached"] and ground["complete"] and digest(ground) == digest(row["ground"]),
            "Different wrap review, material exposure or Stand")
    return dict(surface=spec, review_sha256=sha256(raw).hexdigest(),
                loaded_material_range=sorted([spec["before"], spec["after"]]))


def read_clip(source, expected, model, *, review=None):
    if sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Recording differs from the scored trial")
    names = movie.model_links(model)
    with np.load(source, allow_pickle=False) as data:
        case = json.loads(str(data["case"]))
        rows, links = data["rows"], data["links"].tolist()
        carry = case["gen2_carry"]["expected"]
        payload = carry["payload"]
        n = case["n"]
        if (carry["source_sha256"] != movie.PHYSICS_HASH or carry["mode"] not in ("H", "G")
                or carry["matched_sphere"] or case["path"] != "D2"
                or case.get("ablate") or case["robust"]["sha256"] != str(data["rl_checkpoint"])
                or not case["film"] or str(data["fault"]) or case["name"] != source.stem
                or len(rows) != n+case["tail"]+1 or not np.isfinite(rows).all()
                or not np.array_equal(rows[:, 0], np.arange(len(rows)))
                or not rows[-100:, 9].all() or rows[n:, 56:].any()):
            raise ValueError("Expected a complete filmed carried-object D2 stop")
        sampled = rows[::4]
        order = [links.index(name) for name in names]
        pos = data["pos"][:, order].astype(float)
        quats = data["quat"][:, order]
        if pos.shape != (len(sampled), len(names), 3) or not np.isfinite(pos).all():
            raise ValueError("Incomplete recorded link poses")
        np.testing.assert_allclose(np.linalg.norm(quats, axis=2), 1., atol=1e-5)
        rot = Rotation.from_quat(quats[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
        rot = rot.reshape(*pos.shape, 3)
        base = names.index("base")
        np.testing.assert_allclose(pos[:, base], sampled[:, 1:4], rtol=0, atol=1.e-6)
        for j, leg in enumerate(("FL", "FR", "RL", "RR")):
            i = names.index(leg+"_foot")
            center = pos[:, i]+rot[:, i]@[-.002, 0, 0]
            np.testing.assert_allclose(center, sampled[:, 44+3*j:47+3*j], atol=2e-6, rtol=0)
        mass = payload["mass_kg"]
        mu = data["gen2_material"] if "gen2_material" in data else data["mu"]
        if carry["mode"] == "G":
            shape = _grip_info(case, data, expected, review)
        else:
            radius, height = carry["diameter_mm"]/2000., carry["height_m"]
            radial = mass*(3*radius**2+height**2)/12
            np.testing.assert_allclose(payload["inertia_kg_m2"],
                                       np.diag([radial, mass*radius**2/2, radial]), atol=1e-10)
            shape = dict(render="recorded_link_poses_with_virtual_inertial_cylinder",
                         cylinder_height_m=height, cylinder_radius_m=radius,
                         **_wrap_surface(case, data, expected, review))
        summary = dict(trial=source.stem, source_sha256=expected, policy=case["gen2_screen"],
                       actor=str(data["rl_checkpoint"]), model=movie.PHYSICS_HASH,
                       **shape,
                       fps=25, frames=len(pos), ticks=len(rows)-1, release=n,
                       command=rows[0, 56:].tolist(), held_kg=mass, center_m=payload["center_m"],
                       material_range=[float(mu.min()), float(mu.max())],
                       rail_range_mm=float(np.ptp(data["arm_measured"][:, 0])*1000),
                       peak_tilt_deg=float(abs(rows[:, 4:6]).max()),
                       peak_moving_deg=float(abs(rows[:n, 4:6]).max()),
                       stand_ticks=int(np.logical_and.accumulate(rows[::-1, 9]).sum()))
        # Only the camera track is smoothed. Never filter the link poses.
        target = gaussian_filter1d(pos[:, base]+.131*rot[:, base, :, 0], 3., axis=0, mode="nearest")
        return names, pos, rot, target, summary


def cylinder(gl, names, info):
    origin = np.eye(4)
    origin[:3, 3] = info["center_m"]
    radius, half = info["cylinder_radius_m"], info["cylinder_height_m"]/2
    gl.glNormal3f.argtypes = [mesh.ct.c_float]*3
    sides = [(np.cos(t), np.sin(t)) for t in np.linspace(0, 2*np.pi, 81)]
    ident = gl.glGenLists(1)
    gl.glNewList(ident, 0x1300)
    gl.glBegin(8)
    for x, z in sides:
        gl.glNormal3f(x, 0., z)
        for y in (-half, half):
            gl.glVertex3f(radius*x, y, radius*z)
    gl.glEnd()
    for sign in (-1, 1):
        gl.glBegin(6)
        gl.glNormal3f(0., sign, 0.)
        gl.glVertex3f(0., sign*half, 0.)
        for x, z in sides:
            gl.glVertex3f(radius*x, sign*half, radius*z)
        gl.glEnd()
    gl.glEndList()
    return names.index("gripper_base"), ident, origin, (.96, .49, .14)


def sphere(gl, names, info):
    origin = np.eye(4)
    origin[:3, 3] = info["center_m"]
    radius = info["sphere_radius_m"]
    gl.glNormal3f.argtypes = [mesh.ct.c_float]*3
    ident = gl.glGenLists(1)
    gl.glNewList(ident, 0x1300)
    latitudes = np.linspace(-np.pi/2, np.pi/2, 25)
    for low, high in zip(latitudes, latitudes[1:]):
        gl.glBegin(8)
        for angle in np.linspace(0, 2*np.pi, 49):
            for lat in (high, low):
                x, y, z = np.cos(angle)*np.cos(lat), np.sin(angle)*np.cos(lat), np.sin(lat)
                gl.glNormal3f(x, y, z)
                gl.glVertex3f(radius*x, radius*y, radius*z)
        gl.glEnd()
    gl.glEndList()
    return names.index("gripper_base"), ident, origin, (.96, .49, .14)


def _low_friction_patch(surface, turn):
    """Show the low-friction half-plane in the same world frame as the feet."""
    if not surface or surface["before"] == surface["after"]:
        return None
    normal = turn[:2, :2] @ np.asarray(surface["normal"], dtype=float)
    origin = normal * (surface["offset_m"] / (normal @ normal))
    normal /= np.linalg.norm(normal)
    if surface["after"] > surface["before"]:
        normal = -normal
    tangent = np.array([-normal[1], normal[0]])
    return np.array([origin + x*normal + y*tangent
                     for x, y in [(0, -30), (30, -30), (30, 30), (0, 30)]])


def _grip_frame(model, objects, pos, rot, target, radius, zoom):
    """Fit one fixed frustum to every recorded pose, including the raised gripper."""
    eye = 1.24*np.array([.76, -1.20, .49])
    back = eye/np.linalg.norm(eye)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    view = np.stack((right, np.cross(back, right), -back))
    center = target.copy()
    center[:, 2] = .36
    shapes = []
    for item in ElementTree.parse(model/"robot.urdf").findall("link/visual/geometry/mesh"):
        vertices = mesh.mesh(model/item.get("filename"))[0]
        shapes.append(list(product(*zip(vertices.min(0), vertices.max(0)))))
    shapes.append(list(product([-radius, radius], repeat=3)))
    bounds = []
    for (i, _, origin, _), corners in zip(objects, shapes, strict=True):
        local = np.asarray(corners) @ origin[:3, :3].T + origin[:3, 3]
        world = local @ rot[:, i].transpose(0, 2, 1) + pos[:, i, None, :]
        camera = (world - center[:, None, :] - eye) @ view.T
        require((camera[..., 2] > .06).all(), "Geometry crosses the near plane")
        bounds.append(.06*camera[..., :2]/camera[..., 2:])
    points = np.concatenate(bounds, axis=1)
    vertical = points[..., 1]
    half = max(np.ptp(vertical)/2, np.abs(points[..., 0]).max()*mesh.H/mesh.W)
    return half*1.12/min(1., zoom), (vertical.min()+vertical.max())/2


def render(source, expected, model, out, *, review=None, preview=False, azimuth=133., zoom=1.06):
    names, pos, rot, target, info = read_clip(source, expected, model, review=review)
    out.parent.mkdir(parents=True, exist_ok=True)
    # A fixed change of world basis also rotates the camera's horizontal angle.
    turn = Rotation.from_euler("z", np.arctan2(-1.2, .76)-np.deg2rad(azimuth)).as_matrix()
    floor_patch = _low_friction_patch(info.get("surface"), turn)
    pos, rot, target = pos@turn.T, turn@rot, target@turn.T
    mesh.W, mesh.H = (768, 432) if preview else (1920, 1080)
    gl = mesh.gl_context()
    objects = mesh.geometry(gl, model/"robot.urdf", names)
    objects = [(i, j, m, (.49, .51, .53) if names[i].startswith("node")
                or names[i] in ("plate", "housing", "wedge") else rgb) for i, j, m, rgb in objects]
    objects.append(sphere(gl, names, info) if "sphere_radius_m" in info else cylinder(gl, names, info))
    half = .06*np.tan(np.deg2rad(17))/zoom
    offset = -.19*half
    if "sphere_radius_m" in info:
        half, offset = _grip_frame(model, objects, pos, rot, target, info["sphere_radius_m"], zoom)
        info["frustum"] = dict(half_height=float(half), vertical_offset=float(offset))
    gl.glMatrixMode(0x1701)
    gl.glLoadIdentity()
    wide = half*mesh.W/mesh.H
    gl.glFrustum(-wide, wide, offset-half, offset+half, .06, 50.)
    gl.glMatrixMode(0x1700)
    gl.glLightModelfv(0x0B53, (mesh.ct.c_float*4)(.43, .44, .46, 1.))
    gl.glLightfv(0x4000, 0x1201, (mesh.ct.c_float*4)(.82, .81, .79, 1.))

    def frame(i):
        return mesh.render(gl, objects, pos[i], rot[i], target[i], floor_patch=floor_patch)

    if preview:
        indices = np.linspace(0, info["release"]//4+10, 5, dtype=int).tolist()+[-1]
        images = [cv2.resize(frame(i), (448, 252), interpolation=cv2.INTER_AREA) for i in indices]
        if not cv2.imwrite(str(out.with_suffix(".jpg")), np.vstack([np.hstack(images[:3]), np.hstack(images[3:])])):
            raise OSError("Could not write preview")
        return
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{mesh.W}x{mesh.H}", "-r", "25", "-i", "-", "-an", "-vf", "scale=1280:720:flags=lanczos",
           "-c:v", "libx264", "-threads", "4", "-preset", "veryfast", "-crf", "16",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i in range(len(pos)):
            process.stdin.write(frame(i).tobytes())
    if process.returncode:
        raise RuntimeError("Video encoding failed")
    info.update(azimuth=azimuth, zoom=zoom, video_sha256=sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info))


if __name__ == "__main__":
    args = ArgumentParser(description=__doc__)
    args.add_argument("source", type=Path)
    args.add_argument("expected")
    args.add_argument("model", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--review", type=Path, help="Gripper/wrap review or impact response.json with comparison.json")
    args.add_argument("--azimuth", type=float, default=133.)
    args.add_argument("--zoom", type=float, default=1.06)
    args.add_argument("--preview", action="store_true")
    render(**vars(args.parse_args()))
