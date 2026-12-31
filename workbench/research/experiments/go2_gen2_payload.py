"""Compose one virtual load on a pristine ZED Mini URDF, entirely in memory.

All vectors and tensors use SI units in their named link frame. The published
H circle is a static anchor only. A caller must also supply a path certificate.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET
import csv
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_virtual_payload_geometry import claw_midpoint, geo, hug_mount

MODEL = geo.POLICY.parents[1] / "models/assemblies/zed-mini/robot.physics.urdf"
CENTERS = Path(__file__).resolve().parents[2] / "evidence/curated/planning/go2_virtual_payload_centers.csv"
CENTERS_SHA = "38af614e2bb3c94850d5a23a870a49c549f8dffcb6e9f6bdf88b03c0a8d64f99"
TENSOR = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _xyz(tag, key):
    a = np.array(tag.get(key, "0 0 0").split(), dtype=float)
    _require(a.shape == (3,) and np.isfinite(a).all(), key)
    return a


def _pose(tag):
    origin = tag.find("origin")
    if origin is None:
        return np.eye(3), np.zeros(3)
    return Rotation.from_euler("xyz", _xyz(origin, "rpy")).as_matrix(), _xyz(origin, "xyz")


def _parallel(v):
    return np.dot(v, v) * np.eye(3) - np.outer(v, v)


@dataclass(frozen=True)
class Inertial:
    mass: float
    center: np.ndarray
    inertia: np.ndarray

    def in_frame(self, rotation, position):
        return Inertial(self.mass, rotation @ self.center + position,
                        rotation @ self.inertia @ rotation.T)

    def report(self):
        return dict(mass_kg=self.mass, center_m=self.center.tolist(), inertia_kg_m2=self.inertia.tolist())


def _read(tag):
    rotation, center = _pose(tag)
    tensor = np.zeros((3, 3))
    tensor[np.triu_indices(3)] = [float(tag.find("inertia").get(k)) for k in TENSOR]
    tensor = tensor + np.triu(tensor, 1).T
    return Inertial(float(tag.find("mass").get("value")), center, rotation @ tensor @ rotation.T)


def _merge(original, load):
    mass = original.mass + load.mass
    center = (original.mass * original.center + load.mass * load.center) / mass
    inertia = sum(item.inertia + item.mass * _parallel(item.center - center)
                  for item in (original, load))
    eig = np.linalg.eigvalsh(inertia)
    _require(eig[0] > 0 and eig[0] + eig[1] >= eig[2], "nonphysical inertia")
    return Inertial(mass, center, inertia)


def _aggregate(root, start, fixed_only):
    """Independent check via second moments about the chosen origin at zero joint angles."""
    poses = {start: (np.eye(3), np.zeros(3))}
    mass, first, second = 0., np.zeros(3), np.zeros((3, 3))
    stack = [start]
    while stack:
        name = stack.pop()
        rotation, position = poses[name]
        tag = root.find(f"./link[@name='{name}']/inertial")
        if tag is not None:
            item = _read(tag).in_frame(rotation, position)
            mass += item.mass
            first += item.mass * item.center
            second += item.inertia + item.mass * _parallel(item.center)
        for joint in root.findall("joint"):
            if joint.find("parent").get("link") != name or (fixed_only and joint.get("type") != "fixed"):
                continue
            child = joint.find("child").get("link")
            r, p = _pose(joint)
            poses[child] = rotation @ r, position + rotation @ p
            stack.append(child)
    center = first / mass
    return Inertial(mass, center, second - mass * _parallel(center)), poses["gripper_base"]


def _hug(joints, approval, path_sha256, height_m):
    """Validate a precomputed full-path 3D audit bound to one public anchor."""
    _require(isinstance(approval, dict) and isinstance(path_sha256, str)
             and len(path_sha256) == 64 and all(c in "0123456789abcdef" for c in path_sha256)
             and approval.get("path_sha256") == path_sha256, "missing or stale H path certificate")
    _require(approval.get("model_sha256") == geo.MANIFEST["required_physics"]["model_sha256"]
             and approval.get("height_m") == height_m and (.1 <= height_m <= .3 or height_m == 1.1),
             "H model or height mismatch")
    _require(approval.get("continuous_3d_pass") is True and approval.get("preparation_pass") is True,
             "H continuous path and preparation checks required")
    n = approval.get("path_samples")
    _require(type(n) is int and n > 0, "H sample count")
    errors = np.asarray(approval.get("contact_errors_mm"), dtype=float)
    clear = np.asarray(approval.get("clearance_margin_mm"), dtype=float)
    _require(errors.shape == (n, 2) and np.isfinite(errors).all() and np.max(abs(errors)) <= 2
             and clear.shape == (n,) and np.isfinite(clear).all() and np.all(clear > 0),
             "H missing samples, contact error or clearance violation")
    raw = CENTERS.read_bytes()
    _require(sha256(raw).hexdigest() == CENTERS_SHA, "anchor table mismatch")
    rows = list(csv.DictReader(raw.decode().splitlines()))
    index = approval.get("anchor_index")
    _require(type(index) is int and 0 <= index < len(rows), "H anchor index")
    row = rows[index]
    d = int(row["diameter_mm"])
    _require(approval.get("diameter_mm") == d and row["forward_match"] == row["inverse_match"] == "True",
             "H anchor mismatch")
    q = [float(row[k]) for k in ("q3_deg", "q4_deg")]
    xy = [float(row[k]) for k in ("solver_x_mm", "solver_y_mm")]
    _require(approval.get("q_deg") == q and approval.get("xy_mm") == xy, "H branch mismatch")
    mount = hug_mount(joints, q, xy)
    saved = [float(row[f"gripper_{k}_mm"]) for k in "xyz"]
    _require(np.allclose(mount, saved, atol=5.1e-6, rtol=0), "H FK mismatch")
    return mount / 1000., d / 2000.


def compose_urdf(mode, mass_kg, *, approval=None, path_sha256=None, height_m=.2,
                 offset_m=(0., 0., 0.), matched_sphere=False, model=MODEL):
    """Return (robot_xml_bytes, manifest). No files or simulation state are modified.

    matched_sphere is the H side of the controlled same-central-inertia G/H pair.
    H cylinder axis is gripper Y (the bending plane is XZ). offset_m is a
    gripper-frame displacement of the object's COM from the approved grasp.
    """
    model = Path(model)
    raw = model.read_bytes()
    source = sha256(raw).hexdigest()
    _require(source == geo.MANIFEST["required_physics"]["model_sha256"], "expected unmodified ZED Mini")
    _require(type(mass_kg) in (float, int) and np.isfinite(mass_kg) and
             ((mode == "0" and mass_kg == 0) or (mode == "G" and 0 < mass_kg <= 1)
              or (mode == "H" and 0 < mass_kg <= 3)), "invalid payload mode or mass")
    _require(type(matched_sphere) is bool and (not matched_sphere or mode == "H" and mass_kg <= 1),
             "matched H control requires a valid G mass")
    offset = np.asarray(offset_m, dtype=float)
    _require(offset.shape == (3,) and np.isfinite(offset).all(), "invalid offset")
    root = ET.fromstring(raw)
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}
    tag = root.find("./link[@name='gripper_base']/inertial")
    original = _read(tag)
    if mode == "H":
        mount, radius = _hug(joints, approval, path_sha256, height_m)
        _require(abs(offset[1]) <= min(.1 * height_m, .05) and
                 np.linalg.norm(offset[[0, 2]]) <= .1 * radius, "H eccentricity")
        axial = mass_kg * radius**2 / 2
        radial = mass_kg * (3 * radius**2 + height_m**2) / 12
        tensor = np.diag([radial, axial, radial])
    else:
        _require(approval is None and path_sha256 is None, "unexpected H certificate")
        mount = claw_midpoint(joints, model.parent / "assets") / 1000.
        _require(np.allclose(mount, [.02092, 0, -.073], atol=1e-8, rtol=0), "G frame mismatch")
        _require(0 <= offset[0] <= .03 and np.max(abs(offset[1:])) <= .005
                 and (mode == "G" or not offset.any()), "G eccentricity")
    if mode != "H" or matched_sphere:
        tensor = np.eye(3) * (2 * mass_kg * .02**2 / 5)
    load = Inertial(mass_kg, mount + offset, tensor)
    if mode != "0":
        combined = _merge(original, load)
        tag.find("mass").set("value", str(combined.mass))
        tag.find("origin").set("xyz", " ".join(map(str, combined.center)))
        tag.find("origin").set("rpy", "0 0 0")
        for key, value in zip(TENSOR, combined.inertia[np.triu_indices(3)], strict=True):
            tag.find("inertia").set(key, str(value))
        result = ET.tostring(root)
    else:
        result = raw
    report = dict(mode=mode, source_sha256=source, model_sha256=sha256(result).hexdigest(),
                  contact_m=mount.tolist() if mode != "0" else None, payload=load.report(),
                  matched_sphere=matched_sphere, path_sha256=path_sha256)
    if mode == "H":
        report.update(approval_sha256=sha256(json.dumps(approval, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                      anchor_index=approval["anchor_index"], diameter_mm=approval["diameter_mm"], height_m=height_m)
    before, after = ET.fromstring(raw), ET.fromstring(result)
    report["gripper_base"] = _read(after.find("./link[@name='gripper_base']/inertial")).report()
    for key, parent, fixed in (("node9_fixed", "node9", True), ("zero_pose", "base", False)):
        old, pose = _aggregate(before, parent, fixed)
        actual, _ = _aggregate(after, parent, fixed)
        expected = _merge(old, load.in_frame(*pose))
        _require(abs(actual.mass - expected.mass) < 1e-10
                 and np.allclose(actual.center, expected.center, atol=1e-11, rtol=0)
                 and np.allclose(actual.inertia, expected.inertia, atol=1e-11, rtol=0), key)
        report[key] = actual.report()
    return result, report
