"""Replay one Sim vent session with and without the recorded wrist channels.

Both sides share the original LiDAR self-mask decisions. The blind replay
receives no wrist photos, depth, joint measurements or arm history. Placement is
the operator's fixed-base display setting and is used only during export.
"""
import argparse
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import Observation, read_recording, write_recording
from elesim_pilot.slam.reconstruct import BodyPhoto, reconstruct
from elesim_pilot.slam.replay import replay
from elesim_protocol.scene_artifact import regular_file

from .vent_ablation import without_wrist


_ICP = 3072
_BASE = {"estimate.npz": ("seq", "bodies", "uncorrected_bodies", "points"),
         "rays.npz": ("origins", "timestamps")}


def _laser(frame):
    if frame.lidar is None or frame.up_body is not None:
        raise ValueError("expected a Sim scan without an independent attitude channel")
    if frame.mask_model is None:
        return without_wrist(frame)
    # Live v4 packets retain all raw rows, including self returns. Dropping
    # the validity flags or compressing the rows would change ICP sampling.
    return Observation(frame.seq, frame.stamp, lidar=frame.lidar, lidar_stamp=frame.lidar_stamp,
                       point_time_s=frame.point_time_s, deskewed=frame.deskewed,
                       capture_clock=frame.capture_clock, mask_model=frame.mask_model,
                       lidar_valid=frame.lidar_valid)


def _split(sensors, meta, frames, target):
    options = {k: meta[k] for k in ("source", "boot", "calibration", "T_BL")}
    stripped = write_recording(target, map(_laser, frames), baseline_m=None,
                               lidar_calibration=meta.get("lidar_calibration"), **options)
    check, scans = read_recording(target)
    source, original = read_recording(sensors)
    if (meta != source or check != stripped or check["count"] != meta["count"]
            or set(check["channels"]) != set(meta["channels"]) - {"bgr", "depth_m"}):
        raise ValueError("inconsistent LiDAR split")
    photos = depth = 0
    for raw, scan in zip(original, scans, strict=True):
        expected = _laser(raw)
        for field in fields(Observation):
            a, b = getattr(expected, field.name), getattr(scan, field.name)
            if not (np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b):
                raise ValueError(f"blind observation differs at scan {raw.seq}: {field.name}")
        photos += raw.bgr is not None
        depth += raw.depth_m is not None
    return check, photos, depth


def _compare(original, candidate, *, photos):
    """Require identical body trajectory and every integrated ray witness."""
    checked = []
    for archive, keys in _BASE.items():
        with np.load(original/archive, allow_pickle=False) as a, np.load(
                candidate/archive, allow_pickle=False) as b:
            if archive == "estimate.npz":
                if photos:
                    if ("camera_seq" in a) != ("camera_seq" in b):
                        raise ValueError("camera coverage changed during replay")
                    keys += ("cameras", "camera_seq") if "camera_seq" in a else ("cameras",)
                elif b["cameras"].shape != (0, 4, 4) or b["camera_seq"].size:
                    raise ValueError("camera data in blind map")
            for key in keys:
                before, after = a[key], b[key]
                if before.dtype != after.dtype or not np.array_equal(before, after):
                    raise ValueError(f"{candidate.name} replay changed {archive} {key}")
                checked.append(key)
    return checked


def _front_photo(trial, meta, root):
    """The mount stays stationary, so one decoded frame covers the full sweep."""
    def load(name):
        return json.loads(regular_file(trial/name, 32 << 20))

    info, media = load("summary.json"), load("media.json")
    fixture = info["fixture"]
    if (not info["fixed"] or not info["vent"] or fixture.get("front_fov_y_deg") != 75.
            or fixture["observer"] != [.34, 0., .33] or fixture["look_at"] != [1.34, 0., .33]
            or any(media[k] != meta[k] for k in ("source", "boot"))):
        raise ValueError("expected matching fixed Go2 front camera session")
    with np.load(root/"map/estimate.npz", allow_pickle=False) as poses:
        if not np.allclose(poses["bodies"], np.eye(4), atol=1e-5):
            raise ValueError("moving base requires exposure-time alignment")
        seq = int(poses["seq"][0])
    stamp = next(row["t"] for row in load("publications.json") if row["seq"] == seq and row["ok"])
    row = min(media["captures"]["observer"], key=lambda r: abs(r["t"]-stamp))
    path = Path(row["file"])
    if abs(row["t"]-stamp) > .15 or path.parent != Path("views") or not path.name.startswith("observer-"):
        raise ValueError("missing nearby front frame")
    image = cv2.imdecode(np.frombuffer(regular_file(trial/path, 4 << 20), np.uint8), cv2.IMREAD_COLOR)
    if image is None or list(image.shape[1::-1]) != media["sizes"]["observer"]:
        raise ValueError("invalid front image")
    h, w = image.shape[:2]
    f = h / (2 * np.tan(np.deg2rad(fixture["front_fov_y_deg"] / 2)))
    K = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]])
    mount = np.array([[0, 0, 1, .34], [-1, 0, 0, 0], [0, -1, 0, .01], [0, 0, 0, 1.]])
    valid = np.ones((h, w), bool)
    # Conservative silhouette of the extended arm and gripper for this fixed vent pose.
    contour = np.array([[260, 0], [380, 0], [379, 132], [285, 132]])
    cv2.fillConvexPoly(valid.view(np.uint8), np.rint(contour * [w/640, h/360]).astype(np.int32), 0)
    return BodyPhoto(seq, image, K, mount, valid)


def _scene(sensors, root, surface_voxel, *, inspection, body_photo=None, proposal=None, wrist_gaps=False):
    placement = np.eye(4)
    placement[2, 3] = .32
    retry = {}
    if proposal is not None:
        patches = proposal["patches"]["retry"]
        retry = dict(min_patch_area=patches["min_area_m2"], expected_inputs=proposal["input_sha256"],
                     expected_patches=patches)
    report = reconstruct(sensors, root/"map", root/"environment", world_from_map=placement,
                         alignment="operator-xyz-yaw-unverified", surface_voxel=surface_voxel,
                         hold_out=0, inspection="rgbd" if inspection else None,
                         optional_inspection=inspection, wrist_gaps=wrist_gaps, body_photo=body_photo, **retry)
    collision = root/"environment/bundle/collision/environment.obj"
    return dict(scene=f"{root.name}/environment/bundle/scene.json",
                collision_sha256=sha256(collision.read_bytes()).hexdigest(),
                **{k: report[k] for k in ("sensor_digest", "revision", "faces", "observed_faces",
                                          "surface_area_m2", "observed_area_m2", "baked_seq")}), report


def run(session: Path, output: Path, data=Path("payload/data"), surface_voxel=.10, go2_front=False):
    """Create fresh full/ and blind/ replays. Never reuse the captured estimate as a prior."""
    return _run(session, output, data, surface_voxel, None, go2_front=go2_front)


def stress_pair(session: Path, output: Path, data=Path("payload/data"), *, min_scans=1, surface_voxel=.065,
                refine_lidar=False):
    """Compare two fresh offline replays. The modified sensors have no live estimate."""
    if type(min_scans) is not int or not 1 <= min_scans <= 100:
        raise ValueError("invalid required support")
    return _run(session, output, data, surface_voxel, min_scans, refine_lidar)


def _run(session, output, data, surface_voxel, stress_support, refine_lidar=False, go2_front=False):
    if not np.isfinite(surface_voxel) or surface_voxel <= 0:
        raise ValueError("expected a positive finite surface voxel in metres")
    if output.resolve().is_relative_to(session.resolve()):
        raise ValueError("output must be outside the captured session")
    sensors, original = session/"sensors", session/"map"
    meta, frames = read_recording(sensors)
    stress = None
    if stress_support is None:
        capture = json.loads(regular_file(original/"report.json", 4 << 20))
    else:
        stress = json.loads(regular_file(session/"stress.json", 32 << 10))
        if (stress.get("synthetic") is not True or meta["schema_version"] != 4
                or meta["sha256"] != stress["digest"] or stress["parent"] == stress["digest"]
                or not meta["source"].startswith("sim_")):
            raise ValueError("expected a matching hypothetical Sim recording")
        capture = dict(mode="lidar", sensor_digest=meta["sha256"], frames=meta["count"],
                       icp_points=_ICP, voxel_m=.04, min_scans=stress_support)
    if (capture["mode"] != "lidar" or capture["sensor_digest"] != meta["sha256"]
            or capture["frames"] != meta["count"] or capture.get("icp_points") != _ICP
            or set(meta["channels"]) - {"point_time_s"} != {"lidar", "bgr", "depth_m"}):
        raise ValueError("expected a matching 3072-point LiDAR capture with wrist RGB-D")
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", plate)
    if wrist.digest != meta["calibration"]:
        raise ValueError("recorded wrist calibration differs from supplied data")
    output.mkdir(parents=True, exist_ok=False)
    full, blind = output/"full", output/"blind"
    stripped, photos, depth = _split(sensors, meta, frames, blind/"sensors")
    comparisons = {}
    for root, recording, manifest in ((full, sensors, meta), (blind, blind/"sensors", stripped)):
        report = replay(recording, root/"map", wrist, "lidar", icp_points=_ICP,
                        voxel=capture["voxel_m"], min_scans=capture["min_scans"], refine_lidar=refine_lidar)
        if stress is not None and root == full:
            capture.update(tracked=report["tracked"], points=report["points"])
        if (report["sensor_digest"] != manifest["sha256"] or any(
                report[key] != capture[key] for key in ("icp_points", "frames", "tracked", "points"))):
            raise ValueError(f"{root.name} replay differs from live capture")
        if stress is None:
            comparisons[root.name] = _compare(original, root/"map", photos=root == full)
        elif root == blind:
            comparisons["blind"] = _compare(full/"map", blind/"map", photos=False)

    photo = _front_photo(session.parent, meta, blind) if go2_front else None
    paired, full_report = _scene(sensors, full, surface_voxel, inspection=True, body_photo=photo)
    bare, _ = _scene(blind/"sensors", blind, surface_voxel, inspection=False, body_photo=photo)
    layer = full_report["inspection"]
    if (layer["collision"] or bool(bare["observed_faces"]) != go2_front or bare["baked_seq"]
            or paired["faces"] != bare["faces"]
            or paired["collision_sha256"] != bare["collision_sha256"]):
        raise ValueError("blind texture or unexpected change to base geometry")
    summary = dict(original=meta["sha256"], scans=meta["count"], tracked=capture["tracked"],
                   photos=photos, depth_frames=depth, icp_points=_ICP, mask_model=meta.get("mask_model"),
                   map_voxel_m=capture["voxel_m"], min_scans=capture["min_scans"],
                   surface_voxel_m=surface_voxel, world_from_map=full_report["world_from_map"],
                   alignment=full_report["alignment"],
                   full=paired, blind=bare, inspection=layer)
    if photo is not None:
        summary["body_photo"] = photo.metadata()
    if stress is not None:
        summary.update(stress=stress, refine_lidar=refine_lidar, identical_to_offline_full=comparisons)
    else:
        summary["identical_to_live"] = comparisons
    (output/"comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go2-front", action="store_true")
    parser.add_argument("--refine-lidar", action="store_true", help="only for stress replays")
    parser.add_argument("--stress-support", type=int, help="offline stress replay only, minimum distinct scans")
    parser.add_argument("--session", type=Path, required=True, help="captured slam-* directory")
    parser.add_argument("--output", type=Path, required=True, help="new paired replay directory")
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    parser.add_argument("--surface-voxel", type=float, default=.10,
                        help="base mesh voxel in metres, independent of ICP and map integration")
    cv2.setNumThreads(1)
    args = vars(parser.parse_args(argv))
    support = args.pop("stress_support")
    if support is None:
        if args.pop("refine_lidar"):
            parser.error("live replay uses the captured odometry parameters")
        result = run(**args)
    else:
        if args.pop("go2_front"):
            parser.error("front camera requires a live session")
        result = stress_pair(**args, min_scans=support)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
