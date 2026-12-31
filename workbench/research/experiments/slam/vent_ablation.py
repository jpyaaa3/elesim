"""Rebuild the straight vent with all wrist channels disconnected.

Both maps must use the very same laser packets. The full recording is read
only for the split, to verify the body solution and to check provenance.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording, write_recording
from elesim_pilot.slam.reconstruct import reconstruct
from elesim_pilot.slam.replay import replay


def without_wrist(frame):
    if frame.lidar is None or frame.mask_model:
        raise ValueError("requires the synthetic pre-masked raw LiDAR fixture")
    return replace(frame, q=None, K=None, right_K=None, bgr=None, right_bgr=None, depth_m=None,
                   image_seq=None, image_stamp=None, valid_mask=None, right_valid_mask=None,
                   joint_samples=None)


def run(session, output, data=Path("payload/data")):
    meta, frames = read_recording(session/"sensors")
    if (not meta["source"].startswith("sim_duct_") or meta["count"] != 21
            or set(meta["channels"]) != {"bgr", "depth_m", "lidar"}):
        raise ValueError("expected the paired 21-frame synthetic vent demonstration")
    full = json.loads((session/"environment/report.json").read_text())
    if full["sensor_digest"] != meta["sha256"] or full["mode"] != "lidar":
        raise ValueError("recording differs from paired map")
    plate = np.eye(4)
    plate[:3, 3] = (.315, 0., .087)
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", plate)
    if wrist.digest != meta["calibration"]:
        raise ValueError("different calibration")
    output.mkdir(parents=True, exist_ok=False)
    sensors, result = output/"sensors", output/"map"
    stripped = write_recording(sensors, (without_wrist(f) for f in frames), baseline_m=None,
                               **{k: meta[k] for k in ("source", "boot", "calibration",
                                                      "T_BL", "lidar_calibration")})
    check, scans = read_recording(sensors)
    if set(check["channels"]) != {"lidar"} or check["sha256"] != stripped["sha256"]:
        raise AssertionError("unexpected data in blind recording")
    for frame, raw in zip(scans, read_recording(session/"sensors")[1], strict=True):
        if frame.q is not None or frame.seq != raw.seq or frame.stamp != raw.stamp:
            raise AssertionError("unexpected arm or scan data")
        np.testing.assert_array_equal(frame.lidar, raw.lidar)
    replay(sensors, result, wrist, "lidar")
    checked = []
    for name, keys in (("estimate.npz", ("bodies", "points", "seq")),
                       ("rays.npz", ("origins", "timestamps"))):
        with np.load(session/"map"/name, allow_pickle=False) as primary, np.load(
                result/name, allow_pickle=False) as second:
            for key in keys:
                np.testing.assert_array_equal(primary[key], second[key])
                checked.append(key)
    scene = reconstruct(sensors, result, output/"environment", world_from_map=np.asarray(full["world_from_map"]),
                        alignment=full["alignment"], surface_voxel=full["surface_voxel_m"])
    if scene["observed_faces"] or scene["baked_seq"] or scene["faces"] != full["faces"]:
        raise AssertionError("unexpected textured surface or changed geometry")
    summary = dict(original=meta["sha256"], blind=check["sha256"], scans=check["count"],
                   identical=checked, revision=scene["revision"], augmented=full["revision"],
                   faces=scene["faces"], inspection=full["inspection"])
    (output/"comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    print(run(**vars(parser.parse_args())))
