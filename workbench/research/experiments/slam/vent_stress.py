"""Inject repeatable, hypothetical sensor faults into a Sim v4 vent recording.

No scene, camera trajectory or true body pose is used. The nominal 63 mm
baseline sets the scale of the disparity perturbation only. These inputs
have no stereo pair or measured baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from elesim_pilot.slam.recording import read_recording, write_recording

from .degrade import PROFILES, _depth, _rays


_SCALE_M = .063
_GROUPS = ("wrist", "lidar", "both")


def _left(frame, profile, rng):
    # A masked claw may be very bright. It must not bleed into neighbouring
    # texture pixels when the image is blurred.
    mask = frame.valid_mask
    sigma = profile.blur_sigma_px
    image = frame.bgr.astype(np.float32)
    image[~mask] = 0.
    color = cv2.GaussianBlur(image, (0, 0), sigma)
    weight = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    color /= np.maximum(weight[..., None], 1e-6)
    color += rng.normal(0., profile.image_sigma_dn, image.shape).astype(np.float32)
    output = np.rint(color).clip(0, 255).astype(np.uint8)
    output[~mask] = 0
    return output


def _sample(frame, group, profile, seed, counts):
    if (frame.lidar is None or frame.lidar_valid is None or frame.mask_model is None
            or frame.right_bgr is not None or frame.up_body is not None
            or (frame.depth_m is not None and frame.bgr is None)
            or (frame.bgr is not None and frame.valid_mask is None)):
        raise ValueError("expected masked v4 laser scans with optional paired wrist RGB-D")
    depth_rng, rgb_rng, laser_rng = (np.random.default_rng([seed, frame.seq, i]) for i in (0, 1, 3))
    updates = {}
    if group in ("both", "lidar"):
        points, keep = _rays(frame, profile, laser_rng, counts)
        if not keep.any():
            raise ValueError(f"all beams missing in scan {frame.seq}")
        updates.update(lidar=points, lidar_valid=frame.lidar_valid[keep],
                       point_time_s=None if frame.point_time_s is None else frame.point_time_s[keep])
    if group in ("both", "wrist") and frame.bgr is not None:
        if frame.depth_m is not None:
            depth = _depth(frame, _SCALE_M, profile, depth_rng, counts)
            depth[~frame.valid_mask] = 0.
            updates["depth_m"] = depth
        updates["bgr"] = _left(frame, profile, rgb_rng)
    result = replace(frame, **updates)
    counts.update(usable_before=int(frame.lidar_valid.sum()), usable_after=int(result.lidar_valid.sum()))
    if frame.bgr is not None:
        counts.update(photos=1)
    if frame.depth_m is not None:
        counts.update(depth_before=int(((frame.depth_m > 0) & frame.valid_mask).sum()),
                      depth_after=int(((result.depth_m > 0) & result.valid_mask).sum()))
    return result


def generate(sensors, output, *, group, profile, seed=1701):
    sensors, output = Path(sensors), Path(output)
    if (output.exists() or output.is_symlink() or output.resolve().is_relative_to(sensors.resolve())
            or any(p.is_symlink() for p in output.parents)):
        raise ValueError("expected a new directory outside the sensor input")
    if group not in _GROUPS or profile not in PROFILES or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid stress parameters")
    meta, frames = read_recording(sensors)
    if meta["boot"].startswith("stress-"):
        raise ValueError("recording already has a stress profile")
    if (meta["schema_version"] != 4 or not meta["source"].startswith("sim_")
            or meta["baseline_m"] is not None or set(meta["channels"])-{"point_time_s"} !=
            {"lidar", "bgr", "depth_m"} or not meta.get("lidar_calibration")):
        raise ValueError("expected a Sim v4 RGB-D inspection recording")
    counts = Counter()
    settings = PROFILES[profile]
    tag = f"stress-{meta['sha256'][:16]}-{group}-{profile}-{seed}"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".stress-") as tmp:
        root = Path(tmp)/"session"
        modified = (_sample(f, group, settings, seed, counts) for f in frames)
        result = write_recording(root/"sensors", modified, boot=tag,
                                 **{k: meta[k] for k in ("source", "T_BL", "calibration",
                                                       "baseline_m", "lidar_calibration")})
        for key in ("count", "channels", "schema_version", "mask_model"):
            if meta[key] != result[key]:
                raise ValueError(f"channel layout changed during degradation: {key}")
        details = dict(group=group, profile=profile, settings=asdict(settings), seed=seed,
                       parent=meta["sha256"], digest=result["sha256"], counts=dict(counts),
                       assumed_disparity_scale_m=_SCALE_M, synthetic=True)
        (root/"stress.json").write_text(json.dumps(details, allow_nan=False, indent=2)+"\n")
        root.rename(output)
    return details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--group", choices=_GROUPS, default="both")
    parser.add_argument("--seed", type=int, default=1701)
    cv2.setNumThreads(1)
    print(json.dumps(generate(**vars(parser.parse_args(argv))), allow_nan=False))


if __name__ == "__main__":
    main()
