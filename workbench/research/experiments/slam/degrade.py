"""Paired hypothetical sensor faults on an existing analytical duct recording.

These are stress inputs, not fitted ZED or Go2 error distributions. Neither
world geometry nor trajectory is available to the perturbation functions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from elesim_pilot.slam.recording import read_recording, write_recording


@dataclass(frozen=True)
class Profile:
    near_m: float
    random_hole_probability: float
    patch_hole_fraction: float
    disparity_sigma_px: float
    depth_outlier_probability: float
    depth_outlier_max_m: float
    blur_sigma_px: float
    image_sigma_dn: float
    right_gain: float
    right_vertical_shift_px: float
    range_sigma_m: float
    range_drop_probability: float
    range_outlier_probability: float
    range_outlier_max_m: float


PROFILES = {
    "mild": Profile(.22, .04, .08, .16, .005, .18, .50, 2., .96, .25, .006, .025, .003, .25),
    "harsh": Profile(.33, .15, .25, .50, .025, .35, 1.15, 5., .84, .80, .018, .09, .02, .45),
}
# Retained rays are an exact subset of harsh, with identical radial errors.
PROFILES["sparse"] = replace(PROFILES["harsh"], range_drop_probability=.70)


def _outliers(rng, shape, probability, maximum):
    selected = rng.random(shape) < probability
    offset = rng.uniform(maximum/2, maximum, shape) * rng.choice([-1., 1.], size=shape)
    return selected, selected * offset


def _depth(frame, baseline, p, rng, counts):
    z = frame.depth_m
    h, w = z.shape
    # Correlated dropouts follow a smooth random field in the image.
    grid = rng.standard_normal((max(2, h//16), max(2, w//16)))
    field = cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)
    patch = field < np.quantile(field, p.patch_hole_fraction)
    sparse = rng.random(z.shape) < p.random_hole_probability
    valid = (z >= p.near_m) & ~sparse & ~patch
    # Perturb disparity before inversion so depth error increases with range.
    fb = frame.K[0, 0] * baseline
    disparity = fb/np.maximum(z, p.near_m) + rng.normal(0., p.disparity_sigma_px, z.shape)
    bad, delta = _outliers(rng, z.shape, p.depth_outlier_probability, p.depth_outlier_max_m)
    measured = fb/np.maximum(disparity, .01) + delta
    valid &= (disparity > 0.) & (measured >= p.near_m)
    counts.update(pixels=z.size, valid_depth=int(valid.sum()),
                  depth_outliers=int((bad & valid).sum()), below_near=int((z < p.near_m).sum()))
    return np.where(valid, measured, 0.).astype(np.float32)


def _image(image, right, p, rng):
    image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), p.blur_sigma_px)
    if right:
        h, w = image.shape[:2]
        shift = np.array([[1., 0., 0.], [0., 1., p.right_vertical_shift_px]])
        image = cv2.warpAffine(image, shift, (w, h), borderMode=cv2.BORDER_REPLICATE)
        image *= p.right_gain
    return np.clip(np.rint(image + rng.normal(0., p.image_sigma_dn, image.shape)),
                   0, 255).astype(np.uint8)


def _rays(frame, p, rng, counts):
    length = np.linalg.norm(frame.lidar.astype(float), axis=1)
    keep = rng.random(length.shape) >= p.range_drop_probability
    bad, delta = _outliers(rng, length.shape, p.range_outlier_probability, p.range_outlier_max_m)
    measured = length + rng.normal(0., p.range_sigma_m, length.shape) + delta
    keep &= (length > 0.) & (measured > 0.)
    # Radial errors preserve the beam direction. Missing returns emit no point.
    points = frame.lidar[keep] * (measured[keep]/length[keep])[:, None]
    counts.update(beams=len(length), returns=int(keep.sum()),
                  range_outliers=int((bad & keep).sum()))
    return points.astype(np.float32), keep


def _perturb(frame, baseline, p, seed, counts):
    # Shared random draws across severity levels. Independent streams keep
    # changes in a camera model from shifting the LiDAR samples.
    if any(v is None for v in (frame.depth_m, frame.right_bgr, frame.lidar, baseline)):
        raise ValueError("expected stereo, depth and LiDAR channels")
    depth_rng, left_rng, right_rng, rng = (
        np.random.default_rng([seed, frame.seq, i]) for i in range(4))
    points, keep = _rays(frame, p, rng, counts)
    return replace(
        frame, lidar=points,
        point_time_s=None if frame.point_time_s is None else frame.point_time_s[keep],
        depth_m=_depth(frame, baseline, p, depth_rng, counts),
        bgr=_image(frame.bgr, False, p, left_rng),
        right_bgr=_image(frame.right_bgr, True, p, right_rng))


def generate(source, output, *, profile, seed=1701):
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("use a new output outside the source fixture")
    if profile not in PROFILES or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid degradation parameters")
    settings = PROFILES[profile]
    metadata, frames = read_recording(source/"sensors")
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".sensor-noise-") as temporary:
        stage = Path(temporary)/"fixture"
        modified = (_perturb(f, metadata["baseline_m"], settings, seed, counts) for f in frames)
        result = write_recording(
            stage/"sensors", modified, source=metadata["source"],
            boot=f"degraded-{metadata['sha256'][:16]}-{profile}-{seed}",
            calibration=metadata["calibration"], baseline_m=metadata["baseline_m"],
            T_BL=metadata["T_BL"])
        # Copy evaluator inputs only after the sensor stream is committed.
        evaluation = source/"evaluation"
        params = json.loads((evaluation/"parameters.json").read_text())
        if (params.get("case") != "pipe" or params.get("sensors") != metadata["sha256"]
                or "degradation" in params):
            raise ValueError("expected a matching undegraded pipe reference")
        (stage/"evaluation").mkdir()
        for name in ("truth.npz", "inspection.npz"):
            shutil.copyfile(evaluation/name, stage/"evaluation"/name)
        details = dict(profile=profile, seed=seed, original_sensors=metadata["sha256"],
                       settings=asdict(settings), counts=dict(counts),
                       patch_field="bilinear Gaussian grid at 16 px pitch, per view",
                       outliers="signed uniform magnitude from half maximum to maximum",
                       unchanged="arm encoders, clocks, nominal calibration, trajectory and geometry")
        params.update(sensors=result["sha256"], degradation=details,
                      profile="hypothetical sensor degradation, no hardware fit, static Go2, no robot occlusion")
        (stage/"evaluation"/"parameters.json").write_text(
            json.dumps(params, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    return params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--seed", type=int, default=1701)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(generate(**vars(args))["degradation"]))
