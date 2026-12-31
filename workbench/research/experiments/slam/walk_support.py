"""Compare matched-length stationary and moving LiDAR maps from one Sim walk.

Only the recording goes to the estimator. The stationary control repeats
the first complete scan including its original self mask at each capture.
No observations from the moving scene are appended to the control.
"""
from collections import Counter
from dataclasses import replace
import argparse
import json
from pathlib import Path

import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording, write_recording
from elesim_pilot.slam.replay import replay
from .degrade import PROFILES, _rays
from .vent_live_pair import _laser


def paired_frames(frames, *, moving, sparse, counts, seed):
    first = None
    for raw in frames:
        if raw.point_time_s is not None or raw.lidar is None or raw.lidar_valid is None:
            raise ValueError("expected simultaneous masked Sim scans")
        frame = _laser(raw)
        if first is None:
            first = frame
        if not moving:
            frame = replace(frame, lidar=first.lidar, lidar_valid=first.lidar_valid)
        if sparse:
            rng = np.random.default_rng([seed, frame.seq, 3])
            hits, keep = _rays(frame, PROFILES["sparse"], rng, counts)
            frame = replace(frame, lidar=hits, lidar_valid=frame.lidar_valid[keep])
        counts.update(frames=1, valid=int(frame.lidar_valid.sum()))
        yield frame


def run(source, output, *, moving, sparse, data=Path("payload/data"), seed=1701):
    meta, frames = read_recording(source)
    if (not meta["source"].startswith("sim_") or meta["schema_version"] != 4
            or "lidar" not in meta["channels"] or output.resolve().is_relative_to(source.resolve())):
        raise ValueError("expected a Sim recording and separate destination")
    mount = np.eye(4)
    mount[:3, 3] = (.315, 0., .087)
    wrist = Wrist(data/"models/arm/default.json", data/"calibration/cameras/zed_mini.hand_eye.json", mount)
    if meta["calibration"] != wrist.digest:
        raise ValueError("calibration mismatch")
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    options = {k: meta[k] for k in ("source", "calibration", "T_BL", "lidar_calibration")}
    stream = paired_frames(frames, moving=moving, sparse=sparse, counts=counts, seed=seed)
    derived = write_recording(output/"sensors", stream, baseline_m=None,
                              boot=f"walk-{meta['sha256'][:16]}-{int(moving)}-{int(sparse)}-{seed}", **options)
    if derived["count"] != meta["count"] or derived["channels"] != ["lidar"]:
        raise ValueError("unexpected derived recording")
    info = dict(parent=meta["sha256"], digest=derived["sha256"], moving=moving, sparse=sparse,
                counts=counts, seed=seed, synthetic=True)
    (output/"inputs.json").write_text(json.dumps(info, indent=2))
    report = replay(output/"sensors", output/"map", wrist, "lidar", min_scans=3, icp_points=3072,
                    refine_lidar=True, check_rays=True)
    print(info, report["tracked"], report["points"], report["ray_consistency"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, moving=args.moving, sparse=args.sparse)
