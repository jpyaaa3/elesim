"""Replay one LiDAR development case with the selected Pilot on PYTHONPATH.

Run each variant in a fresh process. Verify the hashes before comparing costs.
Only Tracker.push is timed. Disk reads, channel selection and graph finalization
are excluded. CPU time covers all threads of the process in the sampled spans.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import cv2
import numpy as np

from elesim_pilot.slam import odometry
from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import save_result, select
from elesim_pilot.slam.tracker import Tracker
from .perturb_rooms import PLATE


def fingerprint(output, report):
    """Include map cells, ray origins, both trajectories, failures and loop decisions."""
    digest = sha256(json.dumps(report, sort_keys=True, allow_nan=False).encode())
    for name in ("estimate.npz", "rays.npz"):
        with np.load(output / name, allow_pickle=False) as archive:
            for key in sorted(archive.files):
                if key == "timings_s":
                    continue
                a = archive[key]
                digest.update(json.dumps([name, key, a.dtype.str, a.shape]).encode())
                digest.update(a.tobytes())
    return digest.hexdigest()


def measure(source, output, points, data):
    wrist = Wrist(data / "models/arm/default.json",
                  data / "calibration/cameras/zed_mini.hand_eye.json", PLATE)
    metadata, frames = read_recording(source)
    tracker = Tracker(wrist, metadata, "lidar", icp_points=points)
    cpu, wall = [], []
    for frame in frames:
        view = select(frame, "lidar")
        start, before = perf_counter(), process_time()
        tracker.push(view)
        cpu.append(process_time()-before)
        wall.append(perf_counter()-start)
    if len(cpu) != metadata["count"] or len(cpu) != len(tracker.seq) + len(tracker.failures):
        raise ValueError("incomplete accounting")
    report = save_result(tracker, source, output, metadata)
    result = dict(odometry=sha256(Path(odometry.__file__).read_bytes()).hexdigest(),
                  input=metadata["sha256"], result=fingerprint(output, report),
                  points=points, received=len(cpu), tracked=report["tracked"],
                  loops=len(report["accepted_loops"]), cpu_s=sum(cpu), wall_s=sum(wall),
                  push_ms=np.percentile(np.array(wall)*1000, [50,95,100]).tolist(),
                  frame_wall_s=wall, frame_cpu_s=cpu)
    (output / "timing.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--icp-points", type=int, default=3072)
    parser.add_argument("--data", type=Path, default=Path("payload/data"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    row = measure(args.sensors, args.output, args.icp_points, args.data)
    print(args.output, row["result"][:12], row["cpu_s"], row["push_ms"])


if __name__ == "__main__":
    main()
