"""One sensor-only batch cell. Does not import fixtures, labels or scoring."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter, process_time

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.reconstruct import reconstruct
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.replay import save_result
from elesim_pilot.slam.tracker import Tracker


MODES = {"fixed": "rgbd", "rgbd": "rgbd", "stereo": "stereo",
         "6000": "lidar", "3072": "lidar", "1536": "lidar"}
RANGE = {"rgbd": "depth_m", "stereo": "right_bgr", "lidar": "lidar"}
LIDAR_VOXELS = (.02, .04)


class _Comparison(Tracker):
    # The baseline map is reintegrated from the same stored measurements.
    # No new associations are made between these two reconstructions.
    raw = False

    def optimized(self):
        return np.stack(self.poses) if self.raw else super().optimized()


def _constraints(tracker):
    candidates = {(e.i,e.j): e.delta for e in tracker.edges if e.loop}
    recovered = {e["seq"] for e in tracker.recoveries}
    return [dict(seq=[tracker.seq[i], tracker.seq[j]], delta=candidates[i,j].tolist(),
                 recovery=tracker.seq[j] in recovered) for i,j in tracker.accepted_loops]


def _check(meta, variant):
    sensor = MODES[variant]
    if (set(meta["channels"]) != {"bgr", "up_body", RANGE[sensor]}
            or (meta["baseline_m"] is not None) != (sensor == "stereo")
            or (meta["T_BL"] is not None) != (sensor == "lidar")):
        raise ValueError("sensor projection contains unexpected channels or calibration")


def run(sensors, output, variant, *, bake=False, raw=False, lidar_voxel_m=.04,
        refine_wrist=False, refine_lidar=False):
    if refine_wrist and variant not in ("rgbd", "stereo"):
        raise ValueError("wrist refinement requires a moving-camera visual variant")
    if refine_lidar:
        # The matrix checks the layout and sensor digests. The isolated cell
        # can check the practice path without opening any evaluation labels.
        path = Path(sensors).absolute()
        if (MODES[variant] != "lidar" or path.name != "lidar" or path.parent.parent.name != "practice"
                or any(p.is_symlink() for p in (path, *path.parents))):
            raise ValueError("LiDAR refinement requires a practice LiDAR recording")
    if lidar_voxel_m not in LIDAR_VOXELS or (MODES[variant] != "lidar" and lidar_voxel_m != .04):
        raise ValueError("only LiDAR permits an alternate final map voxel")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=False)
    data = Path("payload/data")
    base = np.eye(4)
    base[:3,3] = (.315, 0., .087)
    wrist = Wrist(data/"models/arm/default.json",
                  data/"calibration/cameras/zed_mini.hand_eye.json", base)
    meta, stream = read_recording(sensors)
    _check(meta, variant)
    tracker = _Comparison(wrist, meta, "fixed" if variant=="fixed" else MODES[variant],
                          icp_points=int(variant) if variant.isdecimal() else 6000)
    row = dict(variant=variant, sensor_digest=meta["sha256"], count=meta["count"],
               channels=meta["channels"], voxel_m=lidar_voxel_m, exports={}, errors={})
    if refine_wrist:
        row["refine_wrist"] = True
    if refine_lidar:
        row["refine_lidar"] = True
    t0, c0 = perf_counter(), process_time()
    wall, rgb = [], sha256()
    for i, frame in enumerate(stream):
        if i != frame.seq:
            raise ValueError("noncontiguous sequence")
        rgb.update(frame.bgr)
        rgb.update(frame.q.tobytes())
        rgb.update(frame.up_body.tobytes())
        rgb.update(frame.K.tobytes())
        rgb.update(np.float64(frame.stamp).tobytes())
        start = perf_counter()
        tracker.push(frame)
        wall.append((perf_counter()-start)*1000)
    if sorted(list(tracker.seq)+[i for i,_ in tracker.failures]) != list(range(meta["count"])):
        raise ValueError("unaccounted observations")
    row.update(shared_sha256=rgb.hexdigest(), push_ms=wall, cpu_through_tracking_s=process_time()-c0,
               tracked=len(tracker.seq), failures=tracker.failures, accepted=list(tracker.seq))
    if not tracker.seq:
        row["errors"]["graph"] = "no tracked observations"
    else:
        phases = ("graph", "raw") if raw else ("graph",)
        # LiDAR refinement adds constraints in place. Capture the raw control
        # first so it shares exactly the same tracking pass and no diagnostics.
        if refine_lidar and raw:
            phases = ("raw", "graph")
        for phase in phases:
            tracker.raw = phase=="raw"
            if tracker.raw:
                tracker.accepted_loops = []
            target = output / phase
            try:
                candidate = tracker
                if refine_wrist and not tracker.raw:
                    from elesim_pilot.slam.wrist_refinement import refine_wrist as refine
                    candidate = refine(tracker, sensors, meta["sha256"])
                if refine_lidar and not tracker.raw:
                    from elesim_pilot.slam.lidar_refinement import refine_lidar as refine_graph
                    refine_graph(tracker, sensors, meta)
                save_result(candidate, sensors, target, meta, voxel=lidar_voxel_m)
                if not tracker.raw:
                    row["constraints"] = _constraints(candidate)
                    row["recoveries"] = candidate.recoveries
                if bake:
                    info = reconstruct(sensors, target, output/(phase+"-scene"),
                                       world_from_map=np.eye(4), alignment="configured-identity",
                                       surface_voxel=.1, hold_out=0)
                    row["exports"][phase] = {k:info[k] for k in (
                        "revision","observed_area_m2","surface_area_m2","patches","baked_seq")}
            except (ValueError, RuntimeError, np.linalg.LinAlgError, cv2.error) as error:
                row["errors"][phase] = str(error)
    row.update(total_s=perf_counter()-t0, cpu_s=process_time()-c0,
               peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    (output/"cell.json").write_text(json.dumps(row, allow_nan=False, indent=2)+"\n")
    print(variant, row["tracked"], row["count"], row["errors"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sensors", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("variant", choices=MODES)
    parser.add_argument("--bake", action="store_true")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--refine-wrist", action="store_true")
    parser.add_argument("--refine-lidar", action="store_true",
                        help="add LiDAR graph constraints on practice recordings only")
    parser.add_argument("--lidar-voxel-m", type=float, choices=LIDAR_VOXELS, default=.04,
                        help="LiDAR final integration width in metres, independent of ICP and meshing")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
