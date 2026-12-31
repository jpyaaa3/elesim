"""Straight, synthetic wrist survey through ROS 2, Pilot capture and scene export.

Independent loopback ROS contexts, no motion commands. The publisher is paced
by receiver progress, so this is a consistency probe and not a rate benchmark.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np

from elesim_pilot.slam.geometry import Wrist
from elesim_pilot.slam.laser import LidarSource
from elesim_pilot.slam.recording import read_recording
from elesim_pilot.slam.reconstruct import reconstruct
from elesim_pilot.slam.session import Route, SlamSession
from elesim_protocol import (
    DdsEncodedRgbdPublisher, DdsRuntimeSettings, RgbdFrame, RgbdIntrinsics, encoded_frame_from_rgbd,
)
from elesim_protocol.environment_artifact import EnvironmentArtifact, FILES
from elesim_protocol.lidar import DdsLidarPublisher, LidarScan
from workbench.research.experiments.slam.pipe import generate
from workbench.tests.system.smoke_slam_lidar import (
    _CAMERA_ID, _LASER_ID, _LOOPBACK, _PLATE, _verify_depth_blocked, _wait,
)


def _feed(session, reader, writer, camera, meta, frames):
    paced = []
    for index, f in enumerate(frames, 1):
        if f.seq != index - 1 or f.stamp != f.lidar_stamp or np.any(f.q[1:] != 0):
            raise ValueError("expected synchronized, straight-arm synthetic frames")
        if index > 1:
            time.sleep(max(0., paced[-1] + .25 - time.monotonic()))
        paced.append(time.monotonic())
        stamp = time.time()
        scan = LidarScan(reader.source, reader.boot, index, stamp, _LASER_ID,
                         np.asarray(meta['T_BL']), f.lidar, raw_time_s=stamp,
                         clock_kind='sim', uncertainty_s=0., deskewed=True)
        K = f.K
        intrinsics = RgbdIntrinsics(K[0, 0], K[1, 1], K[0, 2], K[1, 2], *f.bgr.shape[1::-1])
        photo = RgbdFrame(f.bgr, f.depth_m, 1., intrinsics, seq=index, ts=stamp, arm_q=tuple(map(float, f.q)))
        wire = encoded_frame_from_rgbd(photo, source_id=reader.source, source_boot_id=reader.boot,
                                       calibration_id=_CAMERA_ID)
        _wait(session, reader, lambda _: reader.diagnostics["last_image_seq"] == index,
              publish=lambda: camera.publish(wire), timeout=12.)
        state = _wait(session, reader, lambda s: s["frames"] >= index,
                      publish=lambda: reader.diagnostics["accepted"] >= index or writer.publish(scan))
        if (state["phase"] != "tracking" or state["inspection_frames"] != index
                or state["rgb_frames"] != index or state["camera_pose"] is None):
            raise AssertionError(f"missing pose, image or depth at {index}")
    session.finish()
    final = _wait(session, reader, lambda s: s['phase'] == 'ready', timeout=30.)
    if final['frames'] != meta['count'] or final['mode'] != 'lidar':
        raise AssertionError("incomplete body tracking")
    return np.diff(paced).tolist()


def _check_export(root, directory, state, minimum):
    manifest = root / state['scene_reference']
    env = EnvironmentArtifact.load(manifest)
    if (env.inspection_file is None or state['inspection_faces'] <= 0
            or env.revision != state['scene_revision']):
        raise AssertionError(f"missing wrist surface: {state.get('inspection_reason')}")
    transform = np.eye(4)
    transform[2, 3] = .32
    dst = directory / ('base-filtered' if minimum else 'base')
    reconstruct(directory/'sensors', directory/'map', dst, world_from_map=transform,
                alignment='operator-xyz-yaw-unverified', hold_out=0, min_patch_area=minimum)
    base = json.loads((dst/'bundle/scene.json').read_text())
    augmented = json.loads(manifest.read_text())
    if any(augmented["files"][k] != base["files"][k] for k in FILES):
        raise AssertionError("wrist layer changed primary assets")
    return dict(manifest=state['scene_reference'], revision=env.revision, primary_files_identical=True,
                patches=state['collision_patches'], omitted_area_m2=state['omitted_patch_area_m2'],
                inspection=json.loads((manifest.parents[1]/'report.json').read_text())['inspection'])


def probe(root, data, domain, compare_filtered):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    generate(root/'fixture', data, straight=True)
    meta, frames = read_recording(root/'fixture/sensors')
    wrist = Wrist(data/'models/arm/default.json', data/'calibration/cameras/zed_mini.hand_eye.json', _PLATE)
    if meta['calibration'] != wrist.digest:
        raise ValueError("different wrist calibration")
    vendor = root/'cyclonedds.xml'
    vendor.write_text(_LOOPBACK)
    system = 'duct_' + uuid4().hex[:12]
    source, boot = 'sim_' + system, uuid4().hex
    settings = DdsRuntimeSettings(system_id=system, domain_id=domain, vendor_config=str(vendor))
    topic = f"/{system}/sim/rgbd"
    reader = LidarSource(topic, settings, source, boot, role='sim', wrist_digest=wrist.digest, inspection=True)
    with (
        closing(DdsLidarPublisher(settings=settings, endpoint_id=source, boot_id=boot)) as writer,
        closing(DdsEncodedRgbdPublisher(topic, settings=settings, endpoint_id=source, boot_id=boot)) as camera,
        closing(SlamSession(root, wrist)) as session,
    ):
        route = Route(source, boot, 'sim', ('lidar', 'rgbd', 'lidar_inspection'),
                      {'lidar_inspection': reader}.__getitem__)
        session.bind(route)
        session.start('lidar_inspection')
        intervals = _feed(session, reader, writer, camera, meta, frames)
        directory, = root.glob('slam-*')
        control = _verify_depth_blocked(directory, wrist)
        placement = (0., 0., .32, 0.)
        session.export(*placement)
        state = _wait(session, reader, lambda s: s['phase'] == 'exported', timeout=180.)
        outputs = [_check_export(root, directory, state, 0.)]
        if compare_filtered and state['patch_retry']:
            minimum = state['patch_retry']['min_area_m2']
            session.export(*placement, state['scene_revision'])
            state = _wait(session, reader, lambda s: s['phase'] == 'exported', timeout=180.)
            outputs.append(_check_export(root, directory, state, minimum))
    return dict(frames=state['frames'], diagnostics=reader.diagnostics, intervals_s=intervals,
                fixture=meta['sha256'], depth_blocked_digest=control, exports=outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--data', type=Path, default=Path('payload/data'))
    parser.add_argument('--domain', type=int, default=183)
    parser.add_argument('--compare-filtered', action='store_true')
    args = parser.parse_args()
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    cv2.setNumThreads(1)
    report = probe(**vars(args))
    (args.root/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report['exports'], allow_nan=False))
