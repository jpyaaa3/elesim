"""Replay simultaneous body-frame velocity commands through the original CTS export."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

import go2_flat_ab as ab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actor', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    assert sha256(args.actor.read_bytes()).hexdigest() == ab.FILES['cts'][1]
    actor = torch.jit.load(str(args.actor), map_location='cpu').eval()
    plant = ab.build_scene()
    args.out.mkdir(parents=True, exist_ok=True)
    commands = [(vx, vy, 0.) for vx in (.8, -.8) for vy in (.35, -.35)]
    commands += [(.8, 0., 0.), (-.8, 0., 0.), (0., .35, 0.), (0., -.35, 0.)]
    traces = []
    rows = []
    for vx, vy, wz in commands:
        ab.reset_case(*plant, ab.POSES['home'])
        trace = np.asarray(ab.replay(*plant[:3], actor, 'cts', 0,
                                     velocity_command=(vx, vy, wz)))
        np.testing.assert_allclose(trace[100:400, 13:16], np.tile((vx, vy, wz), (300, 1)))
        traces.append(trace)
        quat = Rotation.from_quat(trace[:, [4, 5, 6, 3]])
        yaw = np.unwrap(quat.as_euler('xyz')[:, 2])
        start_axes = Rotation.from_euler('z', -yaw[100])
        delta = start_axes.apply(trace[400, :3] - trace[100, :3])
        mean = trace[150:400, 7:9].mean(axis=0)
        rows.append(dict(vx=vx, vy=vy, body_vx=mean[0], body_vy=mean[1],
                         dx_m=delta[0], dy_m=delta[1],
                         direction_deg=np.degrees(np.arctan2(delta[1], delta[0])),
                         max_yaw_deg=np.degrees(abs(yaw[100:401]-yaw[100]).max()),
                         min_height_m=trace[100:, 2].min(),
                         max_tilt_deg=np.degrees(np.arccos(np.clip(
                             quat[100:].as_matrix()[:, 2, 2], -1., 1.))).max()))
        print(rows[-1], flush=True)
    with (args.out/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.out/'trace.npz', trace=traces, commands=commands, dt=.02)


if __name__ == '__main__':
    main()
