"""Compare identical two-posture flat-ground command replays from Genesis."""
import argparse
import csv
from pathlib import Path

import numpy as np

CASES = 'crawl_forward crawl_back forward back walk crawl_left crawl_right left right pivot_left pivot_right idle transition'.split()


def measure(trace, case):
    stop = 500 if case == 'transition' else 400
    motion = trace[100:stop]
    velocity = motion[:, [7, 8, 12]]
    command = motion[:, 13:16]
    err = velocity - command
    p = trace[stop:stop + 150, :2] - trace[stop, :2]
    q = trace[:, 3:7]
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2*(q[:, 1]**2 + q[:, 2]**2), -1, 1)))
    steady = trace[150:400, [7, 8, 12]].mean(axis=0)
    return dict(vx=steady[0], vy=steady[1], wz=steady[2],
                planar_error_mm_s=np.linalg.norm(err[:, :2], axis=1).mean()*1000,
                yaw_error_rad_s=np.abs(err[:, 2]).mean(),
                stop_mm=np.linalg.norm(p, axis=1).max()*1000,
                max_tilt_deg=tilt.max(), min_z_m=trace[:, 2].min())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('experiment', type=Path)
    args = parser.parse_args()
    rows = []
    for posture in ('home', 'capture'):
        ref = np.load(args.baseline / f'mpc-{posture}.npz')['trace']
        for method in ('mpc', 'existing', 'nvidia', 'cts'):
            directory = args.baseline if method == 'mpc' else args.experiment
            trace = np.load(directory / f'{method}-{posture}.npz')['trace']
            assert trace.shape == ref.shape == (650, 13, 28) and np.isfinite(trace).all()
            np.testing.assert_array_equal(trace[:, :, 13:16], ref[:, :, 13:16])
            np.testing.assert_allclose(trace[0], ref[0], atol=1e-5, rtol=0)
            for i, case in enumerate(CASES):
                rows.append(dict(policy=method, posture=posture, case=case, **measure(trace[:, i], case)))
    with (args.experiment / 'comparison.csv').open('w') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
