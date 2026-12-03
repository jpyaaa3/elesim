"""Compare a speed sweep to the archived CTS trace and summarize path and braking."""
import argparse
import csv
from pathlib import Path

import numpy as np


def summarize(t, speed):
    commands = np.zeros((650, 3))
    commands[100:400, 0] = speed
    np.testing.assert_array_equal(t[:, 13:16], commands)
    w, x, y, z = t[:, 3:7].T
    yaw = np.unwrap(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    yaw0 = yaw[100]
    travel = t[100:401, :2] - t[100, :2]
    lateral = travel @ [-np.sin(yaw0), np.cos(yaw0)]
    tilt = np.rad2deg(np.arccos(np.clip(1-2*(x*x+y*y), -1., 1.)))
    stop = np.linalg.norm(t[400:551, :2]-t[400, :2], axis=1)
    return dict(vx_m_s=t[150:400, 7].mean(), travel_m=travel[-1] @ [np.cos(yaw0),np.sin(yaw0)],
                max_lateral_mm=1000*abs(lateral).max(), end_yaw_deg=np.rad2deg(yaw[400]-yaw0),
                max_stop_3s_mm=1000*stop.max(), residual_steady_mm_s=1000*np.linalg.norm(
                    t[550:650, 7:9], axis=1).mean(), max_tilt_deg=tilt.max(), min_height_m=t[:, 2].min(),
                fall_indicator=bool(np.any((tilt >= 60) | (t[:, 2] < .15))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('baseline', type=Path)
    args = parser.parse_args()
    rows = []
    for pose in ('home', 'capture'):
        with np.load(args.run/'out'/f'{pose}.npz') as result:
            t, speeds = result['trace'], result['speeds']
            assert t.shape == (650, 4, 28) and np.isfinite(t).all() and np.isclose(result['dt'], .02)
            np.testing.assert_array_equal(speeds, [.5, .75, 1., 1.25])
        with np.load(args.baseline/f'cts-{pose}.npz') as old:
            diff = abs(t[:, 0]-old['trace'][:, 4]).max()
            print(f'{pose} 0.5 m/s baseline max abs diff: {diff:.8g}')
        for case, speed in enumerate(speeds):
            rows.append(dict(pose=pose, command_m_s=speed, **summarize(t[:, case], speed)))
    with (args.run/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
