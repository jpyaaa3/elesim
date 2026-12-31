"""Loaded-landing reconstruction and feedback ablations against measured poses.

Batch playback lacks the full startup, safety, knee and motor-audit channels.
These metrics are diagnostics and cannot produce a pass or adoption decision.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..experiments.go2_compound_regression import JOINT, _slip, _stand_start, _turns
from .go2_repair_home_cost import longest


def metrics(rows, heading, phase, ref):
    yaw = np.rad2deg(np.unwrap(np.deg2rad(rows[:, 6]))-heading)
    yaw -= 360*round(yaw[0]/360)
    net, mean = _turns(yaw, phase)
    axis = np.array([np.cos(heading), np.sin(heading)])
    travel = (rows[-1, 1:3]-rows[0, 1:3])@axis
    desired = .48*rows[0, 14:16]@axis
    stand = _stand_start(rows, ref)
    lost = (rows[:, 10:14] < 1.).all(1)
    return dict(air_ms=10*int(lost.sum()), longest_air_ms=10*longest(lost),
                max_tilt_deg=abs(rows[:, 4:6]).max(),
                geometry_stand_s=None if stand is None else .01*stand,
                peak_net_deg=net, peak_mean_deg=mean, end_yaw_deg=yaw[-1],
                slip_mm=1000*_slip(rows), travel_m=travel, distance_error_mm=1000*(travel-desired))


def score(path):
    with np.load(path, allow_pickle=False) as z:
        if len(z["cases"]) != 8 or z["snapshots"].shape != (8,221,59):
            raise ValueError("need full brake snapshots for 8 lanes")
        for key, start, rows, goal in zip(z["cases"], z["begins"], z["snapshots"], z["targets"], strict=True):
            single = path.parent/f'home1-pin-{key}.npz'
            with np.load(single, allow_pickle=False) as original:
                case = json.loads(str(original['case']))
                ref = {name:original["r_ref_"+name] for name in ("body","feet","joints","rpy")}
                n = case['n']
                heading = float(original["r_heading"])
                measured = original["rows"][n:]
                targets = original["write"][n:, 7:][:, JOINT]
                np.testing.assert_array_equal(measured[:start], rows[:start])
                np.testing.assert_allclose(rows[start, 10:56], measured[start, 10:56], atol=1e-4, rtol=0.)
                np.testing.assert_allclose(rows[start, 1:7], measured[start, 1:7], atol=1e-4, rtol=0.)
                delta = rows[start:]-measured[start:]
                yield dict(run=path.stem, key=key, handover_s=start*.01,
                           entry_target_delta_rad=abs(goal[start]-targets[start]).max(),
                           first_load_delta_n=abs(delta[1, 10:14]).max(),
                           peak_position_delta_mm=1000*np.linalg.norm(delta[:, 1:3], axis=1).max(),
                           peak_yaw_delta_deg=abs(delta[:, 6]).max(),
                           **{"single_"+k:v for k,v in metrics(measured, heading, case["phase"], ref).items()},
                           **metrics(rows, heading, case["phase"], ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    files = [path for stem in ('parity', 'support-', 'receive-', 'offset-')
             for path in sorted(args.root.glob(f'home-{stem}*.npz'))]
    records = [row for path in files for row in score(path)]
    if not records:
        raise FileNotFoundError('no parity results')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        print(r['run'],r['key'], 'first delta',round(r['entry_target_delta_rad'],6),
              'position delta',round(r['peak_position_delta_mm'],3),
              'air',r['longest_air_ms'],'slip',round(r['slip_mm'],3),
              'yaw',round(r['peak_net_deg'],3),'geometry',r['geometry_stand_s'])


if __name__ == '__main__':
    main()
