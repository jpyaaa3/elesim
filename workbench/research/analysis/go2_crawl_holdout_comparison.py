"""Compare prior and refined 25 mm/s trials at matched pose, heading and duration."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_cases(directory, motion, selection):
    stem = directory / f'verify-{motion}'
    with stem.with_suffix('.csv').open() as source:
        rows = list(csv.DictReader(source))
    def condition(r):
        gain=float(r['lead_gain_per_m'])
        if gain==selection.get(r['pose']+'_gain'):
            gain=selection['gain']
        return r['pose'],float(r['yaw']),gain
    keys = [condition(r) for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError(f'Duplicate evaluation condition in {stem}')
    return {key: (lane, row) for lane, (key, row) in enumerate(zip(keys, rows))}


def compare(previous, candidate, frozen_home, frozen_capture=False,frozen_zero=False):
    prior_selection = json.loads((previous / 'selection.json').read_text())
    selection = json.loads((candidate / 'selection.json').read_text())
    gain = selection['gain']
    assert gain == prior_selection['gain']
    durations = sorted(map(int, selection['independent_passes']))
    cases = []
    for motion in durations:
        current = read_cases(candidate, motion, selection)
        shared = str(motion) in prior_selection['independent_passes']
        ref = read_cases(previous, motion, prior_selection) if shared else {}
        if shared:
            assert ref.keys() == current.keys()
            with np.load(previous / f'verify-{motion}.npz') as old, np.load(candidate / f'verify-{motion}.npz') as new:
                keys=list(current)
                old_lanes=np.array([ref[k][0] for k in keys])
                new_lanes=np.array([current[k][0] for k in keys])
                for field in ('cases','headings'):
                    np.testing.assert_array_equal(old[field][old_lanes],new[field][new_lanes])
                np.testing.assert_array_equal(old['state'][0,old_lanes],new['state'][0,new_lanes])
                same_params=(old['params'][old_lanes]==new['params'][new_lanes]).all(axis=1)
                mask=np.array([(frozen_home and k[0]=='home') or (frozen_capture and k[0]=='capture')
                               for k in keys])
                # A zero-gain control bypasses both onset and amplitude scaling.
                mask |= (np.array([k[2]==0 for k in keys]) & same_params
                         & (old['lead_gain_per_m'][old_lanes]==0) & (new['lead_gain_per_m'][new_lanes]==0)
                         & frozen_zero)
                if mask.any():
                    a,b=old_lanes[mask],new_lanes[mask]
                    np.testing.assert_array_equal(old['lead_gain_per_m'][a],new['lead_gain_per_m'][b])
                    for field in ('state','feet','loads'):
                        np.testing.assert_array_equal(old[field][:,a],new[field][:,b])
        for key, (_, row) in current.items():
            if key[2] == gain:
                cases.append(dict(ticks=motion, pose=key[0], yaw=key[1],
                                  previous=ref[key][1]['qualified']=='True' if shared else None,
                                  candidate=row['qualified']=='True', distance_mm=float(row['total_mm']),
                                  stop_mm=float(row['stop_mm'])))
        batch = [r for r in cases if r['ticks']==motion]
        assert len(batch)==selection['unique_cases_per_duration']
        assert sum(r['candidate'] for r in batch)==selection['independent_passes'][str(motion)]
    return cases


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('previous','candidate','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--frozen-home',action='store_true')
    parser.add_argument('--frozen-capture',action='store_true')
    parser.add_argument('--frozen-zero',action='store_true',help='Require unchanged zero-gain controls with matching gait parameters')
    args=parser.parse_args()
    rows=compare(args.previous,args.candidate,args.frozen_home,args.frozen_capture,args.frozen_zero)
    with args.output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
