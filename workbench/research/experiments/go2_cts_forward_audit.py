"""Evaluate the 1 m/s specialist from the integrated idle state under varied initial headings."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent
from go2_cts_pilot_scores import analyze
from go2_cts_rollout import Plant, collect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initial', type=Path)
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    plant = Plant(3, physics_seed=83)
    headings = np.tile([0., .05, -.05], 2)
    plant.set_heading(headings)
    original = Agent(cfg)
    original.actor.load_state_dict(torch.load(args.initial,map_location='cpu')['actor'])
    ck = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    candidate = Agent(cfg)
    candidate.load_state_dict(ck['model'])
    limits = cfg['acceptance']
    for duration in (209,300):
        baseline = []
        for name, agent, cross, gains in [
            ('original',original,0.,None),
            ('feedback',original,ck['cross'],(ck['heading'],ck['brake'])),
            ('ppo',candidate,ck['cross'],(ck['heading'],ck['brake']))]:
            data,_ = collect(plant, agent, [(0,1.,0.)]*3, duration,150,100,
                             evaluation=True,travel_mode=0,cross_track_gain=cross,
                             straight_gains=gains,idle_actor=original.actor)
            _,rows = analyze(data,cfg['gamma'])
            if not baseline:
                baseline = rows
            label = f'{name}-{duration}'
            np.savez_compressed(label+'.npz', **data, headings=headings)
            for i,(r,b) in enumerate(zip(rows,baseline)):
                r.update(heading=headings[i],qualified=bool(
                    not r['fall'] and r['forward_aligned'] and r['steady_vx']>=limits['forward_speed_min_m_s_per_pose']
                    and r['lateral_m']<=b['lateral_m']*limits['forward_max_lateral_and_stop_ratio_per_pose']
                    and r['stop_m']<=b['stop_m']*limits['forward_max_lateral_and_stop_ratio_per_pose']))
            with Path(label+'.csv').open('x',newline='') as out:
                writer=csv.DictWriter(out,fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            print(label, sum(r['qualified'] for r in rows), flush=True)


if __name__=='__main__':
    main()
