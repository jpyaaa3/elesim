"""Score integrated crawl and fast-stop episodes with the standalone acceptance gates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from go2_left_start_speed import summarize
from go2_reward_audit import forward_alignment_metrics


def compare(circuit, crawl, fast, limits):
    episodes = json.loads((circuit / 'held-out.json').read_text())
    groups = len(episodes) // 2
    results = []
    with np.load(circuit / 'replay.npz') as replay:
        trace, feet, loads = (replay[key] for key in ('trace', 'foot_xy', 'loads'))
    lanes = trace.shape[1] // 2
    for index, episode in enumerate(episodes):
        if not episode['case'].startswith('combined-forward-'):
            continue
        segment, = episode['segments']
        speed = segment['command'][0]
        _, ticks, heading = episode['case'].removeprefix('combined-forward-').split('-', 2)
        ticks, heading = int(ticks), float(heading)
        lane = lanes - groups + index % groups + (index // groups) * lanes
        end = 100 + ticks
        state = trace[100:end + 151, lane, :13]
        if speed == .025:
            source = crawl / f'verify-{ticks}.csv'
            parameter, value = 'lead_gain_per_m', 32.
        else:
            group = {209:'fit', 289:'previous', 217:'verify', 281:'verify'}[ticks]
            source = fast / f'{group}-{ticks}.csv'
            parameter, value = 'stop_thigh_reach', .09
        with source.open() as stream:
            refs = [r for r in csv.DictReader(stream) if r['pose'] == episode['pose']
                    and np.isclose(float(r['yaw']), heading) and np.isclose(float(r[parameter]), value)]
        ref = refs[0]
        if any(r != ref for r in refs[1:]):
            raise ValueError(f'Conflicting standalone repetitions for {episode["case"]}')
        row = dict(case=episode['case'], pose=episode['pose'], standalone=ref['qualified'])
        if speed == .025:
            s = summarize(state, feet[200:2*(end+150),lane], loads[200:2*(end+150),lane],
                          mode=0, motion=ticks)
            target = .5 * ticks
            passed = (s['passed'] and abs(s['total_mm'] - target) <= .2 * target
                      and abs(s['late_mm_s'] - 25) <= 5 and s['cross_track_mm'] <= .2 * target)
            row.update(steady_m_s=s['late_mm_s']/1000, cross_mm=s['cross_track_mm'], stop_mm=s['stop_mm'])
        else:
            w, x, y, z = state[0,3:7]
            yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            cross = abs((state[:ticks+1,:2]-state[0,:2]) @ [-np.sin(yaw),np.cos(yaw)]).max()
            stop = np.linalg.norm(state[ticks+1:,:2]-state[ticks,:2],axis=1).max()
            steady = state[50:ticks,7].mean()
            upright = ((1-2*(state[:,4]**2+state[:,5]**2) > .5) & (state[:,2]>=.15)).all()
            ratio = limits['forward_max_lateral_and_stop_ratio_per_pose']
            passed = (upright and steady >= limits['forward_speed_min_m_s_per_pose']
                      and cross <= ratio*float(ref['baseline_lateral_m']) and stop <= ratio*float(ref['baseline_stop_m']))
            row.update(steady_m_s=steady, cross_mm=cross*1000, stop_mm=stop*1000)
        alignment = forward_alignment_metrics(state[:ticks+1])
        row.update(**alignment, integrated=bool(passed and alignment['forward_aligned']))
        results.append(row)
    if len(results) != 20 or len({(r['pose'], r['case']) for r in results}) != 20:
        raise ValueError('Expected ten distinct specialist commands per posture')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('circuit', 'crawl', 'fast', 'config'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    rows = compare(args.circuit, args.crawl, args.fast, json.loads(args.config.read_text())['acceptance'])
    with (args.circuit / 'specialist-comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
