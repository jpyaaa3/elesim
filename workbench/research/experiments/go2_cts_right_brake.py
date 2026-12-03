"""Compare motion and stop feedback separately on the frozen right 50 mm/s policy."""
import argparse
import copy
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent
from go2_cts_rollout import Plant, collect
from go2_cts_speed_specialist import ConditionalActor, restore
from go2_left_start_speed import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('route', type=Path)
    args = parser.parse_args()
    cfg = json.loads(Path(__file__).with_name('go2_cts_pilot.json').read_text())
    base, _ = restore(args.base, cfg)
    route = torch.load(args.route, map_location='cpu', weights_only=False)
    assert route['speed'] == -.05
    agent = Agent(cfg)
    agent.actor = ConditionalActor(base, copy.deepcopy(base), route['speed'])
    agent.load_state_dict(route['model'])
    conditions = list(product((0., 2.5, 5.), (0., 2.5, 5.), (0., .05, -.05)))
    plant = Plant(len(conditions), physics_seed=83)
    path_gain, brake_gain, heading = np.array(conditions * 2).T
    plant.set_heading(heading)
    data, _ = collect(plant, agent, [(1, -.05, 0.)] * len(conditions),
                      300, 150, 100, evaluation=True, command_context=True,
                      lateral_feedback=-1 if base.feedback_gain else 0,
                      step_clock=-1 if base.swing_rad else 0, posture_clock=base.posture_clock,
                      cross_track_gain=path_gain, lateral_brake_gain=brake_gain)
    np.savez_compressed('paired.npz', **data, heading=heading,
                        path_gain=path_gain, brake_gain=brake_gain)
    rows = []
    for lane, (path, brake, yaw) in enumerate(conditions * 2):
        result = summarize(data['state'][:, lane], data['feet'][:, lane],
                           data['loads'][:, lane], direction=-1)
        rows.append(dict(pose='home' if lane < len(conditions) else 'capture',
                         path_gain=path, brake_gain=brake, yaw=yaw,
                         walk_ok=result['passed'] and abs(result['total_mm']-300)<=60
                         and result['cross_track_mm']<=60, **result))
    with Path('paired.csv').open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
