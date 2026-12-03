"""Compare rigid mirrored half-strides and full-stride replay with a closed-loop baseline."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from go2_cts_actor import CTSActor
from go2_cts_forward_rhythm import ForwardRhythmActor, walking_terms
from go2_cts_rollout import Plant, collect, travel_frame


class RecordingPlant(Plant):
    def tick(self, action, record_feet):
        self.actions.append(action.detach().clone())
        return super().tick(action, record_feet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    cfg = ck['identity']['config']
    assert cfg['reward'] == 'baseline'
    actor = ForwardRhythmActor(CTSActor())
    actor.load_state_dict({k[6:]: v for k, v in ck['model'].items() if k.startswith('actor.')})
    actor.eval()
    plant = RecordingPlant(2, physics_seed=97)
    plant.actions = []
    plant.set_heading(np.tile([-.06, .06], 2))
    warm, motion = cfg['warmup_ticks'], 600
    with torch.no_grad():
        data, _ = collect(plant, argparse.Namespace(actor=actor), [(0, -.8, 0.)]*2, motion, 0, warm,
                          evaluation=True, travel_mode=0, straight_gains=(2., .6), cross_track_gain=3.,
                          forward_rhythm=True, idle_actor=actor.base)
    actions = torch.stack(plant.actions)
    control = data['state']
    events = walking_terms(data)[2]
    windows = []
    for lane in range(4):
        # First complete measured stride starting after two seconds of walking.
        boundaries = [e['end_tick'] for e in events if e['lane'] == lane and e['end_tick'] >= 100]
        windows.append(boundaries[:3])
    rows = []
    cycles = []
    for mode in ('half_mirror', 'full', 'policy'):
        commands = actions.clone()
        for lane, (a,b,start) in enumerate(windows):
            if mode == 'full':
                loop = actions[warm+a:warm+start,lane]
            elif mode == 'half_mirror':
                half = actions[warm+a:warm+b,lane]
                loop = torch.cat((half, actor.mirror_joints(half)))
            else:
                continue
            commands[warm+start:,lane] = loop[torch.arange(motion-start) % len(loop)]
        if mode == 'policy':
            states, feet, loads = control, data['feet'], data['loads']
        else:
            # Replay the identical pre-switch actions, then bypass all actor and
            # contact/heading feedback. Plant.tick retains the original joint PD.
            plant.reset()
            states, feet, loads = [], [], []
            for tick in range(-warm, motion+1):
                if tick >= 0:
                    pos,quat,_,vel,omega = plant.state()
                    states.append(np.column_stack((pos,quat,vel,omega)))
                if tick < motion:
                    f,l = Plant.tick(plant,commands[warm+tick],tick>=0)
                    feet.extend(f)
                    loads.extend(l)
            states, feet, loads = map(np.stack,(states,feet,loads))
        np.savez_compressed(args.output/f'{mode}.npz',state=states,feet=feet,loads=loads,
                            actions=commands.numpy(),windows=windows,warmup=warm)
        for lane,(a,b,start) in enumerate(windows):
            np.testing.assert_array_equal(states[:start+1,lane],control[:start+1,lane])
            series = states[start:,lane]
            yaw = np.unwrap(travel_frame(series[:,3:7])[0])
            h = travel_frame(control[:1,lane,3:7])[0][0]
            delta = series[:,:2]-series[0,:2]
            progress = -(delta[:,0]*np.cos(h)+delta[:,1]*np.sin(h))
            cross = -delta[:,0]*np.sin(h)+delta[:,1]*np.cos(h)
            tilt = np.degrees(np.arccos(np.clip(1-2*(series[:,4:6]**2).sum(1),-1,1)))
            fall = np.flatnonzero((tilt>=60)|(series[:,2]<.15))
            end = int(fall[0]) if len(fall) else len(series)-1
            heading = abs(np.degrees(yaw-h))
            off = np.flatnonzero(heading[:end+1]>2.5)
            period = 2*(b-a) if mode=='half_mirror' else start-a
            full = (end-int(bool(len(fall))))//period
            for n in range(full):
                i=n*period
                cycles.append(dict(mode=mode,lane=lane,cycle=n+1,backward_m=progress[i+period]-progress[i],
                                   sideways_m=cross[i+period]-cross[i],end_yaw_deg=heading[i+period]))
            rows.append(dict(mode=mode,lane=lane,pose='home' if lane<2 else 'capture',
                             heading_rad=[-.06,.06][lane%2],switch_s=start*.02,period_s=period*.02,
                             upright_s=end*.02,fell=bool(len(fall)),full_cycles=full,
                             heading_limit_s=float(off[0])*.02 if len(off) else None,
                             backward_m=progress[end],max_cross_m=max(abs(cross[:end+1])),
                             max_tilt_deg=max(tilt[:end+1])))
    for name,records in [('summary',rows),('cycles',cycles)]:
        with (args.output/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)


if __name__ == '__main__':
    main()
