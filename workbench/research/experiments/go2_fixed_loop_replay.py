"""Evaluate a fixed, exported half-cycle; record rigid link poses for mesh replay."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from go2_cts_half_stride_ppo import REF, Trials, mirror, tables, travel_frame
from go2_half_stride_refine import entries_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'selected', 'previous', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--front-contacts',action='store_true')
    args = parser.parse_args()
    with np.load(args.source) as d:
        entries = entries_for(d, 'fresh')
        trial = Trials(dict(d), entries, 32)
    with np.load(args.selected) as d:
        half = d['half_goal_rad']
        goals = np.concatenate([half, mirror(half)])
        np.testing.assert_array_equal(goals, tables(d['coeff'][None])[0])
    with np.load(args.previous) as d:
        previous = d['state'][:, 4:8]
    p = trial.plant
    p.scene.reset(trial.bank)
    p.robot.control_dofs_position(p.targets, dofs_idx_local=p.arms)
    commands = torch.from_numpy(np.broadcast_to(((goals-REF)/.25)[:,None,:],
                                                 (24,len(trial.h),12)).astype('f'))
    states, positions, rotations = [], [], []
    front_names = [leg+'_'+part for leg in ('FL','FR') for part in
                   ('hip','thigh','calf','calflower','calflower1','foot')]
    front_ids = [p.robot.get_link(name).idx for name in front_names]
    contacts, forces = [], []
    def record_contacts():
        raw = p.robot.get_contacts(with_entity=p.scene.entities[0],is_padded=True)
        a,b,valid = (raw[key][4:8] for key in ('link_a','link_b','valid_mask'))
        masks = torch.stack([valid & ((a==idx)|(b==idx)) for idx in front_ids],dim=-1)
        contacts.append(masks.sum(dim=1).cpu().numpy())
        forces.append((masks*raw['force_a'][4:8,:,2,None].abs()).sum(dim=1).cpu().numpy())
    for t in range(721):
        pos, quat, _, vel, omega = p.state()
        states.append(np.column_stack((pos,quat,vel,omega))[4:8])
        positions.append(p.robot.get_links_pos().cpu().numpy()[4:8].copy())
        rotations.append(p.robot.get_links_quat().cpu().numpy()[4:8].copy())
        if t < 720:
            p.tick(commands[t%24],False,after_step=record_contacts if args.front_contacts else None)
    state=np.stack(states)
    out=args.output
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'trace.npz',state=state,heading=trial.h[4:8],entries=entries,
                        links=[link.name for link in p.robot.links],
                        pos=positions,quat=rotations,half_goal_rad=half)
    if args.front_contacts:
        np.savez_compressed(out/'front-contacts.npz',names=front_names,points=contacts,
                            normal_force=forces,dt=.01)
    np.testing.assert_array_equal(state[:193],previous)
    angles=travel_frame(state[:,:,3:7].reshape(-1,4))[0].reshape(721,4)
    yaw=np.degrees(np.unwrap(angles,axis=0)-trial.h[4:8])
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(state[:,:,4:6]**2,axis=2),-1,1)))
    fallen=(tilt>=60)|(state[:,:,2]<.15)
    with (out/'cycles.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['lane','start_tick','cycle','completed_upright','mean_yaw_deg','net_yaw_deg'])
        for i,(_,start) in enumerate(entries):
            for k in range(30):
                a,b=k*24,(k+1)*24
                ok=not fallen[:b+1,i].any()
                w.writerow([i,start,k+1,ok,yaw[a+1:b+1,i].mean() if ok else '',
                            yaw[b,i]-yaw[a,i] if ok else ''])
    print('8-cycle prefix matched exactly; first fall ticks',
          [np.flatnonzero(v)[:1].tolist() for v in fallen.T],flush=True)


if __name__=='__main__':
    main()
