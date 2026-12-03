"""Frozen six-second left command with two counterfactual action noise schedules."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from go2_cts_ppo import Agent
from go2_cts_rollout import Plant, collect
from go2_cts_pilot_scores import analyze


@torch.no_grad()
def main():
    root=Path(__file__).parent
    cfg=json.loads((root/'go2_cts_pilot.json').read_text())
    model=Agent(cfg).eval()
    checkpoint=torch.load(root/'update-8.pt',weights_only=False,map_location='cpu')
    assert checkpoint['update']==8
    model.load_state_dict(checkpoint['model'])
    original=np.load('traces-8-300.npz')
    noise=torch.from_numpy(original['noise'])
    plant=Plant(16)
    rows=[]
    for name,changed in [('double_iid',2*noise),('hold_10_ticks',noise[::10].repeat_interleave(10,dim=0))]:
        data,_=collect(plant,model,[(1,.025,0.)]*16,300,150,100,evaluation=False,exploration_noise=changed)
        reward,metrics=analyze(data,cfg['gamma'])
        discounts=cfg['gamma']**np.arange(450)
        for lane,m in enumerate(metrics):
            rows.append(dict(noise=name,seed=int(original['seeds'][lane%16]),pose=m['pose'],
                             signed_mm=1000*m['along'],stop_mm=1000*m['stop_m'],fall=m['fall'],
                             motion_return=discounts[:300]@reward[:300,lane]))
        np.savez_compressed(f'{name}.npz',state=data['state'],reward=reward,noise=changed.numpy())
    with Path('noise.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
