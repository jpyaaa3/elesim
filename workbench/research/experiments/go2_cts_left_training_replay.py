"""Reconstruct the two original mixed-task rollouts containing left 25 mm/s, without updating."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from go2_cts_ppo import Agent,generalized_advantages
from go2_cts_rollout import Plant,collect,training_cases
from go2_cts_pilot_scores import analyze


@torch.no_grad()
def main():
    root=Path(__file__).parent
    config=root/'go2_cts_pilot.json'
    cfg=json.loads(config.read_text())
    init=root/'actor-init.pt'
    identity=tuple(sha256(p.read_bytes()).hexdigest() for p in (config,init))
    plant=Plant(4)
    rows=[]
    for update in (1,5):
        torch.manual_seed(cfg['training_seed'])
        agent=Agent(cfg)
        agent.actor.load_state_dict(torch.load(init,map_location='cpu')['actor'])
        if update==5:
            ck=torch.load(root/'update-4.pt',map_location='cpu',weights_only=False)
            assert ck['identity']==identity and ck['update']==4
            agent.load_state_dict(ck['model'])
            torch.set_rng_state(ck['rng'])
        motion=cfg['rollout_motion_ticks_by_update'][update-1]
        data,records=collect(plant,agent,training_cases(update),motion,cfg['braking_ticks'],
                             cfg['warmup_ticks'],evaluation=False)
        rewards,metrics=analyze(data,cfg['gamma'])
        values=torch.stack([r[4] for r in records])
        gae=generalized_advantages(torch.tensor(rewards,dtype=values.dtype),values,cfg)
        normalized=(gae-gae.mean())/(gae.std()+1.e-8)
        discounts=cfg['gamma']**np.arange(len(rewards))
        for lane in (1,5):
            r=metrics[lane]
            assert r['mode']==1 and r['command']==.025
            rows.append(dict(update=update,pose=r['pose'],motion_s=motion*.02,
                             signed_mm=1000*r['along'],stop_mm=1000*r['stop_m'],
                             motion_return=discounts[:motion]@rewards[:motion,lane],
                             total_return=discounts@rewards[:,lane],
                             motion_mean_gae_normalized=normalized[:motion,lane].mean().item()))
        np.savez_compressed(f'mixed-{update}.npz',state=data['state'],rewards=rewards,gae=gae.numpy(),
                            normalized_gae=normalized.numpy(),action=torch.stack([r[2] for r in records]).numpy())
    with Path('mixed.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
