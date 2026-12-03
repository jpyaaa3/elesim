"""Frozen-policy left crawl probe, paired by exploration noise across policies and postures."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_ppo import Agent, generalized_advantages
from go2_cts_rollout import Plant, collect
from go2_cts_pilot_scores import analyze


@torch.no_grad()
def main():
    root = Path(__file__).parent
    cfg_path = root/'go2_cts_pilot.json'
    cfg = json.loads(cfg_path.read_text())
    init = root/'actor-init.pt'
    checkpoint = torch.load(root/'update-8.pt',map_location='cpu',weights_only=False)
    assert checkpoint['identity'] == tuple(sha256(p.read_bytes()).hexdigest() for p in (cfg_path,init))
    assert checkpoint['update']==8
    seeds = range(31001,31017)
    plant = Plant(len(seeds))
    cases = [(1,.025,0.)]*len(seeds)
    noise = torch.stack([torch.randn((450,12),generator=torch.Generator().manual_seed(seed))
                         for seed in seeds],dim=1).repeat(1,2,1)
    rows = []
    for update in (0,8):
        torch.manual_seed(cfg['training_seed'])
        agent = Agent(cfg).eval()
        if update:
            agent.load_state_dict(checkpoint['model'])
        else:
            agent.actor.load_state_dict(torch.load(init,map_location='cpu')['actor'])
        for motion,brake in ((75,75),(90,75),(300,150)):
            data,records = collect(plant,agent,cases,motion,brake,cfg['warmup_ticks'],
                                   evaluation=False,exploration_noise=noise[:motion+brake])
            rewards,metrics = analyze(data,cfg['gamma'])
            action = torch.stack([r[2] for r in records])
            values = torch.stack([r[4] for r in records])
            adv = generalized_advantages(torch.as_tensor(rewards,dtype=values.dtype),values,cfg).numpy()
            gamma = cfg['gamma']
            discounts = gamma**np.arange(len(records))
            assert np.isfinite(adv).all() and np.isfinite(rewards).all()
            np.savez_compressed(f'traces-{update}-{motion}.npz',state=data['state'],reward=rewards,
                                advantage=adv,value=values.numpy(),action=action.numpy(),
                                noise=noise[:len(records)].numpy(),std=agent.log_std.exp().numpy(),
                                seeds=list(seeds),motion=motion,brake=brake)
            for lane,m in enumerate(metrics):
                rows.append(dict(update=update,pose=m['pose'],seed=seeds[lane%len(seeds)],ticks=motion,
                                 signed_mm=1000*m['along'],stop_mm=1000*m['stop_m'],fall=m['fall'],
                                 motion_return=discounts[:motion]@rewards[:motion,lane],
                                 episode_return=discounts@rewards[:,lane],
                                 motion_mean_gae=adv[:motion,lane].mean()))
            print('finished',update,motion,flush=True)
    with Path('probe.csv').open('x',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
