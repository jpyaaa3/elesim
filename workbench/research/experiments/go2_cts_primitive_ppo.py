"""Fine-tune a single forward, pivot, or planted command against its original CTS reference."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2_cts_pilot_scores import analyze
from go2_cts_ppo import Agent, optimize
from go2_cts_rollout import EVAL_CASES, Plant, collect


def evaluate(plant, agent, cfg, case, label):
    data, _ = collect(plant, agent, [case]*4, 300, 150, cfg['warmup_ticks'], evaluation=True)
    np.savez_compressed(label + '.npz', **data)
    _, rows = analyze(data, cfg['gamma'])
    Path(label + '.json').write_text(json.dumps(rows, indent=2))
    # Four lanes per pose also check reproducibility within the vectorized scene.
    return rows


def assess(before, rows, limits):
    mode = rows[0]['mode']
    passed = {'stable': all(not r['fall'] for r in rows)}
    if mode == 0:
        passed['forward_alignment'] = all(r['forward_aligned'] for r in rows if r['command']>0 and r['dy']==0)
        passed['forward_speed'] = all(r['steady_vx'] >= limits['forward_speed_min_m_s_per_pose'] for r in rows)
        for field in ('lateral_m', 'stop_m'):
            passed[field] = all(r[field] <= b[field]*limits['forward_max_lateral_and_stop_ratio_per_pose']
                                for b,r in zip(before, rows))
    elif mode == 2:
        passed['angle'] = all(r['along'] >= b['along']*limits['pivot_min_signed_angle_fraction_of_baseline_each']
                              for b,r in zip(before, rows))
        for field in ('center_m', 'stop_m'):
            passed[field] = (sum(r[field] for r in rows) <=
                             sum(b[field] for b in before)*limits['pivot_mean_center_and_stop_ratio'])
    else:
        passed['endpoint'] = (sum(r['endpoint_error_m'] for r in rows) <=
                              sum(b['endpoint_error_m'] for b in before)*limits['trim_mean_endpoint_error_ratio'])
        passed['contact'] = all(r['lost_ticks'] == 0 for r in rows)
        passed['feet'] = all(r['foot_m'] <= b['foot_m']+limits['trim_max_foot_excursion_increase_m']
                             for b,r in zip(before,rows))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', required=True, type=int, choices=(0,4,5,6,7,8,9))
    parser.add_argument('--blocks', type=int, default=6)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--verify-seed',type=int)
    args = parser.parse_args()
    if args.verify_seed is not None and not args.resume:
        parser.error('--verify-seed requires --resume')
    root = Path(__file__).parent
    cfg = json.loads((root/'go2_cts_pilot.json').read_text())
    case = EVAL_CASES[args.case]
    plant = Plant(4, physics_seed=cfg['physics_seed'] if args.verify_seed is None else args.verify_seed)
    torch.manual_seed(cfg['training_seed'])
    agent = Agent(cfg)
    agent.actor.load_state_dict(torch.load(root/'actor-init.pt',map_location='cpu')['actor'])
    opt = torch.optim.Adam([{'params':list(agent.actor.parameters())+[agent.log_std], 'lr':cfg['actor_lr']},
                            {'params':agent.critic.parameters(), 'lr':cfg['critic_lr']}])
    baseline = evaluate(plant,agent,cfg,case,'baseline')
    count = 0
    if args.resume:
        saved = torch.load(args.resume,map_location='cpu',weights_only=False)
        if saved['case'] != case:
            raise ValueError('Checkpoint command mismatch')
        count = saved['updates']
        agent.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
    if args.verify_seed is not None:
        rows = evaluate(plant,agent,cfg,case,'candidate')
        result = dict(seed=args.verify_seed,flags=assess(baseline,rows,cfg['acceptance']))
        Path('verification.json').write_text(json.dumps(result,indent=2))
        return
    for _ in range(args.blocks):
        for _ in range(4):
            data, records = collect(plant,agent,[case]*4,300,150,cfg['warmup_ticks'],evaluation=False)
            reward, rows = analyze(data,cfg['gamma'])
            if any(r['fall'] for r in rows):
                np.savez_compressed(f'fall-before-update-{count+1}.npz', **data)
                Path('fall.json').write_text(json.dumps(dict(updates=count,rows=rows),indent=2))
                print('fall during sampled rollout',count,flush=True)
                return
            count += 1
            print(count,optimize(agent,opt,records,reward,cfg),flush=True)
        label = f'update-{count}'
        rows = evaluate(plant,agent,cfg,case,label)
        flags = assess(baseline,rows,cfg['acceptance'])
        torch.save(dict(model=agent.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                        case=case,updates=count,flags=flags),label+'.pt')
        print(case,count,flags,flush=True)
        if all(flags.values()):
            traced = torch.jit.trace(agent.actor.eval(),(torch.zeros(1,5,45),torch.zeros(1,6)))
            traced.save('actor.pt')
            break


if __name__ == '__main__':
    main()
