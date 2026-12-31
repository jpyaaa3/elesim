"""Independent CPU replay of stored PPO draws, observations and version updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .go2_compound_audit import fingerprint
from .go2_compound_transitions import write_table
from ..experiments.go2_compound_residual import CTS_SHA256
from ..experiments.go2_repair_learning import CorrectionPPO, rollout
from ..experiments.go2_repair_training_plan import METHODS,SEEDS


@torch.no_grad()
def compare_draws(model,archive,cfg):
    generator=torch.Generator().manual_seed(cfg.get('draw',0))
    largest=0.
    for x,z in zip(archive['draw_obs'],archive['draw_z']):
        mean=model.actor(torch.from_numpy(x)[None])
        if cfg.get('explore',False):
            mean=mean+model.log_std.exp()*torch.randn(mean.shape,generator=generator)
        largest=max(largest,float(np.max(abs(mean.numpy()[0]-z))))
    return largest


def replay(root,last=4,screen=False,observed=False):
    torch.set_num_threads(1)
    folder=root/'results'
    if observed and last!=4:
        raise ValueError('The measured-arm branch starts at stage four')
    if fingerprint(root/'src/home_gait/diagonal_cts.pt')!=CTS_SHA256:
        raise ValueError('Different CTS base')
    teacher=json.loads((root/'checks/teacher.json').read_text())
    rows=[]
    for seed in SEEDS:
        for method in METHODS:
            label=f'{seed}-{method}'
            previous=None
            for i in range(1,last+1):
                cohort=folder/'observed' if observed and i==4 else folder
                path=cohort/'train'/f'{label}-v{i}.pt'
                sheet=json.loads(path.with_suffix('.json').read_text())
                if sheet['sha256']!=fingerprint(path):
                    raise ValueError('Stored checkpoint mismatch')
                restored=CorrectionPPO.load(path,resume=False)
                model=CorrectionPPO.load(previous) if previous else CorrectionPPO(seed)
                assert model.version==i-1 and restored.version==i
                cases=[]
                error=0.
                for case in sheet['episodes']:
                    f=cohort/(case['name']+'.npz')
                    if fingerprint(f)!=case['sha256']:
                        raise ValueError('Training record changed')
                    with np.load(f,allow_pickle=False) as z:
                        c=json.loads(str(z['case']))
                        error=max(error,compare_draws(model,z,c['correction']))
                        ep,_=rollout(z,c['n'],teacher if method=='guided' else {})
                        cases.append(ep)
                update=model.update(cases)
                diff=max(float(torch.max(torch.abs(a.detach()-b.detach()))) for a,b in
                         zip(model.params,restored.params))
                if not torch.equal(model.generator.get_state(),restored.generator.get_state()):
                    raise ValueError('Generator not resumed')
                eval_error=0.
                if i==last and screen:
                    files=sorted(cohort.glob(f'S*-{label}-*.npz'))
                    if len(files)!=16:
                        raise ValueError('Missing independent selection')
                    for f in files:
                        with np.load(f,allow_pickle=False) as z:
                            if z['draw_explore']:
                                raise ValueError('Stochastic screening')
                            eval_error=max(eval_error,compare_draws(restored,z,{}))
                rows.append(dict(seed=seed,method=method,version=i,sha256=sheet['sha256'],
                                 samples=update['steps'],draw_error=error,parameter_error=diff,
                                 screen_error=eval_error if i==last and screen else None))
                print(label,i,update['steps'],error,diff,eval_error)
                previous=path
    tag='observed-' if observed else ''
    write_table(root/'checks'/(tag+('reload-screen.csv' if screen else 'reload.csv')),rows)
    if any(max(s['parameter_error'],s['draw_error'],s['screen_error'] or 0.)>1.e-5 for s in rows):
        raise ValueError('Cross-host CPU replay differs beyond numeric tolerance')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--last',type=int,choices=range(1,5),default=4)
    p.add_argument('--screen',action='store_true')
    p.add_argument('--observed',action='store_true')
    replay(**vars(p.parse_args()))
