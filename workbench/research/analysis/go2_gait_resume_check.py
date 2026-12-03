"""Repeat the final episodic PPO update from its saved samples and preceding optimizer state."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from go2_cts_gait_parameters import update_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--warm-start-reference',type=Path,
                        help='Compare protected logits and deterministic physics to the initializing run')
    args = parser.parse_args()
    directory = args.directory
    prior = torch.load(directory/'gen-6.pt',map_location='cpu',weights_only=False)
    final = torch.load(directory/'gen-7.pt',map_location='cpu',weights_only=False)
    with (directory/'gen-7.csv').open() as f:
        rows = list(csv.DictReader(f))
    contexts = torch.tensor([int(r['context']) for r in rows])
    logits = torch.nn.Parameter(prior['logits'].clone())
    optimizer = torch.optim.Adam([logits],lr=.12)
    optimizer.load_state_dict(prior['optimizer'])
    torch.set_rng_state(prior['rng'])
    rng=np.random.default_rng()
    rng.bit_generator.state=prior['numpy_rng']
    with torch.no_grad():
        distribution = Categorical(logits=logits[contexts])
        actions = distribution.sample()
        active=prior.get('identity',{}).get('fit_context')
        mask=(torch.ones_like(contexts,dtype=torch.bool) if active is None
              else torch.isin(contexts,torch.tensor(active)))
        actions[~mask]=logits[contexts[~mask]].argmax(-1)
        old = distribution.log_prob(actions).sum(-1)
    for i,col in enumerate(('gain','knee','hip','frequency')):
        np.testing.assert_array_equal(np.take(prior['levels'][i],actions[:,i]),[float(r[col]) for r in rows])
    headings = np.tile(np.resize([0.,.02,-.04,.08,-.08,.04],12),4)
    headings = np.concatenate([rng.permutation(g) for g in headings.reshape(4,12)])
    np.testing.assert_array_equal(headings,[float(r['yaw']) for r in rows])
    update_parameters(logits,optimizer,contexts[mask],actions[mask],old[mask],
                      [float(r['score']) for i,r in enumerate(rows) if mask[i]])
    torch.testing.assert_close(logits,final['logits'],atol=0.,rtol=0.)
    for key,v in optimizer.state[logits].items():
        torch.testing.assert_close(v,final['optimizer']['state'][0][key],atol=0.,rtol=0.)
    assert torch.equal(torch.get_rng_state(),final['rng']) and rng.bit_generator.state==final['numpy_rng']
    frozen={}
    if args.warm_start_reference:
        if active is None or final['identity']['fit_context']!=active:
            raise ValueError('Protected-context audit needs matching selective training checkpoints')
        ref=torch.load(args.warm_start_reference/'gen-7.pt',map_location='cpu',weights_only=False)
        protected=sorted(set(range(len(logits)))-set(active))
        assert protected and final['levels']==ref['levels']
        for generation in range(8):
            ck=torch.load(directory/f'gen-{generation}.pt',map_location='cpu',weights_only=False)
            torch.testing.assert_close(ck['logits'][protected],ref['logits'][protected],rtol=0,atol=0)
        with (directory/'gen-8.csv').open() as f:
            contexts_eval=[int(r['context']) for r in csv.DictReader(f)]
        keep=np.isin(contexts_eval,protected)
        with np.load(directory/'gen-8.npz') as new,np.load(args.warm_start_reference/'gen-8.npz') as old:
            for field in ('cases','headings','params'):
                np.testing.assert_array_equal(new[field][keep],old[field][keep])
            for field in ('state','feet','loads'):
                np.testing.assert_array_equal(new[field][:,keep],old[field][:,keep])
        frozen=dict(protected_contexts=protected,protected_lanes=int(keep.sum()),identical_physics=True)
    print(json.dumps(dict(directory=directory.name,lanes=len(rows),updated_lanes=int(mask.sum()),categorical_choices=actions.numel(),
                          identical_logits=True,identical_adam=True,identical_rng=True,**frozen)))


if __name__=='__main__':
    main()
