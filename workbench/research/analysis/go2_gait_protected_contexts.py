"""Verify frozen gait choices across PPO checkpoints and matching deterministic physics lanes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def verify(original, candidate):
    def checkpoint(path):
        return torch.load(path,map_location='cpu',weights_only=False)

    start=checkpoint(original/'gen-7.pt')
    checkpoints=[checkpoint(candidate/f'gen-{i}.pt') for i in range(8)]
    fitted=checkpoints[0]['identity']['fit_context']
    frozen=sorted(set(range(4))-set(fitted))
    assert fitted and frozen
    for i,current in enumerate(checkpoints):
        assert current['generation']==i and current['identity']==checkpoints[0]['identity']
        assert current['levels']==start['levels'] and current['direction']==start['direction']
        assert torch.equal(current['logits'][frozen],start['logits'][frozen])
    final=checkpoints[-1]
    changed=[i for i in fitted if not torch.equal(final['logits'][i],start['logits'][i])]
    assert sorted(changed)==sorted(fitted)
    choices=lambda ck: ck['logits'].argmax(-1).tolist()
    result=dict(frozen=frozen,updated=changed,generations=len(checkpoints),
                original_choices=choices(start),final_choices=choices(final))
    with np.load(original/'gen-8.npz') as old,np.load(candidate/'gen-8.npz') as new:
        for k in ('headings','motion','brake','cases'):
            np.testing.assert_array_equal(old[k],new[k])
        speeds=abs(old['cases'][:,1])
        contexts=(np.arange(len(speeds))>=len(speeds)//2).astype(int)*2+(speeds==max(speeds))
        protected=np.isin(contexts,frozen)
        np.testing.assert_array_equal(old['params'][protected],new['params'][protected])
        # Distance feedback and stop-gain changes are restricted to 25 mm/s.
        # Compare the untouched higher speed under the original full control law.
        same_control=protected & (speeds!=.025)
        assert np.any(same_control)
        for k in ('state','feet','loads'):
            np.testing.assert_array_equal(old[k][:,same_control],new[k][:,same_control])
        result.update(identical_physics_lanes=int(same_control.sum()),unique_physics_cases=len(set(
            zip(contexts[same_control].tolist(),old['headings'][same_control].tolist()))))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('original','candidate','output'):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(verify(args.original,args.candidate),indent=2)+'\n')
