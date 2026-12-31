"""Development inference for support-sensitive braking. No retraining in Sim."""
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from . import go2_robust_context as ctx
else:
    import go2_robust_context as ctx


VERSION = 'brake-delete-pair-v1'
BRAKE = tuple(i for i in range(ctx.SHAPE[0]) if i % len(ctx.DECISIONS) in (3,4,5,6))


ALL = tuple(range(ctx.SHAPE[0]))
FULL_VERSION = 'all-delete-pair-v1'


def check_members(weights, members, heads=BRAKE):
    if set(members) != set(heads):
        raise ValueError('missing decision')
    for i, group in members.items():
        if (group.ndim != 2 or group.shape[1] != ctx.SHAPE[1] or not 2 <= len(group) <= 65
                or group.dtype != np.float64 or not np.isfinite(group).all()
                or not np.array_equal(group[0], weights[i])):
            raise ValueError('invalid braking ensemble')


def save(path, weights, critic, members, *, full=False):
    heads = ALL if full else BRAKE
    ctx.check(weights, critic, 2)
    check_members(weights, members, heads)
    with Path(path).open('xb') as out:
        np.savez(out, version=FULL_VERSION if full else VERSION, features=ctx.FEATURES, families=ctx.FAMILIES,
                 decisions=ctx.DECISIONS, authority=ctx.SCALE, actor=weights, critic=critic,
                 **{f'brake_{i}':members[i] for i in heads})


class StablePolicy(ctx.ContextPolicy):
    def __init__(self, spec):
        if set(spec) != {'mode','path','sha256'} or spec['mode']!='context':
            raise ValueError('inference only')
        path=Path(spec['path'])
        self.sha=sha256(path.read_bytes()).hexdigest()
        if self.sha!=spec['sha256']:
            raise ValueError('changed checkpoint')
        with np.load(path,allow_pickle=False) as z:
            self.full = z['version'].item() == FULL_VERSION
            heads = ALL if self.full else BRAKE
            if (z['version'].item() not in (VERSION, FULL_VERSION) or tuple(z['features'])!=ctx.FEATURES
                    or tuple(z['decisions'])!=ctx.DECISIONS or tuple(z['families'])!=ctx.FAMILIES
                    or not np.array_equal(z['authority'],ctx.SCALE)):
                raise ValueError('different context')
            self.w,self.v=z['actor'],z['critic']
            self.members={i:z[f'brake_{i}'] for i in heads}
        self.updates=2
        ctx.check(self.w,self.v,self.updates)
        check_members(self.w,self.members,heads)
        self.explore=self.window=None
        self.occurrence=0
        self.sigma=0.
        self.reset()

    def choose(self,k,ch,f):
        fresh=ch not in self.options
        idx,gain=super().choose(k,ch,f)
        if not self.full and ch not in (3,4,5,6):
            return idx,gain
        if fresh:
            option=self.choices[idx]
            x=option[7:]
            group=self.members[ctx.head(ch,x)]
            # A new command uses a new observation. Cache this decision only
            # for the same option lifetime as in the parent policy.
            option[3]=min(option[3], float(np.min(group[1:]@x)))
            option[2]=float(option[3]>0)
        return idx,self.choices[idx][2]*ctx.SCALE[ch]
