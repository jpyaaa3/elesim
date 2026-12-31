"""Paired intervention on translation feedback over all confirmed transfers."""
from hashlib import sha256
from random import Random

from .go2_robust_context import ContextPolicy
from .go2_robust_context_plan import _case
from .go2_robust_varied_plan import _physical
from .go2_robust_settle_plan import registered as parent_plan, SEEDS, BUDGET, draws


def worker(data):
    """Only the option lifetime changes. Sensors still update at each physics tick."""
    old = b'                    self.options.pop(ch, None)\n'
    if data.count(old) != 1:
        raise ValueError('unexpected transfer policy')
    return data.replace(old, b'                    if ch != 2 or ch not in self.options or not self.choices[self.options[ch]][-1]:\n                        self.options.pop(ch, None)\n')


def worker_sha(path):
    return sha256(worker(path.read_bytes())).hexdigest()


class RepeatReplay(ContextPolicy):
    """Independent reconstruction using the number of choices since command start."""
    def update_support(self, k, sample, phase):
        boundary = (self.started, self.released)
        held = self.options.get(2)
        keep = (held is not None and self.boundary == boundary and
                getattr(self, 'initial_translation', None) != held)
        super().update_support(k, sample, phase)
        if keep:
            self.options[2] = held

    def choose(self, k, ch, f):
        first = ch == 2 and ch not in self.seen
        idx, gain = super().choose(k, ch, f)
        if first:
            self.initial_translation = idx
        return idx, gain


def registered(root, seed):
    # Retain the paired stop times, commands and load strata across branches.
    # New world and exploration seeds avoid rerunning the same random draws.
    templates, reports = parent_plan(root, seed)
    cert = next(c['arm_certificate'] for c in templates[0] if 'arm_certificate' in c)
    plans = []
    for branch, template in enumerate(templates):
        rng = Random(seed+10531000)
        cells = [cell for reserve in (False,True) for cell in draws(seed, reserve)]
        rows = []
        for i, old in enumerate(template):
            if i % 4 == 0:
                world, noise = rng.randrange(10**8), rng.randrange(10**8)
            base = _case(dict(n=old['n'],seed=world),old['key'],False,noise)
            spec = dict(old['robust'],noise=1000*seed+1700+i//2,explore=2,occurrence=1)
            base.update(robust=spec,film=False,branch=old['branch'],train_block=0,
                        train_slot=i//2,train_budget=BUDGET,train_reserve=old['train_reserve'],
                        xc_reports=old['xc_reports'])
            key,family,stops,_,_,delay,trigger = cells[i//4]
            if key != old['key'] or stops[i//2%2] != old['n']:
                raise ValueError('unmatched stratum')
            base['robust'] = dict(spec,noise=1000*seed+1700+2*(i//4))
            case = _physical(base,cert,branch == 0,family,delay,trigger)
            rows.append(dict(case,robust=spec,name=old['name'].replace('-settle-', '-repeat-')))
        plans.append(rows)
    return plans,reports
