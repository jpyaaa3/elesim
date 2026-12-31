"""Extra blind flat-ground combinations, separate from the official denominators."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .go2_compound_domains import KEYS, certify_arm


def combinations(certificate):
    """Vary inputs independently for each direction. Keep one physical model per lane."""
    rng = np.random.default_rng(1216497)
    for domain in ('X1','X2','H3','H4'):
        for key in KEYS:
            c = dict(group='X',split='blind',key=key,domain=domain,
                     condition=f'N-random-{domain}-{key}',
                     mu=float(rng.uniform(.93,1.07)),gain=float(rng.uniform(.95,1.025)),
                     delay=int(rng.integers(1,3)),gyro_sigma=float(rng.uniform(.004,.012)),
                     seed=int(rng.integers(1300000,1450000)),
                     noise_seed=int(rng.integers(1500000,1650000)),
                     n=int(rng.integers(352,396)),push=0.,
                     dynamic=domain=='X2',pose='capture' if domain=='X1' else 'home')
            # Keep the certified moving arm on the nominal assembly. The
            # two modified models use the installed static Home pose.
            if domain in ('X1','X2'):
                c.update(push=float(rng.uniform(.24,.5)),arm_certificate=certificate)
            yield c


def register(dest):
    cases = list(combinations(certify_arm()))
    if (Counter(c['key'] for c in cases) != Counter({key:4 for key in KEYS}) or
            len({c['mu'] for c in cases})!=32):
        raise ValueError('Missing draw or incomplete direction coverage')
    raw = (json.dumps(cases,indent=1,sort_keys=True,allow_nan=False)+'\n').encode()
    if dest.exists() and dest.read_bytes()!=raw:
        raise ValueError('Do not replace registered draws')
    if not dest.exists():
        dest.write_bytes(raw)
    print(sha256(raw).hexdigest(), dest)


if __name__=='__main__':
    register(Path(sys.argv[1]))
