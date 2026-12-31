import json
from collections import Counter

import pytest

from workbench.research.experiments.go2_robust_phase_pair import (
    BUDGET, FAMILIES, MIRRORS, SEEDS, schedule,
)
from workbench.research.experiments.go2_robust_context import _validate


@pytest.mark.parametrize("seed", SEEDS)
def test_phase_budget_and_matching(seed):
    branches = []
    for randomized in (True, False):
        rows = schedule(seed, randomized, 'a'*64, {'dummy': True}, {})
        rows = json.loads(json.dumps(rows))
        assert len(rows) == len({c['name'] for c in rows}) == 256
        assert sum(c['n']+c['tail'] for c in rows if not c['train_reserve']) == BUDGET
        assert len({c['robust']['noise'] for c in rows}) == 128
        branches.append([(c['key'], c['family'], c['n'], c['seed'], c['noise_seed'], c['robust'])
                         for c in rows])
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            for c in (a,b):
                _validate(c['robust'])
                assert c['split']=='train'
            assert dict(a, name=b['name'], robust=dict(a['robust'],sign=-1)) == b
        for batch in (rows[:128], rows[128:]):
            cells = Counter()
            for a, b in zip(batch[::4], batch[2::4], strict=True):
                group, = [i for i, pair in enumerate(MIRRORS) if a['key'] in pair]
                assert b['n']-a['n'] == (24 if group == 0 else 28)
                assert 350 <= a['n'] < b['n'] <= 397
                for key in ('key','family','seed','noise_seed','mu','gain','delay','gyro_sigma'):
                    assert a[key] == b[key]
                for c in (a,b):
                    for stream in c['physical']['delay_ticks'].values():
                        if len(stream) == 4:
                            stream[-1][0] -= c['n']
                assert a['physical'] == b['physical']
                action = a['robust']['explore']
                assert a['robust']['occurrence'] == b['robust']['occurrence'] == int(action==4)
                cells[group, a['family'], action] += 1
            assert cells == Counter((i, f, ch) for i in range(4) for f in FAMILIES for ch in (3,4))
    assert branches[0] == branches[1]


def test_measured_half_interval():
    import numpy as np
    from workbench.research.analysis.go2_robust_phase_evidence import half_interval
    for gap in (24, 28):
        phase = np.cos(np.pi*np.arange(220)/gap)
        tick, corr = half_interval(50+30*np.outer(phase,[1,-1,-1,1]))
        assert tick == gap and corr == pytest.approx(-1)
    with pytest.raises(ValueError):
        half_interval(np.zeros((22,4)))
