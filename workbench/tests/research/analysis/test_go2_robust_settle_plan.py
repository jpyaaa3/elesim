from collections import Counter
import numpy as np
import pytest

from workbench.research.analysis.go2_robust_settle_refit import unchanged
from workbench.research.experiments.go2_robust_context import SHAPE,_validate
from workbench.research.experiments.go2_robust_settle_plan import (
    BUDGET, SEEDS, MIRRORS, FAMILIES, schedule)


def test_full_cross_without_repeated_nominal_clocks():
    prior=set()
    for seed in SEEDS:
        clocks=[]
        for randomized in (False,True):
            rows=schedule(seed,randomized,'a'*64,{'mock':True},{})
            assert len(rows)==len({r['name'] for r in rows})==256
            assert sum(r['n']+r['tail'] for r in rows[:128])==BUDGET
            assert len({c['robust']['noise'] for c in rows})==128
            for a,b in zip(rows[::2],rows[1::2],strict=True):
                _validate(a['robust'])
                assert a['robust']['explore']==5 and a['split']=='train'
                assert b==dict(a,name=b['name'],robust=dict(a['robust'],sign=-1))
            assert Counter((x['key'],x['family']) for x in rows[:128:2])==Counter({
                (key,family):2 for mirror in MIRRORS for key in mirror for family in FAMILIES})
            clocks.append([(x['key'],x['n'],x['seed'],x['noise_seed']) for x in rows])
        assert clocks[0]==clocks[1]
        unique={t[:2] for t in clocks[0][:128]}
        assert len(unique)==64 and not (unique&prior)
        prior.update(unique)


@pytest.mark.parametrize('index',[0,1])
def test_only_settle_actor_and_critic_can_change(index):
    old=(np.zeros(SHAPE),np.zeros(SHAPE))
    current=tuple(x.copy() for x in old)
    current[index][5,0]=.1
    unchanged(old,current)
    current[index][4,0]=.1
    with pytest.raises(ValueError,match='unrelated'):
        unchanged(old,current)
