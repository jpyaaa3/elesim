"""Registration and control comparison tests for the post-freeze walking study."""
from collections import Counter

import pytest

from workbench.research.experiments.go2_stability_followup import (
    draws,confirmation,family,EXPECTED,NEW,TREATMENTS,support)
from workbench.research.analysis.go2_stability_followup import choose


def test_secondary_conditions_are_distinct_and_use_one_input_per_pair():
    fresh=list(draws({}))
    assert len({c['mu'] for c in fresh})==32
    assert Counter(map(family,fresh))==NEW
    chosen={k:v[0] for k,v in TREATMENTS.items()}
    confirm=list(confirmation(fresh,chosen))
    assert len(confirm)==64
    for i,c in enumerate(fresh):
        a,b=confirm[2*i:2*i+2]
        assert family(a)==family(b)==family(c)
        assert a['condition']==b['condition']==c['condition']
        assert a['scales']==b['scales']
        for p in ('cmd','n','key','switch','mu','seed','noise_seed','gain','pose','dynamic','push','delay'):
            assert a.get(p)==b.get(p)==c.get(p)
        if family(c)=='pivot':
            assert c['switch'][0][0] not in (210,219)
            assert c['n']==c['switch'][0][0]+200
    with pytest.raises(ValueError):
        support(fresh[0],'history')
    assert not list(confirmation(fresh,{}))


def test_each_branch_is_selected_only_with_strict_paired_improvement():
    trials=[dict(family=branch,mode=mode,condition=i,task_pass=i>0,verified=True,
                 roll=4.,pitch=3.,fault='',final_ticks=110)
            for branch,labels in TREATMENTS.items() for mode in ('base',*labels)
            for i in range(EXPECTED[branch])]
    assert not any(choose(trials).values())
    mirror=[r for r in trials if r['mode']=='mirror']
    mirror[0]['task_pass']=True
    assert choose(trials)['reverse']=='mirror'
    mirror[1]['task_pass']=False
    assert not choose(trials)['reverse']
    mirror[1]['task_pass']=True
    mirror[1]['verified']=False
    assert not choose(trials)['reverse']
    with pytest.raises(ValueError):
        choose(trials[:-1])
