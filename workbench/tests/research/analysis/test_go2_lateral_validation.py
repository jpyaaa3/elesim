"""Independent random-walk follow-ups cannot reuse a draw or hide a lost control."""
import json
from pathlib import Path

import pytest

from workbench.research.analysis.go2_lateral_validation import choose, lateral, forward


@pytest.mark.parametrize("study", [forward,lateral])
def test_development_and_confirmation_are_paired(study):
    if study is forward:
        draws=list(study.draws({}))
    else:
        draws=list(study.draws({}))+list(study.mass_draws())
    assert len(draws)==8*len(study.KEYS)
    assert len({d['condition'] for d in draws})==len({d['mu'] for d in draws})==len(draws)
    for group in ('X1','X2','H3','H4'):
        for key in study.KEYS:
            assert sorted(d['delay'] for d in draws if (d['domain'],d['key'])==(group,key))==[1,2]
    expected=json.loads(json.dumps(draws))
    for mode in study.MODES:
        pairs=list(study.confirmation(draws,mode))
        for j,c in enumerate(draws):
            group=pairs[2*j:2*j+2]
            assert {study.policy(d) for d in group}=={'base',mode}
            for d in group:
                assert all(d[k]==v for k,v in c.items())
                assert not d.get('correction')
                if c['dynamic']:
                    assert d['release_arm_servo']
        assert draws==expected
    with pytest.raises(ValueError):
        list(study.confirmation(draws,None))


@pytest.mark.parametrize("study", [forward,lateral])
def test_strict_improvement_only(study):
    labels=['base',*study.MODES]
    n=4*len(study.KEYS)
    groups=[[dict(condition=str(i),policy=p,task_pass=i!=0,fault='',roll=3.,pitch=2.,
                  final_ticks=130,verified=True) for i in range(n)] for p in labels]
    def selected():
        return choose([r for g in groups for r in g],study)
    assert selected() is None
    groups[1][0]['task_pass']=True
    assert selected()==labels[1]
    groups[1][1]['task_pass']=False
    assert selected() is None
    groups[2][0].update(task_pass=True,verified=False)
    assert selected() is None
    groups[3][0].update(task_pass=True,roll=10.001)
    assert selected() is None
    groups[3][0].update(roll=9,fault='fall')
    assert selected() is None
    groups[1][0]['condition']='not registered'
    with pytest.raises(ValueError):
        selected()
    groups[0].pop()
    with pytest.raises(ValueError):
        selected()


def test_input_plans_are_immutable(tmp_path: Path):
    f=tmp_path/'pair.json'
    lateral.save_once(f,[{'name':'case'}])
    lateral.save_once(f,[{'name':'case'}])
    with pytest.raises(ValueError):
        lateral.save_once(f,[{'name':'other'}])
