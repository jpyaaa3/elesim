import pytest
from workbench.research.analysis.go2_robust_repeat_public import condition, summarize


def fixture():
    return [dict(condition=i,parent=f'xc0{j}',previous_pass=i<15,
                 off_state=str(i),off_write='same',
                 scores={k:dict(passed=i<cut) for k,cut in
                         [('fitted',16),('off',14),('duration',17)]},
                 duration=dict(applied=False),refit=dict(applied=i<4),learned=dict(applied=True))
            for i in range(20) for j in range(1,5)]


def test_condition_excludes_only_actor_and_name():
    c=dict(name='one',robust={'path':'a'},key='WE',delay=2)
    assert condition(c)==condition(dict(c,name='two',robust={'path':'b'}))
    assert condition(c)!=condition(dict(c,delay=1))


def test_same_physics_with_distinct_contrasts():
    out=summarize(fixture())
    for result in out.values():
        assert result['off']==dict(passed=14,wins=2,losses=0)
        assert result['duration']==dict(passed=17,wins=0,losses=1)
        assert result['prior']==dict(passed=15,wins=1,losses=0)
        assert result['refit_effects']==4


@pytest.mark.parametrize('key',['parent','off_write','off_state','condition'])
def test_cannot_swap_off_pair(key):
    rows=fixture()
    rows[0][key]='different'
    with pytest.raises(ValueError):
        summarize(rows)
