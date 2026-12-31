"""Case registration cannot change the receiver or release."""
from copy import deepcopy
import pytest

from workbench.research.experiments.go2_airtime_trials import CASES, FRICTION, changed, plans


def inputs():
    return [dict(group='R',path='RFixed',key='W',name=f'full-R-RFixed-W-{i:03d}',
                 r_home=True,repair_home=True,r_receive_mm=40.,heading=0.01*i)
            for i in CASES]


def test_eight_existing_and_four_paired_draws_are_preserved():
    original = inputs()
    before = deepcopy(original)
    base,groups = plans(original)
    assert before == original == base
    assert groups['airtimeDev'] == [dict(c,r_airtime=True,name='catch-'+c['name']) for c in base]
    seen = set()
    extra = groups['airtimeTest']
    assert len(extra)==8
    for i,(case,friction) in enumerate(FRICTION):
        old,new = sorted(extra[2*i:2*i+2],key=lambda c:c.get('r_airtime',False))
        assert changed(old)==new
        assert old['mu']==friction and old['name'].endswith(f'W-{case:03d}')
        assert .99 <= friction <= 1.01 and friction not in seen
        seen.add(friction)


@pytest.mark.parametrize('unexpected',[{'key':'S'},{'r_airtime':False},{'path':'RHome'}])
def test_reject_other_routes(unexpected):
    with pytest.raises(ValueError):
        changed(dict(inputs()[0],**unexpected))


def test_reject_prior_mu():
    with pytest.raises(ValueError):
        plans(inputs()+[dict(name='earlier',mu=FRICTION[0][1])])
