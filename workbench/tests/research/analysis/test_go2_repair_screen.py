from copy import deepcopy

import pytest

from workbench.research.analysis.go2_compound_transitions import schedule
from workbench.research.analysis.go2_repair_screen import choose, rank
from workbench.research.experiments.go2_compound_matrix import transitions, reversals, velocity
from workbench.research.experiments.go2_repair_evaluation import handover, paired
from workbench.research.experiments.go2_repair_transfer import schedule as manual
from workbench.research.analysis.go2_compound_score import commanded


def cohort(hits,error):
    return [dict(id=str(i),fault='',first_tilt=-1,home=True,strict=i in hits,
                 error=error,p95=4.) for i in range(16)]


def test_no_trade_of_a_previous_success_for_a_higher_total():
    controls={'B':cohort([],26.),'C':cohort([],25.),'D0':cohort([1],23.),
              'fixed':cohort([1,2],20.),'1216111-guided':cohort(range(2,16),5.)}
    assert choose(controls)[0]=='fixed'
    controls['1216112-plain']=cohort(range(15),6.)
    assert choose(controls)[0]=='1216112-plain'
    with pytest.raises(ValueError):
        rank(controls['B'][:-1],0)


@pytest.mark.parametrize('kind,source,shift',[('T',transitions,1),('flip',reversals,9)])
def test_reserved_schedule_requires_both_registration_and_original_gates(kind,source,shift):
    c=next(row for row in source('D0') if kind=='flip' or row['name'].startswith('T04r'))
    reg={k:v for k,v in c.items() if k not in ('name','path','film')}
    reg.update(condition='N-'+c['name'].replace('-D0-','-'),group=kind,n=c['n']+shift,mu=.987,
               switch=[[t+shift,v] for t,v in c['switch']])
    case,=paired(reg,['D2'],None)
    assert schedule(case,reg)[1][-1]==reg['n']
    with pytest.raises(ValueError):
        schedule(case)
    forged=deepcopy(case)
    forged['mu']=1.
    with pytest.raises(ValueError):
        schedule(forged,reg)
    other=deepcopy(reg)
    other['switch'][0][0]+=1
    with pytest.raises(ValueError):
        schedule({**case,**other},other)


def test_same_otherwise_manually_switched_commands():
    tasks=list(handover())
    assert len(tasks)==len({r['name'] for r in tasks})==12
    for task in tasks:
        u,_=manual(task)
        assert (commanded(task,task['n']+220)==u).all()
        assert (u[0]==velocity(task['key'])).all()
