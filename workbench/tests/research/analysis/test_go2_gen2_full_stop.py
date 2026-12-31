import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_full_stop import admission
from workbench.research.experiments.go2_gen2_restart_clock import restart_clock, next_stop
from workbench.research.experiments.go2_gen2_terminal import Terminal


def fixture():
    c=dict(gen2_restart="stand",gen2_terminal="angular135",path="D2",n=760,tail=300,
           event_stop=True,switch=[[300,[0.,0.,0.]],[520,[.8,0.,.8]]],scales=[1.,1.,1.])
    r=np.zeros((1061,59))
    r[:300,56:59]=r[520:760,56:59]=[.8,0.,.8]
    r[410:521,9]=1.
    log=np.zeros((1060,6))
    log[:,0]=np.arange(1060)
    log[:,1]=-1
    log[300:520,1]=np.arange(220)
    log[760:,1]=np.arange(300)
    log[::2,2]=1
    log[:,3:]=r[:-1,56:59]
    return c,r,log,np.zeros((1060,19))


def test_restart_is_timed_from_the_request():
    c,r,log,w=fixture()
    assert admission(c,r,log,w)["restarted_on_time"]
    log[520:522,1:3]=[[220,0],[221,0]]
    log[520:522,3:]=0
    r[521:523,9]=1.
    x=admission(c,r,log,w)
    assert not x["restarted_on_time"] and x["dispatch"]["blocked"]==2


def test_guard_requires_complete_stop_and_fresh_history():
    c,r,log,w=fixture()
    r[517,9]=0
    with pytest.raises(ValueError,match="unconfirmed"):
        admission(c,r,log,w)
    c["switch"][1][0]-=2
    with pytest.raises(ValueError):
        restart_clock(c)
    term=Terminal("angular135")
    term.trace.append(1)
    term.observer.age=12
    term=next_stop(term,"angular135")
    assert term.trace==[1] and term.observer.age==0


def test_early_false_stand_is_not_a_confirmation():
    from workbench.research.analysis.go2_robust_acceptance_trials import movement
    from workbench.research.support.go2_gen2_criteria import RANDOM
    c,r,log,w=fixture()
    c.update(dynamic=True,key="WQ")
    r[350:354,9]=1
    r[410:421,9]=0
    assert admission(c,r,log,w)["restarted_on_time"]
    ready=r[:,9].astype(bool)
    stats,issues=movement(r,c,ready,rules=RANDOM)
    assert stats["intermediate_stops"][0]["confirmed_tick"]==125
    assert not any("stand_revoked" in reason for tick,reason in issues)
    r[354,9]=1
    assert not admission(c,r,log,w)["restarted_on_time"]
    assert (355,"stand_revoked") in movement(r,c,r[:,9].astype(bool),rules=RANDOM)[1]
    r[350:355,9]=0
    r[421,9]=0
    assert (421,"home100") in admission(c,r,log,w)["issues"]
    with pytest.raises(ValueError):
        RANDOM.stand(r[301:521,9].astype(bool).tolist(),300)
