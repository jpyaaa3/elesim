import numpy as np
import pytest
from workbench.research.analysis.go2_gen2_credit import realized, stats


def test_clipping_before_counting_and_separate_units():
    rows=np.zeros((7,59))
    t=np.zeros((6,50))
    t[4:,1]=1.
    t[:,38]=.01
    rows[0,20]=-2.
    result=realized(rows,t,2)
    assert result["walk"]["active"]==1
    assert result["decel"]["active"]==2
    assert result["walk"]["peak"]==pytest.approx(.2)
    assert result["landing"]["peak"]==pytest.approx(.01)
    t[0,1]=1.
    with pytest.raises(ValueError):
        realized(rows,t,2)


def test_failed_pairs_not_in_continuous_deltas():
    a=dict(passed=True,tracking_error=2.,stable_tick=100,unloaded_ms=0,
           brake_slip_mm=9.,brake_peak_mm=12.,brake_net_deg=.1)
    b=dict(passed=False)
    x=stats(dict(p=a,q=a,r=b),dict(p=dict(a,stable_tick=110),q=b,r=a))
    assert x["lost"]==["r"] and x["recovered"]==["q"] and x["common"]==1
    assert x["median_delta"]["stable_tick"]==-10


def test_folds_mirror_but_preserves_actual_command():
    from workbench.research.analysis.go2_gen2_stage_one import signature
    a = dict(key="WQ",n=420,switch=[[160,[.8,0.,0.]]])
    b = dict(a,key="WE",name="different")
    assert signature(a)==signature(b)
    assert signature(a)!=signature(dict(a,cmd=[.4,0.,.8]))
    assert signature(a)!=signature(dict(a,n=430))


def test_contribution_rejects_lost_success():
    from workbench.research.analysis.go2_gen2_stage_one import contribution
    rows=dict(dr1={"scene":dict(passed=False)},off1={"scene":dict(passed=True)},
              base={"scene":dict(passed=False)},nom1={"scene":dict(passed=False)})
    with pytest.raises(ValueError,match="lost control"):
        contribution(rows,1)


def test_restart_separates_midroute_stand_and_delayed_cts_from_cruise():
    rows=np.zeros((13,59))
    rows[:2,56]=rows[6:10,56]=.8
    targets=np.zeros((12,50))
    targets[4:8,1]=targets[11,1]=1.
    targets[6,38]=.01
    dispatch=np.zeros((12,6))
    dispatch[:,0]=np.arange(12)
    dispatch[:,1]=[-1,-1,0,1,2,3,4,5,-1,-1,0,1]
    metrics=realized(rows,targets,10,dispatch=dispatch)
    assert [metrics[k]["ticks"] for k in ("walk","decel","landing")]==[4,3,5]
    assert metrics["landing"]["active"]==1 and not metrics["walk"]["active"]
    targets[8,1]=1.
    with pytest.raises(ValueError,match="position mode"):
        realized(rows,targets,10,dispatch=dispatch)
    with pytest.raises(ValueError,match="dispatch timeline"):
        realized(rows,targets,10,dispatch=dispatch[:-1])
