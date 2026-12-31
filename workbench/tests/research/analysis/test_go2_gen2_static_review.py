import numpy as np
from scipy.spatial.transform import Rotation
import pytest
from workbench.research.analysis.go2_gen2_static_review import metrics
from workbench.research.analysis.go2_gen2_stand_trim import check
from workbench.research.experiments.go2_gen2_stand_trim import StandTrim, inputs
from workbench.tests.research.experiments.test_go2_repair_finish import setup_brake


def test_complete_stand_and_deadline():
    rows=np.zeros((686,59))
    rows[:,0]=np.arange(686)
    rows[586:,9]=1.
    rows[586,5]=1.27
    score=metrics(rows,385,.34)
    assert not score["initial"] and score["terminal_hold"]==100 and score["settled_ms"]==2010
    assert score["deadline_pitch_deg"]==pytest.approx(.93)
    assert metrics(rows[:-1],385,.34)["terminal_hold"]==0
    rows[585,0]=0
    with pytest.raises(ValueError):
        metrics(rows,385,.34)


def test_trim_replay_rejects_one_modified_warm_command():
    s,b=setup_brake()
    s.rpy[0,1]+=.02
    s.rot=Rotation.from_euler("xyz",s.rpy).inv()
    policy=StandTrim(b.ref)
    stand=b.stand.ravel()
    warm=np.array([np.r_[inputs(s),stand+policy.apply(s)] for _ in range(120)])
    z=dict(trim_warm=warm,stand=stand,terminal_trace=[],case="{}",rows=[],stages=[])
    assert check(z,b.ref)["warm_peak"]>0
    warm[-1,-1]+=.0001
    with pytest.raises(AssertionError):
        check(z,b.ref)


def test_trim_replay_separates_fixed_target_actor_and_motor_write():
    s,b=setup_brake()
    stand=b.stand.ravel()
    rows=np.zeros((2,59))
    rows[0,1:4]=s.pos[0]
    rows[0,4:7]=np.rad2deg(s.rpy[0])
    rows[0,10:14]=s.loads[0]
    rows[0,20:32]=s.q[0]
    rows[0,44:56]=s.feet.ravel()
    warm=np.tile(np.r_[inputs(s),stand],(120,1))
    # Reproduce the forward brake through all four placements. A quiet
    # late pitch rate makes its damping overlap entry into position hold.
    from workbench.research.analysis.go2_gen2_last_contact import sample
    rows=np.tile(rows[0],(101,1))
    rows[0,56]=.8
    rows[:,18]=.035
    rows[:,0]=np.arange(len(rows))
    b.damp=2.25
    stages=["cts"]
    trace=np.zeros((99,39))
    for k in range(1,100):
        trace[k-1,0]=k
        trace[k-1,27:]=b.command(sample(rows[k]),np.zeros(12))
        stages.append(b.phase)
    i=stages.index("hold")
    assert np.max(abs(trace[i-1,27:]-stand))>1e-5
    actor=np.zeros((100,50))
    actor[:,0]=np.arange(100)
    actor[1:,1]=1.
    actor[1:,26:38]=trace[:,27:]
    actor[1:,38:]=trace[:,27:]+.001
    writes=np.zeros((100,19))
    writes[:,7:]=actor[:,38:]
    z=dict(trim_warm=warm,stand=stand,terminal_trace=trace,write=writes,rows=rows,
           robust_targets=actor,stages=stages,case='{"event_stop":{"mode":"transfer","damp":2.25}}')
    assert check(z,b.ref)["hold_active"]==0
    writes[i,7:]=stand
    with pytest.raises(AssertionError):
        check(z,b.ref)
    writes[i,7:]=actor[i,38:]
    actor[i,26]+=.001
    with pytest.raises(AssertionError):
        check(z,b.ref)
    actor[i,26]-=.001
    trace[i-1,27:]=stand
    with pytest.raises(AssertionError):
        check(z,b.ref)


@pytest.mark.parametrize("groups",[[],["tip","tip"],["fake"]])
def test_payload_review_rejects_wrong_panel_before_counting(tmp_path,groups):
    from workbench.research.analysis.go2_gen2_static_sensitivity import assess
    with pytest.raises(ValueError):
        assess(tmp_path,tmp_path,"front39",groups)
