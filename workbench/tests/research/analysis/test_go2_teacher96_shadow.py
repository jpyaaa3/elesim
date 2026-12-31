import numpy as np
import pytest

torch = pytest.importorskip("torch")
from workbench.research.analysis import go2_teacher96_shadow as shadow


def trace(n=77):
    records=np.zeros((n+1,59))
    records[:,10:14]=45.
    sensors=np.zeros((n,26))
    sensors[:,0]=sensors[:,1]=np.arange(n)
    fb=np.zeros((n,52))
    fb[:,12:16]=45.
    return dict(case='{"domain":"gen2-arm"}',rows=records,rl_sensors=sensors,
                robust_feedback=fb,robust_phase=np.full(n,"walk"))


def test_no_future_and_no_residual_even_when_six_channels_enabled():
    d=trace()
    old,mask=shadow.observations(d)
    d["rl_sensors"][64:,6]=.1
    new,_=shadow.observations(d)
    assert torch.equal(old[:,:64],new[:,:64]) and not torch.equal(old,new)
    p=shadow.student.Student(approved=np.arange(9)<6)
    report=shadow.replay(p,old,mask)
    assert report["mask_ticks"]==38 and report["nonzero"]==0
    assert report["ticks"]==77 and report["max_abs"]<=3.e-6
    with torch.no_grad():
        p.actor.bias[0]=1.
    with pytest.raises(ValueError,match="initialization"):
        shadow.replay(p,old,mask)


def test_observations_reject_unknown_clocks():
    d=trace()
    d["rl_sensors"][1,1]=0
    with pytest.raises(ValueError,match="synchronous"):
        shadow.observations(d)
    d=trace()
    d["rows"][10,20]=.01
    with pytest.raises(ValueError,match="mapping"):
        shadow.observations(d)


def test_stream_student_reconstructs_observations_without_new_outputs():
    from hashlib import sha256
    from types import SimpleNamespace
    from workbench.research.experiments.go2_teacher96_zero import StudentProbe
    from workbench.research.experiments.go2_teacher96_action import target_row
    d=trace()
    offline,mask=shadow.observations(d)
    probe=StudentProbe(dict(end_exclusive=len(d["robust_phase"])))
    sample=SimpleNamespace(pos=np.zeros((1,3)))
    for k,obs in enumerate(d["robust_feedback"]):
        probe.observe_arm(k,d["rl_sensors"][k])
        row=target_row(k,0,np.zeros(12),np.ones(12),np.zeros(12))
        output,delta=probe.decide(k,sample,obs,"walk",row,np.zeros(12))
        assert np.array_equal(output,np.ones(12)) and not delta.any()
    assert probe.permitted==int(mask.any(dim=2).sum())
    assert probe.hash.hexdigest()==sha256(offline.numpy().tobytes()).hexdigest()
    with pytest.raises(ValueError,match="clock"):
        probe.observe_arm(99,d["rl_sensors"][-1])
