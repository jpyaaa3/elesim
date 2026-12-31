"""The receiving leg is fixed by measured loads, never by label or turning direction."""
import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_hind_receive as probe
from workbench.research.support.go2_gen2_deadline_compress import vertical_jacobian


def data(study="receive-down", leg=2, start=6, contact=None, command=(.8,0.,.8), weak=0., rising=False):
    y=np.zeros((48,50))
    y[:,0]=np.arange(len(y))
    phases=np.full(len(y),"decel",dtype="U10")
    phases[:start]="walk"
    phases[start+24:]="transfer"
    y[start+24:,1]=1.
    obs=np.zeros((len(y),52))
    obs[:start,:3]=command
    obs[:,16:28]=np.repeat([0.,.9,-1.6],4)
    obs[:,12+leg]=weak
    if weak:
        obs[:start,12+leg]=weak+(-1 if rising else 3)
        obs[start+1:,12+leg]=0.
    obs[:,12+5-leg]=45.
    obs[:,12+leg-2]=60.
    if contact is not None:
        obs[contact,12+leg]=6.
    base=obs[:,16:28].copy()
    p=probe.HindReceive(study)
    for k,row in enumerate(y):
        a=p.apply(k,phases[k],bool(row[1]),obs[k],base[k],row[14:26])
        row[26:38]=base[k]+a
    return dict(robust_feedback=obs,robust_phase=phases,robust_targets=y,cts_swing_base=base,
                cts_swing_extra=np.stack(p.log),cts_swing_step=np.stack(p.steps))


@pytest.mark.parametrize("leg",[2,3])
@pytest.mark.parametrize("study,sign",probe.SIGNS.items())
@pytest.mark.parametrize("start",[6,7])
def test_gradient_clock_and_replay(leg,study,sign,start):
    sample=np.random.default_rng(300+leg).normal(size=52)
    np.testing.assert_allclose(probe.height_gradient(sample,leg),vertical_jacobian(sample)[:,leg])
    z=data(study,leg,start)
    a=z["cts_swing_extra"]
    first=start+start%2
    assert np.flatnonzero(a.any(axis=1))[0]==first
    assert not np.delete(a,[leg,leg+4,leg+8],axis=1).any()
    assert not a[start+22:].any()
    assert np.max(abs(a))==pytest.approx(.036)
    np.testing.assert_array_equal(a[::2],a[1::2])
    assert np.max(abs(np.diff(a,axis=0)))<.00900001
    assert sign*(probe.height_gradient(z["robust_feedback"][first],leg)@a[first,leg::4])<0.
    case={"scene":1,"split":"screen"}
    cfg=study,set(range(16))
    probe.verify(case,z,cfg)
    z["cts_swing_extra"][first,leg]+=.01
    with pytest.raises(ValueError,match="replay"):
        probe.verify(case,z,cfg)


def test_first_falling_sample_and_subframe_reload():
    original=data(weak=15.)["cts_swing_extra"]
    rising=data(weak=15.,rising=True)["cts_swing_extra"]
    assert original[6].any() and not rising[6].any()
    assert rising[8].any()
    contact=data(contact=11)["cts_swing_extra"]
    assert np.max(abs(contact[12]))<np.max(abs(contact[10]))
    assert not contact[16:].any()


@pytest.mark.parametrize("cmd",[(0.,.35,.8),(-.8,0.,.8),(.8,0.,0.)])
def test_other_incoming_commands_remain_unchanged(cmd):
    assert not data(command=cmd)["cts_swing_extra"].any()


def test_support_and_combined_limits():
    assert probe.receiver([60,0,10,7],[60,0,0,10]) is None
    assert probe.receiver([60,0,10,45],[60,0,6,45])==2
    assert probe.receiver([60,0,10,45],[60,0,11,45]) is None
    old=np.array([.033,0.,-.033])
    learned=np.array([.006,.008,-.006])
    want=np.array([.036,.036,-.036])
    result=probe.within_budget(old,learned,old,want)
    np.testing.assert_allclose(result,[.034,.002,-.034])
