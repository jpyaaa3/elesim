"""The CTS hind probe has no knowledge of the payload, clock of future stops or scene."""
import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_hind_retention as probe


def run(study="retention-plus", leg=1, start=8, drop=12, contact=None, lost=None,
        command=(.8,0.,.8),other=0.,load=21.,initial=.4):
    n=70
    y=np.zeros((n,50))
    y[:,0]=np.arange(n)
    obs=np.zeros((n,52))
    obs[:start,:3]=command
    obs[39:44,:3]=command
    obs[:,14+leg]=load
    obs[:,15-leg]=other
    if contact is not None:
        obs[contact,15-leg]=6.
    if lost is not None:
        obs[lost,14+leg]=7.
    phase=np.where(obs[:,:3].any(1),"walk","decel")
    phase[start+24:39]="transfer"
    y[start+24:39,1]=1.
    base=np.zeros((n,12))
    base[:drop,10+leg]=initial
    base[39:48,10+leg]=.5
    controller=probe.HindRetention(study)
    for k,row in enumerate(y):
        a=controller.apply(k,phase[k],bool(row[1]),obs[k],base[k],row[14:26])
        row[26:38]=base[k]+a
    return dict(robust_feedback=obs,robust_phase=phase,robust_targets=y,cts_swing_base=base,
                cts_swing_extra=np.stack(controller.log),cts_swing_step=np.stack(controller.steps))


@pytest.mark.parametrize("leg",[0,1])
@pytest.mark.parametrize("study,sign",probe.SIGNS.items())
def test_bounded_mirrored_release_and_authenticated_replay(leg,study,sign):
    z=run(study,leg)
    a=z["cts_swing_extra"]
    np.testing.assert_array_equal(a[::2],a[1::2])
    assert not np.delete(a,10+leg,axis=1).any()
    r=a[::2,10+leg]*sign
    np.testing.assert_allclose(r[6:15],[.009,.018,.027,.036,.036,.027,.018,.009,0.],atol=1.e-12)
    assert not r[:6].any() and not r[15:].any()
    cfg=(study,set(range(16)))
    case={"scene":3,"split":"screen"}
    probe.verify(case,z,cfg)
    z["cts_swing_step"][18,leg]+=.001
    with pytest.raises(ValueError,match="replay"):
        probe.verify(case,z,cfg)


@pytest.mark.parametrize("change",[dict(command=(0.,.35,.8)),dict(command=(-.8,0.,-.8)),
                                    dict(command=(.8,0.,0.)),dict(load=7.),dict(other=5.1),
                                    dict(initial=0.),dict(drop=20),dict(lost=11)])
def test_ineligible_or_late_support_is_never_replaced(change):
    assert not run(**change)["cts_swing_extra"].any()


@pytest.mark.parametrize("change",[dict(contact=15),dict(lost=15)])
def test_odd_contact_latches_then_releases_on_control_updates(change):
    a=run(**change)["cts_swing_extra"][:,11]
    np.testing.assert_allclose(a[14:19],[.018,.018,.009,.009,0.],atol=1.e-12)
    assert not a[20:].any()


def test_joint_torque_clock_and_individual_rate_budget():
    obs=np.zeros(52)
    obs[26:28]=[-1.6,-1.1]
    obs[38:40]=[.5,-.75]
    b=np.zeros(12)
    b[10:]=[-1.1,-1.4]
    np.testing.assert_allclose(probe.calf_demand(obs,b),[9.75,-5.625])
    assert probe.next_extra(0.,.008,0.,.05)==pytest.approx(.002)
    assert probe.next_extra(.033,.006,.037,.1)==pytest.approx(.034)
    assert probe.next_extra(-.033,-.006,-.037,-.1)==pytest.approx(-.034)
    assert run(start=9,drop=18,initial=.002)["cts_swing_extra"][18,11]==pytest.approx(.002)


def test_unapproved_paths_rejected():
    for extra in (dict(physical=True),dict(scene=16),dict(split="train"),dict(ablate=True)):
        with pytest.raises(ValueError,match="unregistered"):
            probe.verify({"scene":0,"split":"screen",**extra},{},("retention-plus",set(range(16))))
