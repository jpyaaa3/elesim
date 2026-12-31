"""Compression only on the actual first forward-turn brake using delivered signals."""
import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_compress as compression
from workbench.research.analysis.go2_gen2_deadline_hind_height import feet


def run(study="compress-plus",start=10,speed=.16,loss=23,command=(.8,0.,-.8),
        loads=(40.,0.,0.,40.),rise=0):
    size=72
    obs=np.zeros((size,52))
    obs[:,16:28]=[.1,-.1,.1,-.1,.8,.8,.9,.9,-1.5,-1.5,-1.6,-1.6]
    obs[rise:,8]=speed
    obs[:start,:3]=command
    obs[38:45,:3]=(.8,0.,.8)
    obs[:,12:16]=loads
    obs[loss:40,14:16]=0.
    y=np.zeros((size,50))
    y[:,0]=np.arange(size)
    y[14:22,14:26]=.004
    y[34:38,1]=1.
    phase=np.where(obs[:,:3].any(1),"walk","decel")
    phase[34:38]="transfer"
    probe=compression.Compress(study)
    for k,x in enumerate(obs):
        delta=probe.apply(k,phase[k],bool(y[k,1]),x,x[16:28],y[k,14:26])
        y[k,26:38]=x[16:28]+delta
        y[k,38:50]=y[k,26:38]+y[k,14:26]
    return dict(robust_feedback=obs,robust_phase=phase,robust_targets=y,
                cts_swing_extra=np.stack(probe.log),cts_swing_base=np.stack(probe.bases),
                cts_swing_step=np.stack(probe.steps))


@pytest.mark.parametrize("study,sign",compression.SIGNS.items())
@pytest.mark.parametrize("start",[9,10])
def test_clock_sign_release_and_actor(study,sign,start):
    z=run(study,start)
    delta=z["cts_swing_extra"]
    combined=delta+z["robust_targets"][:,14:26]
    assert np.all(z["cts_swing_step"][10]*sign>0.)
    assert np.max(abs(combined))<=.04
    assert np.max(abs(np.diff(combined,axis=0)))<=.010000000001
    assert np.max(abs(np.diff(delta,axis=0)))<=.008000000001
    np.testing.assert_array_equal(combined[::2],combined[1::2])
    assert not delta[:10].any() and not delta[32:].any()
    assert not delta.reshape(-1,3,4)[:,:,[1,2]].any()
    compression.verify(dict(scene=1,split="screen"),z,(study,set(range(16))))
    z["cts_swing_step"][12,0]+=.0001
    with pytest.raises(ValueError,match="unverified"):
        compression.verify(dict(scene=1,split="screen"),z,(study,set(range(16))))


@pytest.mark.parametrize("change",[dict(command=(.8,0.,0.)),dict(command=(.8,.3,.8)),
                                    dict(command=(-.8,0.,.8)),dict(speed=0.),dict(speed=-.1),
                                    dict(loads=(7.,6.,30.,50.)),dict(rise=18),dict(loss=10)])
def test_no_activation(change):
    assert not run(**change)["cts_swing_extra"].any()


def test_first_two_rising_samples_at_last_opportunity():
    z=run(rise=17)
    assert np.flatnonzero(z["cts_swing_extra"].any(1))[0]==18


def test_analytic_vertical_direction_matches_collision_geometry():
    rng=np.random.default_rng(1218)
    for _ in range(20):
        row=rng.normal(size=52)
        angles=row[16:28].reshape(3,4).T
        r,p=row[3:5]
        up=np.array([-np.sin(p),np.sin(r)*np.cos(p),np.cos(r)*np.cos(p)])
        numeric=np.stack([(feet(angles+d)-feet(angles-d))@up/(2.e-6) for d in np.eye(3)*1.e-6])
        np.testing.assert_allclose(compression.vertical_jacobian(row),numeric,rtol=0.,atol=2.e-10)


def test_reject_real_or_unregistered_trials():
    for case in (dict(scene=1,split="screen",physical=True),dict(scene=18,split="screen"),
                 dict(scene=1,split="train"),dict(scene=1,split="screen",ablate=True)):
        with pytest.raises(ValueError,match="unregistered"):
            compression.verify(case,{},("compress-plus",set(range(16))))
