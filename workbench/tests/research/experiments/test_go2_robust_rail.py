from types import SimpleNamespace as NS
import numpy as np
import pytest

from workbench.research.experiments import go2_robust_rail as rail


def test_knots_and_physical_reference():
    pos=np.stack([rail.trajectory(k) for k in range(871)])
    np.testing.assert_allclose(pos[list(rail.KNOTS)],rail.POSES,atol=1.e-14)
    assert np.all(pos[650:]==rail.domains.HOME)
    assert np.ptp(pos[:,0])==pytest.approx(.108)
    assert np.abs(np.diff(pos,axis=0)*100).max()<3.
    for i,j in zip(rail.KNOTS,rail.KNOTS[1:]):
        delta=pos[j]-pos[i]
        ratio=(pos[i:j+1]-pos[i])@delta/(delta@delta)
        np.testing.assert_allclose(pos[i:j+1],pos[i]+np.outer(ratio,delta),atol=1.e-12)
        assert (np.diff(ratio)>0.).all()


def test_encoder_sign_and_home():
    np.testing.assert_allclose(rail.inputs(-.12,0.),[0.,0.])
    np.testing.assert_allclose(rail.inputs(-.06,.125),[.5,.5])
    np.testing.assert_allclose(rail.inputs(-.06,-.125),[.5,-.5])
    with pytest.raises(ValueError):
        rail.inputs(np.nan,0.)


def test_schema_isolation(tmp_path):
    c=rail.ctx
    original=(c.ContextPolicy,c.VERSION,c.FEATURES,c.SHAPE,rail.domains.arm_target)
    with rail.active():
        w=np.zeros(c.SHAPE)
        w[1,-6:-4]=[1.,2.]
        path=tmp_path/'study.npz'
        digest=c.save(path,w,np.zeros_like(w))
        policy=c.ContextPolicy(dict(mode='context',path=path,sha256=digest))
        q=np.zeros(12)
        v=q.copy()
        q[0],v[0]=-.06,-.125
        policy.observe(0,0,q,v,stamps=[0]*4)
        policy.last=np.array([.8,0.,.8])
        policy.seen=set()
        sample=NS(loads=np.full((1,4),30.),omega=np.zeros((1,3)),rpy=np.zeros((1,3)))
        f=policy.features(0,sample,1)
        np.testing.assert_allclose(f[-5:-3],[.5,-.5])
        assert policy.choose(0,1,f)[1]==0.
        with pytest.raises(RuntimeError):
            with rail.active():
                pass
    assert original==(c.ContextPolicy,c.VERSION,c.FEATURES,c.SHAPE,rail.domains.arm_target)
    with pytest.raises(ValueError):
        c.load(path,digest)


def test_no_uncertified_sweep():
    with pytest.raises(ValueError):
        rail.arm_target(dict(split='train',dynamic=True,release_arm_servo=True,
                             arm_diagnostics=True,n=650,rail_certificate={}),0)


def test_physics_float32_report_is_json_serializable():
    import json
    from workbench.research.analysis.go2_robust_rail import measured

    positions = np.zeros((2, 12), dtype=np.float32)
    positions[:, 0] = (-.12, -.012)
    positions[1, 1] = np.pi / 2
    raw = dict(arm_measured=positions, domain_live_links='{"node0": 1.5}',
               e2_names=["node0"], domain_mass=19., rl_sensors=np.zeros((1, 15)),
               rl_clock=np.zeros((1, 3)), rl_options=np.zeros((1, 8)))
    raw["rl_options"][0, -6] = 1.
    report = json.loads(json.dumps(measured(raw), allow_nan=False))
    assert report["range_mm"] == pytest.approx(108.)
    assert report["roll_range_deg"] == pytest.approx(90.)
