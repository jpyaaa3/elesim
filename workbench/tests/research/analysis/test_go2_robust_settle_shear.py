import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_settle_shear import (
    body_feet, LEG_ORDER, proposal, translation)


def sample():
    s = np.zeros(52)
    s[3:6] = [.03,-.06,1.4]
    s[6:8] = [.21,-.15]
    s[12:16] = [41.,70.,52.,31.]
    s[16:28][LEG_ORDER] = np.tile([0.,.8,-1.6],4)
    return s


def test_dissipative_ground_force_zero_body_moment():
    s = sample()
    f,d = translation(s,s)
    arms = Rotation.from_euler('xyz',s[3:6]).apply(body_feet(s[16:28][LEG_ORDER].reshape(4,3)))
    np.testing.assert_allclose(np.cross(arms,f).sum(0),0.,atol=1.e-12)
    assert np.linalg.norm(f,axis=1).max()>0.
    assert np.all(np.linalg.norm(f,axis=1)<=.06*(s[12:16]-7)+1.e-12)
    assert 0.<abs(d).max()<=.0100000001
    assert abs(f.sum(0)[2])<1.e-12 and f.sum(0)@s[6:9]>0.
    # World translation of the robot cannot change the moment arm.
    moved = s.copy()
    moved[40:] += 100.
    np.testing.assert_array_equal(translation(moved,moved)[1],d)


def test_uses_fresh_history_only_and_resets_at_landing():
    x = np.tile(sample(),(5,1))
    clocks = np.tile(np.arange(5)[:,None],(1,4))
    phases = np.array(['place_RL']*3+['settle']*2)
    assert proposal(x,phases,clocks,4)[1].any()
    clocks[4,1] = 3
    assert not proposal(x,phases,clocks,4)[1].any()
    clocks[4,1] = 4
    x[3,12] = 7.
    assert not proposal(x,phases,clocks,4)[1].any()
    x[3] = x[4]
    x[3,6:8] *= -1.
    assert not proposal(x,phases,clocks,4)[1].any()
    x[4,6:8] = .01
    assert not proposal(x,phases,clocks,4)[1].any()


def test_probe_preserves_original_before_deadline_and_clears_on_hold():
    from workbench.research.experiments.go2_robust_settle_shear import SettleProbe
    probe = SettleProbe()
    x = np.tile(sample(), (16,1))
    clocks = np.tile(np.arange(16)[:,None], (1,4))
    phases = ['settle']*14+['hold']*2
    base = np.zeros(12)
    out = [probe.step(k,p,x,phases,clocks,base) for k,p in enumerate(phases)]
    assert all(o is base for o in out[:12]+out[14:])
    assert np.any(out[12])
    np.testing.assert_array_equal(out[12],out[13])
    assert [row[0] for row in probe.log] == [12,13]
