import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_deadline_rail_mass import estimate, signals


def motion(yaw, pitch, scale):
    r = np.zeros((181,59))
    r[:,1:4] = (1.5, -2., .3)
    r[:,5:7] = (pitch, yaw)
    angle = np.deg2rad(yaw)
    feet = r[:,44:56].reshape(-1,4,3)
    feet[:] = r[:,None,1:4]+scale*np.array([np.cos(angle), np.sin(angle), -.1])
    return r


def test_local_frame_and_unseen_midpoint():
    a,b,c = motion(-60,2,.1),motion(5,4,.2),motion(105,6,.3)
    result = estimate(a,b,c)
    assert result["blend"]["foot_mm"] < 1e-10
    assert result["blend"]["pitch_deg"] == 0.
    assert result["empty"]["foot_mm"] == pytest.approx(np.sqrt(10100))
    assert result["heavy"]["pitch_deg"] == 2.


def test_short_or_corrupt():
    r=motion(0,0,.1)
    with pytest.raises(ValueError):
        signals(r[:180])
    r[24,52]=np.nan
    with pytest.raises(ValueError):
        signals(r)


def test_load_estimate_before_start():
    from workbench.research.analysis.go2_gen2_deadline_rail_mass import departure_observation, load_weight
    r = np.zeros((120,52))
    def stance(n):
        r[-20:,6:10] = np.array([.34,.34,.16,.16])*n
        return departure_observation(r)
    a,b,c = [stance(n) for n in (190.,195.,200.)]
    assert c["rear_ready"]
    assert load_weight(a,b,c)==pytest.approx(.5)
    assert load_weight(b,a,c) is None
    assert load_weight(a,b,a) is None
    r[-1,10] = .1
    assert departure_observation(r) is None
    r[-1,10]=0.
    r[-1,9]=0.
    assert departure_observation(r) is None
    with pytest.raises(ValueError):
        departure_observation(r[:-1])


def test_initial_hind_assist_is_local_and_bounded():
    from workbench.research.analysis.go2_gen2_deadline_late_hind import initial_delta
    for i in (2,3):
        d=initial_delta(np.zeros(52),i).reshape(4,3)
        assert 0 < np.max(abs(d[i])) <= .035
        assert not np.delete(d,i,axis=0).any()
    with pytest.raises(ValueError):
        initial_delta(np.zeros(52),0)


def test_rebound_needs_four_bearing_feet_twice_and_small_gap():
    from workbench.research.analysis.go2_gen2_deadline_post_contact import events
    f = np.zeros((572,52))
    f[560:,12:16] = 20.
    f[[561,564,566,571],15] = 5.
    f[564,51] = .01
    f[566,51] = .009
    # Joint rates must not be mistaken for foot centre heights.
    f[:,30] = .5
    z = dict(rows=np.zeros((573,59)), robust_phase=np.array(['walk']*560+['settle']*10+['hold']*2),
             robust_feedback=f)
    assert events(z)==dict(settle=560,hold=570,confirmed=563,rebound=566,
                           unloading_ticks=3,rear_edges=[0,6])
    f[:,12]=0.
    assert events(z)['rebound'] is None


def test_reach_reduces_only_after_rebound_and_never_adds():
    from workbench.research.support.go2_gen2_deadline_settle_span import Reach
    rule=Reach()
    raw=np.array([0.,.003,.010,.015])
    for load, gap in ((5.,0.), (10.,0.), (10.,0.), (5.,.010)):
        np.testing.assert_array_equal(rule.limit(load,gap,raw),raw)
    np.testing.assert_allclose(rule.limit(5.,.001,raw),[0.,.003,.008,.013])
    np.testing.assert_allclose(rule.limit(6.,.001,raw),[0.,.003,.006,.011])
    np.testing.assert_array_equal(rule.limit(5.,0.,raw*0),raw*0)
