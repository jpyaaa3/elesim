import numpy as np
import pytest

from workbench.research.analysis.go2_robust_switch_retry import history


def trial(n):
    x=np.zeros((n+7,52))
    x[:,6]=.8
    x[:,40::3]=[.05,-.06,-.03,.08]
    x[:,12:16]=[20,80,80,20]
    return dict(robust_feedback=x,rows=np.zeros((n+7,59)),
                rl_clock=np.repeat(np.arange(n+7)[:,None],4,axis=1))


@pytest.mark.parametrize('n,when',[(100,2),(101,None)])
def test_recheck_only_before_first_reduced_reference(n,when):
    raw=trial(n)
    raw['robust_feedback'][n+2:,12:16]=[40,60,60,40]
    assert history(raw,n,np.zeros((4,3)))==(when,6 if when else 0)
    raw['robust_feedback'][n+1:,12:16]=[40,60,60,40]
    raw['robust_feedback'][n+3:,13:15]=0
    assert history(raw,n,np.zeros((4,3)))==(1,4)
    raw['rl_clock'][n+1,1]=n
    with pytest.raises(ValueError):
        history(raw,n,np.zeros((4,3)))


def test_load_share_does_not_override_missing_support():
    raw=trial(100)
    raw['robust_feedback'][:,12:16]=[100,20,20,4]
    assert history(raw,100,np.zeros((4,3)))==(None,0)


def test_recheck_decides_by_new_pair_load_without_changing_original_release():
    raw = trial(100)
    feet = np.zeros((4,3))
    raw['robust_feedback'][101:,12:16] = [60,40,40,60]
    assert history(raw,100,feet,share=True)==(None,0)
    raw['robust_feedback'][102:,12:16] = [50,50,50,50]
    assert history(raw,100,feet,share=True)==(None,0)
    raw['robust_feedback'][102:,12:16] = [41,59,59,41]
    assert history(raw,100,feet,share=True)==(2,6)
    raw['robust_feedback'][100,12:16] = [60,40,40,60]
    assert history(raw,100,feet,share=True)==(0,6)


@pytest.mark.parametrize("fore", [0, 1])
def test_retry_requires_two_bearing_samples_after_cancelled_first_launch(fore):
    from workbench.research.experiments.go2_robust_veto_retry import VetoRetry
    from workbench.research.experiments.go2_robust_routes import LandingLoads
    from workbench.research.analysis.go2_robust_switch_retry import veto_tick

    def simulate(cls):
        rule = cls(impact_decay=True)
        hind = 3-fore
        for i, force in enumerate((0., 14., 0., 35., 17., 15.)):
            sample = np.full(4, 40.)
            sample[hind] = force
            rule.observe(i, i, sample)
            if i:
                rule.allow([hind], fore, int(i in (2,5)))
        return np.asarray(rule.log)

    baseline = simulate(LandingLoads)
    guarded = simulate(VetoRetry)
    assert veto_tick(baseline) == 3
    assert list(guarded[:,7]) == [1,0,0,1,1]
    assert veto_tick(guarded) is None
    from workbench.research.analysis.go2_robust_switch_attribution import lifts
    rows=np.full((6,14),40.)
    rows[:,10+3-fore]=[0.,14.,0.,35.,17.,15.]
    for log,variant in ((baseline,False),(guarded,True)):
        raw=dict(rows=rows,landing_log=log)
        assert len(lifts(raw,veto_retry=variant))==5
        with pytest.raises(ValueError,match="unexplained guard"):
            lifts(raw,veto_retry=not variant)



def test_retry_does_not_count_stale_samples_or_missing_times():
    from workbench.research.experiments.go2_robust_veto_retry import VetoRetry
    rule = VetoRetry(impact_decay=True)
    for k, (stamp, load) in enumerate(((0,12.), (1,14.), (2,0.), (3,35.), (3,35.), (5,17.), (6,16.))):
        rule.observe(k, stamp, [20.,30.,load,40.])
        if k:
            rule.allow([2], 1, int(k==2))
    assert [x[7] for x in rule.log] == [1,0,0,0,0,1]
