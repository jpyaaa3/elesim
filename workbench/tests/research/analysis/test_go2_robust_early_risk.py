import numpy as np
from workbench.research.analysis.go2_robust_early_risk import features, fit, predict, ranking
from workbench.research.analysis.go2_robust_early_screen import summarize


def test_causal_and_mirrored():
    obs=np.random.default_rng(15).normal(size=(40,52))
    clock=np.repeat(np.arange(40)[:,None],4,axis=1)
    before=features(obs,clock,12)
    obs[13:]=np.nan
    obs[:,[3,5,7,9,11]]*=-1
    obs[:,12:16]=obs[:,[13,12,15,14]]
    np.testing.assert_allclose(features(obs,clock,12),before)


def test_ranking_handles_ties_and_constant_inputs():
    x=np.column_stack(([0.,1.,1.,2.],np.ones(4)))
    y=np.array([False,False,True,True])
    scores=predict(fit(x,y),x)
    assert ranking(scores,y)['auc']==.875


def test_screen_counts_pairs_only_once():
    r=dict(alert=True,off_failed=False,on_failed=True,either_failed=True,score=.7)
    s=summarize([r])
    assert s['pairs']==1 and s['off_failed']['false_alarm']==1
    assert s['either_failed']['detected']==1 and s['either_failed']['auc'] is None
