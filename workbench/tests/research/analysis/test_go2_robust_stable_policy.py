from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_robust_stable_context import (
    BRAKE, StablePolicy, ctx, save,
)
from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.analysis.go2_robust_pair_stability import predict


def test_stability_uses_distinct_pairs_after_purge():
    repeated = (1, np.array([1.,1.]), 100.)
    held = [(2, repeated[1], -100.)]
    assert predict([repeated], held) is None
    score, lower, removed = predict([repeated,(3,np.array([1.,0.]),1.)],held)
    assert score[0]>0 and lower[0]==0 and removed==1


def test_new_controller_preserves_walk_and_caches_only_one_option(tmp_path):
    w=np.zeros(ctx.SHAPE)
    w[:,0]=1.
    groups={i:np.stack((w[i],w[i])) for i in BRAKE}
    groups[3][1,0]=-1.
    groups[3][1,6]=2.
    path=tmp_path/'fit.npz'
    save(path,w,w,groups)
    spec=dict(mode='context',path=path,sha256=fingerprint(path))
    p=StablePolicy(spec)
    p.observe(0,0,np.zeros(12),np.zeros(12))
    p.update_support(0,SimpleNamespace(loads=np.ones((1,4))*50),"walk")
    f=np.zeros(len(ctx.FEATURES)-1)
    f[[0,1,4]]=1
    assert p.choose(0,1,f)[1]==ctx.SCALE[1]
    assert p.choose(2,3,f)[1]==0.
    f[6]=1
    assert p.choose(4,3,f)[1]==0.
    p.reset()
    assert p.choose(6,3,f)[1]==ctx.SCALE[3]
    with pytest.raises(ValueError):
        StablePolicy(dict(spec,sha256='0'*64))
    with pytest.raises(ValueError):
        StablePolicy(dict(spec,explore=3))
    with pytest.raises(ValueError):
        ctx.load(path,spec['sha256'])
    groups[3][0,0]=0
    with pytest.raises(ValueError):
        save(tmp_path/'invalid.npz',w,w,groups)


def test_full_consensus_rejects_single_pair_dependency_on_walk(tmp_path):
    w = np.zeros(ctx.SHAPE)
    w[:,0] = 1.
    groups = {i: np.stack((row, row)) for i, row in enumerate(w)}
    groups[1][1,0] = -1.
    path = tmp_path/'all.npz'
    save(path,w,w,groups,full=True)
    policy = StablePolicy(dict(mode='context',path=path,sha256=fingerprint(path)))
    policy.observe(0,0,np.zeros(12),np.zeros(12))
    policy.update_support(0,SimpleNamespace(loads=np.ones((1,4))*50),"walk")
    f = np.zeros(len(ctx.FEATURES)-1)
    f[[0,1,4]] = 1.
    assert policy.full
    assert policy.choose(0,1,f)[1] == 0.
    assert policy.choose(0,2,f)[1] == ctx.SCALE[2]
    assert policy.choose(2,3,f)[1] == ctx.SCALE[3]
    del groups[1]
    with pytest.raises(ValueError):
        save(tmp_path/'missing.npz',w,w,groups,full=True)
