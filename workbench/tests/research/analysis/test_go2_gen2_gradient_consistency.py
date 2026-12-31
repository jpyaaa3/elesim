import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_gradient_consistency import before_release, consistency
from workbench.research.experiments.go2_gen2_actor import SHAPE


def pair(noise, gain):
    rows=[]
    for sign in (1,-1):
        c=dict(name=str(noise),n=2,tail=1,robust=dict(noise=noise,sign=sign))
        o=np.zeros((1,7+SHAPE[1]))
        o[0,[1,2,4,7]]=[2,sign*.12,.12,1.]
        reward=sign*np.array([0.,gain,2.])
        r=np.array([reward.sum()])
        rows.append((c,dict(reward=reward,empty=False,options=o,advantage=r,returns=r,
                            start=np.array([0]),failure=[False],timeout=[False])))
    return rows


def test_scene_pair_is_excluded_and_suffix_isolated():
    batch=pair(10,1.)+pair(11,-1.)
    w=np.zeros(SHAPE)
    trimmed=before_release(batch)
    for data,sign in ((batch,1),(trimmed,-1)):
        out=consistency(data,w,w)
        assert len(out)==2
        assert all(r["alignment"]["translate"]==pytest.approx(sign) for r in out)
    assert batch[0][1]["reward"][-1]==2
    assert trimmed[0][1]["reward"][-1]==0
    with pytest.raises(ValueError):
        consistency(batch[:-1],w,w)
    batch[0][1]["failure"]=[True]
    with pytest.raises(ValueError):
        before_release(batch)
