from pathlib import Path
import subprocess
import runpy
import pytest
import numpy as np

from workbench.research.experiments import go2_compound_trial
from workbench.research.experiments.go2_robust_tripod_order import margins, select


def test_exposed_only(tmp_path):
    source = Path(go2_compound_trial.__file__)
    dest = tmp_path/source.name
    subprocess.run(['patch','--batch','--forward','--fuzz=0','-o',str(dest),str(source)],
                   input=source.with_name('go2_robust_tripod_order.patch').read_bytes(),check=True)
    registration = runpy.run_path(str(dest))['registration']
    case = dict(split='development',key='DE',boot=True,guarded_landing=True,path='D2',tripod_order_probe=True)
    assert registration(case,'h','')[0] == case
    for change in [dict(split='train'),dict(evidence={}),dict(train_block=1),dict(key='AE'),
                   dict(guarded_landing=False),dict(tripod_order_probe=1)]:
        with pytest.raises(ValueError):
            registration(dict(case,**change),'h','')


def test_signed_edge_rotation_translation_and_mirror():
    p = np.array([[.2,.1,0],[.2,-.1,0],[-.2,.1,0],[-.2,-.1,0]])
    origin = np.array([.03, .04, .3])
    v = np.array([0., .2, 0.])
    m = margins(p,origin,v)
    assert m[0]<0 and m[3]>0
    turn = np.array([[0,-1,0],[1,0,0],[0,0,1]])
    np.testing.assert_allclose(m,margins(p@turn+1,origin@turn+1,v@turn))
    reflect = np.array([1.,-1.,1.])
    swap = [1,0,3,2]
    np.testing.assert_allclose(m[swap],margins(p[swap]*reflect,origin*reflect,v*reflect))


def test_require_support_and_strict_improvement():
    loads = np.array([103.,30.,40.,87.])
    m = np.array([-.07,.023,-.076,.023])
    assert select(0,[3],loads,m,.27)==1
    assert select(1,[2],loads[[1,0,3,2]],m[[1,0,3,2]],.27)==0
    assert select(0,[3],loads,m*.2,.27)==0
    assert select(0,[3],loads,m-.03,.27)==0
    assert select(0,[],loads,m,.27)==0
    assert select(0,[3],loads,np.full(4,-np.inf),.27)==0
    for i in range(4):
        changed=loads.copy()
        changed[i]=5.
        assert select(0,[3],changed,m,.27)==0
