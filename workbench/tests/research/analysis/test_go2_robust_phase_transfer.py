import numpy as np
import pytest

from workbench.research.analysis.go2_robust_phase_transfer import evaluate, summarize
from workbench.research.analysis.go2_robust_brake_only import update


def test_other_draws_and_two_stop_grouping():
    query=(None,None,np.zeros((1,1)),None,np.ones((1,1)),{1})
    observations=[(g,0,np.ones(1),y,0) for g,y in [(0,4.),(0,-1.),(1,2.)]]
    labels=[dict(pair=i,cmd='WE',action='brake',on=dict(passed=True),off=dict(passed=False))
            for i in range(3)]
    result=evaluate(query,(observations,labels,None,None,None,{2}))
    stats=summarize(result)
    assert stats['leave_one_draw_out']==[2.,3.]
    assert stats['gain']==5. and stats['recovered']==3
    with pytest.raises(ValueError,match='shared draws'):
        evaluate(query,(observations,labels,None,None,None,{1}))


def test_ignore_placement_examples_even_if_gain_larger():
    samples=[(0,3,np.ones(2),1.,3.),(1,4,np.ones(2),100.,200.)]
    old=np.zeros((5,2))
    w,c,report=update(samples,old,old)
    assert report[:,0].tolist()==[0,0,0,1,0]
    assert w[3].sum()>0 and c[3].sum()>0
    assert not w[4].any() and not c[4].any()
