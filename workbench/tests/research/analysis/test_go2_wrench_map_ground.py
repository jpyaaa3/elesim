"""Checks for public-only ground response and cone analysis."""
import numpy as np
import pytest

from workbench.research.analysis.go2_wrench_map_ground import (
    MU, cone_table, ground_wrench, phases,
)


def test_post_step_and_rotated_lever():
    f=np.zeros((2,4,3))
    f[:,0]=[[0,2,20],[0,0,10]]
    x=np.zeros((3,59))
    x[1:,10:14]=f[:,:,2]
    x[1:,1:4]=[10.,2.,4.]
    x[1,6]=90.
    x[1:,44:47]=[[10.,2.2,3.7],[10.2,2.,3.7]]
    np.testing.assert_allclose(ground_wrench(x,f),
                               [[2.,0.,20.,0.,-4.6,0.],[0.,0.,10.,0.,-2.,0.]],
                               atol=1e-12)
    with pytest.raises(ValueError):
        ground_wrench(x,f[::-1])


def test_rigid_equilibrium_net_moment():
    x=np.zeros((2,59))
    x[1,10:14]=50.
    x[1,44:56]=[.2,.1,-.3,.2,-.1,-.3,-.2,.1,-.3,-.2,-.1,-.3]
    f=np.zeros((1,4,3))
    f[:,:,2]=50.
    np.testing.assert_allclose(ground_wrench(x,f),[[0.,0.,200.,0.,0.,0.]])


def test_commands_respect_partial_execution():
    c=dict(switch=[[2,[0.,0.,0.]],[4,[-.8,0.,0.]],[5,[0.,.35,.8]]],n=7)
    assert phases(c,8).tolist()==['first_move']*2+['first_stop']*2+['restart']+['switch']*2+['final_stop']
    assert phases(c,3).tolist()==['first_move','first_move','first_stop']


def test_adverse_normal_only_changes_counterfactual():
    ratios=np.array([0.,.3,.31,.8,1.21])
    rows=cone_table(ratios)
    assert rows['slope'][0]['outside'][MU.index(.3)]==3
    assert rows['slope'][0]['outside'][MU.index(.8)]==1
    assert rows['slope'][1]['outside'][MU.index(.8)]==2
    assert rows['sinusoid_core'][0]['degrees']==pytest.approx(np.rad2deg(np.arctan(2*np.pi*.005/.25)))
    assert np.all(np.diff([r['outside'] for r in rows['slope']],axis=0)>=0)
    assert np.all(np.diff([r['outside'] for r in rows['sinusoid_core']],axis=1)<=0)
