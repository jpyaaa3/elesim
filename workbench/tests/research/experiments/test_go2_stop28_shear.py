import numpy as np

from workbench.research.experiments.go2_stop28_shear import bounded_wrench


def test_force_and_yaw_split_with_opposite_diagonal_contacts():
    x=np.array([[.2,.2,-.2,-.2]])
    y=np.array([[.12,-.12,.12,-.12]])
    cap=np.array([[20.,0.,0.,20.]])
    target=np.array([[12.,2.,3.]])
    forces,error,gap=bounded_wrench(np.zeros((1,4,2)),cap,x,y,target)
    np.testing.assert_allclose(forces.sum(1),target[:,:2],atol=.03)
    np.testing.assert_allclose(((x*forces[:,:,1]-y*forces[:,:,0])/.25).sum(1),target[:,2],atol=.03)
    assert (np.linalg.norm(forces,axis=2)<=cap+1e-10).all()
    assert error[0]<.04 and gap[0]<.04


def test_force_budget_certifies_unachievable_request():
    cap=np.array([[1.,0.,0.,0.]])
    pos=np.zeros_like(cap)
    _,error,gap=bounded_wrench(np.zeros((1,4,2)),cap,pos,pos,np.array([[6.,0.,0.]]))
    np.testing.assert_allclose([error[0],gap[0]],5.)
