import numpy as np

from workbench.research.experiments.go2_robust_receive_pulse import pulse


def effect(log,k):
    return pulse(log,k,np.zeros(3),np.repeat([0.,.8,-1.6],4),np.full(12,90.))


def test_veto_triggers_once_on_receiver_only():
    log=[[17,15,14,0,1,8,1,0],[19,17,16,0,1,8,1,0]]
    x=np.array([effect(log,k) for k in range(16,26)])
    np.testing.assert_array_equal(x[:,:9],0.)
    np.testing.assert_array_equal(np.flatnonzero(x.any(1)),np.arange(1,7))
    assert np.max(abs(x))<=.018 and np.max(abs(np.diff(x,axis=0)))<.01
    assert x[3,-1]>0
    np.testing.assert_array_equal(x[1:7],x[6:0:-1])


def test_pass_or_later_transfer_stays_unchanged():
    log=[[12,10,9,0,0,8,1,0],[16,14,13,0,1,8,1,1],[20,18,17,2,1,9,1,0]]
    for k in range(11,30):
        np.testing.assert_array_equal(effect(log,k),0.)
