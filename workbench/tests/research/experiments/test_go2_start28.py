import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    from go2_start28_ppo import startup
    from go2_cts_half_stride_ppo import mirror


def test_launch_and_discrete_handoff_match_in_both_mirrored_directions():
    home=np.tile([.05,.75,-1.45],(4,4))
    t=np.arange(24)
    gait=np.tile(home[0],(24,1))
    gait[:,1::3]+=.12*np.sin(2*np.pi*t[:,None]/24+np.arange(4))
    pars=np.array([.2,-.15,.12,.08,.007,-.006,.003,.005,-1.1])
    lo=np.tile([-.7,-1.,-2.7],4)
    hi=np.tile([.7,3.,-.8],4)
    with patch('go2_start28_ppo.limits',return_value=(lo,hi)):
        for n in [48,72]:
            a=startup(gait,home,n,pars)
            np.testing.assert_array_equal(a[0],home)
            for k in (-2,-1):
                np.testing.assert_array_equal(a[k],np.broadcast_to(gait[k],a[k].shape))
            reflected=startup(mirror(gait),mirror(home),n,pars)
            np.testing.assert_allclose(reflected,mirror(a),atol=1e-12)


def test_three_cycle_launch_mirrors_and_hands_off_at_fixed_phase():
    with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
        from go2_start28_state import launch
    home=np.tile([.05,.75,-1.45],(4,4))
    gait=np.tile(home[0],(24,1))
    gait[:,1::3]+=.12*np.sin(2*np.pi*np.arange(24)[:,None]/24+np.arange(4))
    p=np.array([.1,-.2,.3,.1,.01,.01,-.01,.02,.6,.12,-.23,-.8])
    bounds=np.tile([-.7,-1.,-2.7],4),np.tile([.7,3.,-.8],4)
    with patch('go2_start28_ppo.limits',return_value=bounds),patch('go2_start28_state.limits',return_value=bounds):
        output=launch(gait,home,p)
        np.testing.assert_array_equal(output[0],home)
        for t in [46,47,48,70,71]:
            np.testing.assert_array_equal(output[t],np.broadcast_to(gait[t%24],home.shape))
        np.testing.assert_allclose(launch(mirror(gait),mirror(home),p),mirror(output),atol=1e-12)
        neutral=launch(gait,home,np.zeros_like(p))
        np.testing.assert_allclose(neutral[48:],np.broadcast_to(gait[:,None],neutral[48:].shape),atol=1e-12)
