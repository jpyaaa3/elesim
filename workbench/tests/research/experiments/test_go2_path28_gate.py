import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[3]/'research/experiments'), *sys.path]):
    from go2_path28_gate import centered_pass, walking_metrics


class WalkingGateTest(unittest.TestCase):
    def test_reversing_travel_only_flips_progress(self):
        heading=np.array([.4])
        axis=np.array([np.cos(heading[0]),np.sin(heading[0])])
        state=np.zeros((49,1,13))
        state[:,0,2]=.35
        state[:,0,3]=np.cos(heading/2)[0]
        state[:,0,6]=np.sin(heading/2)[0]
        state[:,0,:2]=np.arange(49)[:,None]*.016*axis
        # A between-boundary excursion is a diagnostic, outside the #28 path gate.
        state[12,0,:2]+=.12*axis[::-1]*[-1,1]
        floor=np.full((97,1,2),.2)
        sole=floor-.02
        force=np.zeros((96,1))
        def score(direction):
            return walking_metrics(state,heading,floor,sole,force,2,direction)
        forward=score(1)
        state[:,0,:2]-=2*np.arange(49)[:,None]*.016*axis
        backward=score(-1)
        for name in forward:
            np.testing.assert_allclose(forward[name],backward[name],atol=1.e-12)
        self.assertTrue(centered_pass(forward,2,.79)[0])
        self.assertFalse(centered_pass(forward,2,.81)[0])
        for name,violation in [('cycles',1),('step',.251),('drift',1.001),('center',.501),
                               ('knee',.149),('swing',.39),('path',.1001),('hits',1)]:
            with self.subTest(name=name):
                self.assertFalse(centered_pass(dict(forward,**{name:violation}),2,.79)[0])
