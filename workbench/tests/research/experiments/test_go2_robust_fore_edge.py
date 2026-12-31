import unittest
import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_fore_edge import margins, short_front


class ForeEdgeTest(unittest.TestCase):
    def setUp(self):
        self.feet = np.array([[.11,.15,0.],[.05,-.15,0.],[-.29,.15,0.],[-.29,-.15,0.]])
        self.pos = np.array([0.,0.,.32])
        self.v = np.array([.20,0.,0.])
        self.loads = np.array([70.,65.,35.,20.])

    def test_signed_margin(self):
        normal = np.array([1.,-.2])/np.sqrt(1.04)
        gap = .08*normal[0]
        capture = gap - .20*normal[0]*np.sqrt(.32/9.81)
        np.testing.assert_allclose(margins(self.feet,self.pos,self.v),
                                   [gap,capture,capture-(.037+.012)*normal[0]-.01])
        self.assertTrue(short_front(self.feet,self.pos,self.v,0.,self.loads))

    def test_world_and_mirror(self):
        expected = margins(self.feet,self.pos,self.v)
        r = Rotation.from_euler('z',-3.1)
        t = np.array([1.,-2.,.1])
        np.testing.assert_allclose(margins(r.apply(self.feet)+t,r.apply(self.pos)+t,
                                           r.apply(self.v)),expected)
        reflected = self.feet[[1,0,3,2]]*[1,-1,1]
        np.testing.assert_allclose(margins(reflected,self.pos,self.v),expected)

    def test_inactive(self):
        for v in (-self.v,self.v*.5):
            self.assertFalse(short_front(self.feet,self.pos,v,0.,self.loads))
        self.assertFalse(short_front(self.feet,self.pos-[.15,0,0],self.v,0.,self.loads))
        self.loads[0]=5.
        self.assertFalse(short_front(self.feet,self.pos,self.v,0.,self.loads))
        self.feet[0]=self.feet[1]
        self.assertIsNone(margins(self.feet,self.pos,self.v))
