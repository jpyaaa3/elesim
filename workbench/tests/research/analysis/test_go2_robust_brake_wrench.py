import unittest

import numpy as np

from workbench.research.experiments.go2_robust_brake_wrench import distribute, support, request
from workbench.research.analysis.go2_robust_brake_impulse import measure


class ContactWrench(unittest.TestCase):
    def setUp(self):
        self.feet=np.array([[x,y,-.31] for x in (.22,-.22) for y in (.15,-.15)])
        self.force=np.array([.7,.2,0.])

    def test_no_missing_or_separating_support(self):
        now=np.array([60.,15.,70.,0.])
        last=np.array([52.,23.,75.,40.])
        w=support(now,last,2,1)
        np.testing.assert_array_equal(w,[45.,0.,48.,0.])
        for age,gap in ((3,1),(1,0),(0,4)):
            self.assertFalse(support(now,last,age,gap).any())
        self.assertFalse(distribute(self.feet,np.array([80.,0.,0.,0.]),self.force).any())

    def test_roll_pitch_and_resultant(self):
        w=np.full(4,80.)
        f=distribute(self.feet,w,self.force)
        np.testing.assert_allclose(f.sum(0),self.force,atol=1.e-12)
        baseline=np.cross(self.feet.mean(0),self.force)
        actual=np.cross(self.feet,f).sum(0)
        self.assertLess(np.linalg.norm(actual),np.linalg.norm(baseline)*.15)

    def test_diagonal_and_mirror(self):
        w=np.array([65.,0.,0.,31.])
        f=distribute(self.feet,w,self.force)
        self.assertTrue(np.isfinite(f).all())
        self.assertTrue(np.all(np.linalg.norm(f,axis=1)<=.03*w+1.e-12))
        mirror=np.array([1.,-1.,1.])
        swap=[1,0,3,2]
        np.testing.assert_allclose(distribute(self.feet,w[swap],self.force*mirror),
                                   f[swap]*mirror,atol=1.e-12)

    def test_joint_limit_and_work(self):
        q=np.tile([0.,.84,-1.6],(4,1))
        velocity=np.array([.8,.35,0.])
        delta,f,_,_=request(q,np.array([.1,.15,.9]),velocity,np.full(4,40.))
        self.assertLessEqual(abs(delta).max(),.009000001)
        self.assertGreater(f.sum(0)@velocity,0.)
        self.assertAlmostEqual(f[:,2].sum(),0.)

    def test_shared_origin(self):
        a=np.zeros((32,7))
        a[:,1]=np.arange(32)*.008
        b=a.copy()
        b[3:,1]-=np.arange(1,30)*.001
        m=measure((a,b),2,2)
        self.assertAlmostEqual(m[12]['projected_mm'],-12.)
        self.assertAlmostEqual(m[12]['speed_mm_s'],-100.)
        b[1,3]=1.
        with self.assertRaises(AssertionError):
            measure((a,b),2,2)
