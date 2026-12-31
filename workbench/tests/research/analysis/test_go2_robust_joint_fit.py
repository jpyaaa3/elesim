import unittest
import numpy as np
from workbench.research.analysis.go2_robust_joint_fit import combine, HEADS, ctx


class JointFit(unittest.TestCase):
    def setUp(self):
        n=len(ctx.DECISIONS)
        self.base=(np.zeros((4*n,3)),np.zeros((4*n,2)),2)
        self.branches={}
        self.expected=[a.copy() for a in self.base[:2]]
        for i,(name,channels) in enumerate(HEADS.items(),1):
            a,b=[v.copy() for v in self.base[:2]]
            for c in channels:
                a[c::n]=self.expected[0][c::n]=i
                b[c::n]=self.expected[1][c::n]=-i
            self.branches[name]=(a,b,3)

    def test_disjoint(self):
        a,b,depth=combine(self.base,self.branches)
        self.assertEqual(depth,3)
        for result,expected,base in zip((a,b),self.expected,self.base[:2]):
            np.testing.assert_array_equal(result,expected)
            self.assertFalse(base.any())

    def test_foreign_value_row(self):
        self.branches['ur'][1][3]=1
        with self.assertRaises(AssertionError):
            combine(self.base,self.branches)

    def test_wrong_version(self):
        self.branches['zt']=self.base
        with self.assertRaises(ValueError):
            combine(self.base,self.branches)
