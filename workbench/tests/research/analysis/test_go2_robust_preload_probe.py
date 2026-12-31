from types import SimpleNamespace
from unittest import TestCase
import numpy as np

from workbench.research.experiments.go2_robust_preload_probe import command
from workbench.research.analysis.go2_robust_preload_probe import summary


class PreloadProbe(TestCase):
    def setUp(self):
        self.f=SimpleNamespace(leg=1,done=[2],step=1,fault='',preload=np.full((4,3),.08))
        self.a=np.arange(12,dtype=float)

    def test_symmetric(self):
        plus,minus=[command(self.f,self.a,i) for i in (1,-1)]
        np.testing.assert_allclose(plus-self.a,self.a-minus)
        np.testing.assert_array_equal(np.flatnonzero(plus!=self.a),[6,7,8])
        self.assertAlmostEqual(abs(plus-self.a).max(),.009)

    def test_inactive(self):
        for field,value in [('leg',None),('step',0),('step',2),('done',[]),('done',[0]),('fault','hold')]:
            state=SimpleNamespace(**dict(vars(self.f),**{field:value}))
            self.assertIs(command(state,self.a,1),self.a)

    def test_pairs(self):
        r=dict(source='a',active=True,key='AQ',toe=2,first=23,load=[6.]+[4.]*8,
               original='FAIL',after=dict(status='PASS'),issues=[])
        lo=dict(r,sign=-1,after_load=[6.]+[3.]*8)
        hi=dict(r,sign=1,after_load=[6.]*9)
        row,=summary([hi,lo])
        self.assertEqual(row['missing'],[8,8,0])
        self.assertTrue(row['lost_next'])
        self.assertEqual(row['continuous'],[False,False,True])
        for rows in ([lo],[lo,lo],[lo,dict(hi,first=25)]):
            with self.assertRaises(ValueError):
                summary(rows)
