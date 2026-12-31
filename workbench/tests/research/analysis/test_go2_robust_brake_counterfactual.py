from unittest import TestCase
from unittest.mock import patch
import numpy as np

from workbench.research.analysis.go2_robust_brake_counterfactual import metrics, summary
from workbench.research.experiments.go2_robust_brake_probe import BrakeProbe, WrenchPolicy, SCALE


class BrakeCounterfactual(TestCase):
    def test_brake_only(self):
        actor=object.__new__(BrakeProbe)
        actor.choices=[np.array([44,3,0,-.1,1.])]
        with patch.object(WrenchPolicy,'choose',return_value=(0,0.)):
            self.assertEqual(actor.choose(44,2,None),(0,0.))
            self.assertEqual(actor.choices[0][2],0.)
            self.assertEqual(actor.choose(44,3,None),(0,SCALE[3]))
            self.assertEqual(actor.choices[0][2],1.)
            self.assertEqual(actor.choices[0][3],-.1)

    def test_reject_active_and_exploration(self):
        actor=object.__new__(BrakeProbe)
        with patch.object(WrenchPolicy,'choose',return_value=(0,0.)):
            for gap,p in ((.1,1.),(-.1,.5)):
                actor.choices=[np.array([44,3,0,gap,p])]
                with self.assertRaises(ValueError):
                    actor.choose(44,3,None)

    def test_shortfall_counts(self):
        early=metrics(np.zeros((50,60)),4)
        self.assertNotIn('peak_mm',early)
        full=dict(peak_mm=130.,slip_mm=22.,net_deg=4.,peak_tilt=5.)
        out=summary([dict(original=True,candidate=False,before=full,after=early),
                     dict(original=False,candidate=True,before=early,after=full),
                     dict(original=True,candidate=True,before=full,after=dict(full,peak_mm=125.))])
        self.assertEqual((out['count'],out['both_complete'],out['lost'],out['recovered']),(3,1,1,1))
        self.assertEqual(out['peak_mm']['median_change'],-5.)
