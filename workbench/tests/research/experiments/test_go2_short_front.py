import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),*sys.path]):
    from go2_forward_short_metrics import add_measurements


class ShortFrontMeasurementTest(unittest.TestCase):
    def test_signed_reach_and_impulse_use_heading_and_actual_first_pair(self):
        h=np.pi/2
        body=np.zeros((5,1,10))
        body[:,:,3]=np.cos(h/2)
        body[:,:,6]=np.sin(h/2)
        feet=np.zeros((5,1,4,3))
        feet[:,0,1,1]=.1934+np.array([.02,.04,.08,.06,.03])
        shear=np.zeros((5,1,4,2))
        shear[:,0,[0,3],1]=-5
        shear[:,0,[1,2],1]=100
        rows=[{}]
        brake=SimpleNamespace(first=np.array([[True,False,False,True]]),events=np.array([[.01,.03]]))
        add_measurements(rows,dict(body=body,feet=feet,heading=[h]),shear,brake)
        self.assertAlmostEqual(rows[0]['first_pair_braking_ns'],.20)
        self.assertAlmostEqual(rows[0]['front_at_second_m'],.06)
        self.assertAlmostEqual(rows[0]['front_at_hold_m'],.03)
        self.assertAlmostEqual(rows[0]['front_peak_m'],.08)
