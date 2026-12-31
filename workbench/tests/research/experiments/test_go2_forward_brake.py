import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

research = Path(__file__).resolve().parents[3] / 'research'
with patch.object(sys, 'path', [str(research/'experiments'), str(research/'analysis'), *sys.path]):
    import go2_flat_ab
    from go2_forward_brake_impulse import slip_servo
    from go2_forward_two_catch import ForwardTwoCatch


class ForwardBrakeTest(unittest.TestCase):
    def test_brake_request_is_the_first_tick_with_any_authority(self):
        stop = SimpleNamespace(samples=None, trial=SimpleNamespace(plant=None, h=np.zeros(2)),
                               onsets=np.array([726,726]))
        brake = ForwardTwoCatch(stop, np.ones((2,19)))
        nominal = np.arange(24).reshape(2,12)
        for substep in (0,1):
            self.assertIs(brake.effort(725,substep,None,None,nominal),nominal)

    def test_slip_servo_releases_a_lifted_foot_and_resets_its_contact_origin(self):
        settings = np.array([[.045,.007,1200.,1200.,1600.,1600.,0.,4.]])
        brake = SimpleNamespace(slip_settings=settings, first=np.array([[1,0,0,1]],bool))
        axis = np.array([[1.,0.]])
        side = np.array([[0.,1.]])
        q = np.zeros((1,12))
        feet = np.zeros((1,4,3))
        velocity = np.zeros_like(feet)
        load = np.full((1,4),50.)
        def effort(time):
            return slip_servo(brake,time,feet,velocity,axis,side,load,q)
        effort(0.)
        feet[0,0,1] = -.009
        torque = effort(.45)
        self.assertGreater(torque[0,0],0.)
        self.assertLessEqual(np.abs(torque).max(),4.)
        load[0,0] = 0.
        np.testing.assert_array_equal(effort(.46),0.)
        feet[0,0,1] = .03
        load[0,0] = 50.
        np.testing.assert_array_equal(effort(.47),0.)
