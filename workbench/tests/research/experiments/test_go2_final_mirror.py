import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    import go2_cts_actor
    from go2_forward_mirror import CTSStopGoals, FinalGoals, TaperedStopGoals, REF


class FinalMirrorTest(unittest.TestCase):
    def test_final_motor_order_mirror_and_release_at_brake(self):
        half=np.arange(144,dtype=float).reshape(1,12,12)
        lock=FinalGoals(np.array([61]),half)
        raw=np.full((1,12),-123.)
        for tick in range(62):
            q=lock(raw.copy())
            if tick==48:
                old=lock.log[36].reshape(3,4)
                expected=old[:,[1,0,3,2]].copy()
                expected[0]*=-1
                np.testing.assert_array_equal(q,expected.reshape(1,12))
            if tick<36 or tick==61:
                np.testing.assert_array_equal(q,raw)
        self.assertEqual(lock.checked.tolist(),[13])

    def test_staged_entry_joins_original_table_before_cruise_check(self):
        half=np.tile(REF,(1,12,1))
        half[:,:,1]+=np.linspace(0.,.25,12)
        lock=FinalGoals(np.array([62]),half)
        lock.entry_anchor=np.zeros((1,12))
        lock.entry_duration=np.repeat([[24,12,12,24]],3,axis=1)
        for tick in range(62):
            goal=lock(np.zeros((1,12)))
            if tick==11:
                # At half phase the slower first diagonal is halfway engaged.
                native=lock.targets[0,tick].reshape(4,3).T
                np.testing.assert_allclose(goal.reshape(3,4),native*[.5,1.,1.,.5])
            if 24<=tick<62:
                np.testing.assert_allclose(goal.reshape(3,4),lock.targets[0,tick%24].reshape(4,3).T)
        self.assertEqual(lock.checked.tolist(),[14])

    def test_one_ulp_mismatch_is_rejected(self):
        lock=FinalGoals(np.array([60]),np.ones((1,12,12)))
        for _ in range(48):
            lock(np.zeros((1,12)))
        lock.log[36][0,7]=np.nextafter(lock.log[36][0,7],np.inf)
        with self.assertRaisesRegex(AssertionError,'48'):
            lock(np.zeros((1,12)))

    def test_taper_leaves_cruise_unchanged_and_ends_in_constant_stance(self):
        half=np.tile(REF,(2,12,1))
        half[:,:,1]+=np.linspace(-.1,.1,12)
        onsets=np.array([60,66])
        stop=SimpleNamespace(lo=np.full(12,-4.),hi=np.full(12,4.),handoff=np.full(2,-1))
        reference=FinalGoals(onsets,half)
        taper=TaperedStopGoals(onsets,half,stop)
        for t in range(130):
            base=np.zeros((2,12))
            before=reference(base.copy())
            actual=taper(base)
            np.testing.assert_array_equal(actual[t<onsets],before[t<onsets])
            if t>int(onsets.max())+42:
                np.testing.assert_array_equal(actual,taper.log[-2])
        np.testing.assert_array_equal(stop.handoff,[42,42])

    def test_capture_needs_four_feet_and_low_speed_before_gain_change(self):
        import torch
        from scipy.spatial.transform import Rotation
        n=3
        q=np.tile(REF,(n,1))
        v=np.zeros((n,3))
        v[1,0]=.10
        load=np.full((n,4),45.)
        load[2,0]=0.
        plant=SimpleNamespace(state=lambda:(None,None,Rotation.identity(n),v,np.zeros_like(v)),
                              joints=lambda:(q,np.zeros_like(q)))
        stop=SimpleNamespace(trial=SimpleNamespace(plant=plant),samples=SimpleNamespace(loads=[load]),
                             lo=np.full(12,-5.),hi=np.full(12,5.),handoff=np.full(n,-1))
        actor=lambda frames,task:torch.zeros(n,12)
        with patch('go2_cts_actor.CTSActor.from_export',return_value=SimpleNamespace(eval=lambda:actor)):
            brake=CTSStopGoals(np.full(n,60),np.tile(REF,(n,12,1)),stop,None)
        for tick in range(99):
            brake(np.zeros((n,12)))
        np.testing.assert_array_equal(brake.capture,[38,-1,-1])
        kp,kd=brake.gains_at(99,np.full((n,1),50.),np.full((n,1),.79))
        np.testing.assert_array_equal(kp[:,0],[50.,20.,20.])
        np.testing.assert_array_equal(kd[:,0],[1.,.5,.5])
