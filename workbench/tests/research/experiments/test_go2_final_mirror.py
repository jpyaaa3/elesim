import sys
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    import go2_cts_actor
    from go2_forward_entry_placement import EntryPlacement
    from go2_forward_stride_regulator import HORIZON, StrideRegulator
    from go2_forward_mirror import CTSStopGoals, FinalGoals, TaperedStopGoals, REF, diagonal_load_fraction


class FinalMirrorTest(unittest.TestCase):
    def test_entry_placement_samples_multiple_lanes_and_releases_after_entry(self):
        import torch
        n=3
        joints=np.tile(REF,(n,1))
        yaw=np.tile([1.,0.,0.,0.],(n,1))
        samples=SimpleNamespace(body=[np.zeros((n,10))],loads=[np.ones((n,4))])
        robot=SimpleNamespace(get_ang=lambda:torch.zeros(n,3))
        plant=SimpleNamespace(robot=robot,joints=lambda:(joints,joints*0))
        trial=SimpleNamespace(plant=plant,lo=np.full(12,-4.),hi=np.full(12,4.))
        entry=EntryPlacement(trial,np.full(n,720),SimpleNamespace(samples=samples),excitation=3.)
        for tick in range(24*13):
            q=joints.copy()
            entry.apply(tick,q,yaw)
            if tick%24<16 or tick>=12*24:
                np.testing.assert_array_equal(q,joints)
        self.assertEqual(len(entry.records),12*5)
        self.assertEqual(entry.records[0][1].shape[0],n)

    def test_stride_regulator_caps_effort_and_releases_frozen_table(self):
        class Base:
            trial=SimpleNamespace(plant=SimpleNamespace(
                state=lambda:(np.array([[0.,0.,.34]]),np.array([[1.,0.,0.,0.]]),None,
                              np.zeros((1,3)),np.zeros((1,3))),
                joints=lambda:(np.zeros((1,12)),np.zeros((1,12)))))

            def set_target(self,tick,delta,active):
                self.feed=delta.copy()

            def __call__(self,substep,q):
                return self.feed
        model=dict(reference=np.zeros((HORIZON+1,36)),K=np.zeros((1,HORIZON,12,36)),
                   feed=np.full((1,HORIZON,12),25.))
        with self.assertRaisesRegex(ValueError,'boundary feedback'):
            StrideRegulator(Base(),np.array([[1.,2.,0.,0.,1.]]),dict(model,memory=np.ones(4)),False)
        ctrl=StrideRegulator(Base(),np.array([[1.,2.,0.,0.,1.]]),model,False)
        base=np.full((1,12),.3)
        for tick,active,extra in [(0,True,2.),(12,False,0.),(HORIZON-1,True,2./24),(HORIZON,True,0.)]:
            ctrl.set_target(tick,base,np.array([active]))
            for substep in (0,1):
                np.testing.assert_allclose(ctrl(substep,base),base+extra)

    def test_paired_load_uses_only_the_weight_both_diagonal_feet_support(self):
        loads=np.array([[60.,0,0,40],[0,75,25,0],[50,0,50,0],[0,0,0,0]])
        np.testing.assert_allclose(diagonal_load_fraction(loads),[.8,.5,0.,0.])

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

    def test_feedback_effort_leaves_periodic_motor_reference_exact_and_releases_at_brake(self):
        import torch
        half=np.tile(REF,(1,12,1))
        lock=FinalGoals(np.array([61]),half)
        plant=SimpleNamespace(robot=SimpleNamespace(get_quat=lambda:torch.tensor([[1.,0.,0.,0.]])))
        class Tracker:
            trial=SimpleNamespace(plant=plant,h=np.zeros(1))
            active=np.array([True])

            def __call__(self,tick,quat,heading,command):
                return command+.002*tick
        lock.tracker=Tracker()
        effort=[]
        lock.motor_feedforward=SimpleNamespace(set_target=lambda t,q,on:effort.append(50*q*on[:,None]))
        for _ in range(62):
            lock(np.zeros((1,12)))
        np.testing.assert_array_equal(np.array(lock.log),np.array(lock.base_log))
        self.assertGreater(abs(effort[60]).max(),0)
        np.testing.assert_array_equal(effort[61],0)
        np.testing.assert_array_equal(lock.mirror_error,0)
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

    def test_entry_placement_ends_before_first_fixed_tick(self):
        half=np.tile(REF,(2,12,1))
        base=FinalGoals(np.full(2,66),half)
        entry=FinalGoals(np.full(2,66),half)
        for model in (base,entry):
            model.entry_anchor=np.tile(REF,(2,1))
            model.entry_duration=np.full((2,12),18)
        entry.entry_reach=np.zeros((2,3,4))
        entry.entry_reach[1,:,0]=.012
        entry.entry_limits=(np.full(12,-4.),np.full(12,4.))
        for tick in range(67):
            old=base(np.zeros((2,12)))
            new=entry(np.zeros((2,12)))
            np.testing.assert_array_equal(new[0],old[0])
            if tick==5:
                self.assertGreater(np.max(abs(new[1]-old[1])),.01)
            if tick>=36:
                np.testing.assert_array_equal(new,old)
        np.testing.assert_array_equal(entry.checked,[18,18])

    def test_last_half_fit_preserves_first_cycle_and_cruise(self):
        half=np.tile(REF,(1,12,1))
        parent=FinalGoals(np.array([61]),half)
        fitted=FinalGoals(np.array([61]),half)
        for model in (parent,fitted):
            model.entry_anchor=REF[None].copy()
            model.entry_duration=np.full((1,12),24.)
            model.entry_reach=np.full((1,3,4),.006)
            model.entry_limits=(np.full(12,-4.),np.full(12,4.))
        fitted.final_entry_offsets=np.zeros((1,2,4,3))
        fitted.final_entry_offsets[0,0,1,0]=.018
        fitted.final_entry_offsets[0,1,3,2]=-.006
        for tick in range(62):
            original=parent(np.zeros((1,12)))
            changed=fitted(np.zeros((1,12)))
            if tick<=24 or tick>=36:
                np.testing.assert_array_equal(changed,original)
            if tick==30:
                self.assertGreater(abs(changed-original).max(),.005)

    def test_feedback_acts_on_final_goal_until_each_lane_brakes(self):
        import torch

        class Tracker:
            active=np.array([False,True])
            trial=SimpleNamespace(plant=SimpleNamespace(robot=SimpleNamespace(
                get_quat=lambda:torch.zeros(2,4))),h=np.zeros(2))

            def __call__(self,tick,quat,heading,command):
                return command+.4

        half=np.tile(REF,(2,12,1))
        lock=FinalGoals(np.array([61,60]),half)
        lock.tracker=Tracker()
        for tick in range(62):
            actual=lock(np.zeros((2,12)))
            base=lock.base_log[-1]
            np.testing.assert_array_equal(actual[0],base[0])
            if 0<tick<60:
                np.testing.assert_allclose(actual[1]-base[1],.1,atol=1e-6)
            else:
                np.testing.assert_array_equal(actual[1],base[1])
        np.testing.assert_array_equal(lock.checked,[13,12])
        np.testing.assert_allclose(lock.mirror_error,[0.,.2],atol=1e-6)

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
