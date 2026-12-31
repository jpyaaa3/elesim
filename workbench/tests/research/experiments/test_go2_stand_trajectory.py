import multiprocessing
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

research=Path(__file__).resolve().parents[3]/'research'
with patch.object(sys,'path',[str(research/'experiments'),str(research/'analysis'),*sys.path]):
    import go2_flat_ab as ab
    from go2_stand_trajectory import BrakeLead,StandTrajectory
    from go2_stand_shoot import first_catch_yaw,local_step
    from go2_stop28 import foot_offsets


def _stand_step(errors):
    return local_step(errors, 1, np.ones((1, 1)))


class StandTrajectoryTests(unittest.TestCase):
    def test_backward_front_handoff_requires_two_loaded_samples_after_flight(self):
        q=ab.REF[None]
        feet=foot_offsets(q[:,ab.LEG_ORDER].reshape(1,4,3))
        ref=dict(feet=feet[0],kp=np.full(12,90.),kd=np.full(12,6.))
        body=np.zeros((1,10));body[0,3]=1.
        policy=StandTrajectory(np.zeros((1,6,4,3)),ref,.45,-1,front_handoff=True)
        def step(age,pressure):
            return policy.goals(np.array([age]),q,q*0,q*0,feet,
                                np.array([[pressure,60.,25.,35.]]),body,np.zeros(1))[2][0]
        for age,pressure in ((.45,0),(.64,10),(.65,2),(1.05,0),(1.06,14)):
            self.assertFalse(step(age,pressure))
            self.assertTrue(np.isinf(policy.release_time[0]))
        self.assertFalse(step(1.07,12))
        self.assertAlmostEqual(policy.release_time[0],.62)
        self.assertTrue(step(1.23,20))

    def test_backward_double_support_moves_the_unloading_foot_first(self):
        q=ab.REF[None]
        feet=foot_offsets(q[:,ab.LEG_ORDER].reshape(1,4,3))
        ref=dict(feet=feet[0],kp=np.full(12,90.),kd=np.full(12,6.),body=np.zeros(3))
        body=np.zeros((1,10));body[0,3]=1.
        policy=StandTrajectory(np.zeros((1,6,4,3)),ref,.45,-1,front_handoff=4)
        policy.goals(np.array([.45]),q,q*0,q*0,feet,np.array([[43,45,50,50]]),
                     body,np.zeros(1),previous_load=np.array([[31,88,50,50]]))
        self.assertEqual(policy.order[0,0],1)
        self.assertFalse(np.isfinite(policy.release_time[0]))

    def test_first_catch_moment_has_no_horizontal_resultant(self):
        q=ab.REF[ab.LEG_ORDER].reshape(4,3)
        foot=foot_offsets(q)
        teacher=dict(feet=np.tile(foot,(3,1,1,1)),loads=np.tile([45.,0.,0.,55.],(3,1,1)),
                     body=np.zeros((3,1,10)))
        teacher['body'][:,:,3]=1.
        records=np.tile(np.r_[ab.REF,np.zeros(24)],(1,3,1))
        torque=60*first_catch_yaw(teacher,records,0,2)[0,1]
        steps=np.eye(3)*1.e-5
        jac=np.stack([(foot_offsets(q+d)-foot_offsets(q-d))/2.e-5 for d in steps],axis=-1)
        force=-np.linalg.solve(jac.transpose(0,2,1),torque[...,None])[...,0]
        np.testing.assert_allclose(force.sum(0),np.zeros(3),atol=1.e-8)
        self.assertAlmostEqual(np.cross(foot,force)[:,2].sum(),1.)

    def test_unloaded_foot_lands_toward_world_heading(self):
        from scipy.spatial.transform import Rotation
        q=ab.REF[None]
        local=foot_offsets(q[:,ab.LEG_ORDER].reshape(1,4,3))
        ref=dict(feet=local[0],joints=ab.REF,kp=np.full(12,90.),kd=np.full(12,6.),rpy=np.zeros(3))
        orientation=Rotation.from_euler('z',.06)
        body=np.zeros((1,10));body[0,3:7]=orientation.as_quat()[[3,0,1,2]]
        feet=orientation.apply(local[0])[None]
        results=[]
        for enabled in (False,True):
            gain=np.zeros((1,33));gain[:,30]=enabled
            policy=StandTrajectory(np.zeros((1,12,4,3)),ref,.2,1,gain)
            policy.endpoint=np.zeros((1,2))
            load=np.full((1,4),50.)
            for age in (.20,.23,.26,.29,.32):
                goal,_,_=policy.goals(np.array([age]),q,q*0,q*0,feet,load,body,np.zeros(1))
                first=policy.order[0,0];load[0,first]=0.
            results.append(foot_offsets(goal[:,ab.LEG_ORDER].reshape(1,4,3))[0])
        delta=results[1]-results[0]
        x,y=local[0,first,:2]
        self.assertLess(x*delta[first,1]-y*delta[first,0],0)
        np.testing.assert_allclose(np.delete(delta,first,axis=0),0.,atol=1.e-10)

    def test_first_catch_tracks_moving_motor_reference_only_inside_its_window(self):
        records=np.zeros((3,14,36))
        records[:,5,:12]=.01
        records[:,5,12:24]=.2
        records[:,5,24:]=3.
        lead=BrakeLead(records,np.zeros((3,3,4,3)),.07)
        q=np.zeros((3,12));base=np.full_like(q,7.)
        effort=lead.effort(np.array([.06,.12,.21]),q,q,base)
        np.testing.assert_array_equal(effort[[0,2]],base[[0,2]])
        np.testing.assert_allclose(effort[1],3.+45*.01+1.8*.2)

    def test_constant_contact_peak_leaves_other_errors_controllable(self):
        # Both directions retain the earlier contact peak. Moving in the
        # negative direction reduces the remaining signed heading error.
        errors=np.array([[2.,.8],[2.,1.8],[2.,-.2]])
        # HiGHS retains its first thread pool across solves. Stand requests
        # one thread, while other experiments use the process default.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            move = pool.submit(_stand_step, errors).result()
        self.assertLessEqual(.8+move[0],0.)
        self.assertGreaterEqual(move[0],-2.)

    def test_native_reference_at_handoff_with_all_corrections_enabled(self):
        q=ab.REF[None]
        feet=foot_offsets(q[:,ab.LEG_ORDER].reshape(-1,4,3))
        ref=dict(feet=feet[0],joints=ab.REF.copy(),kp=np.full(12,90.),kd=np.full(12,6.),rpy=np.zeros(3))
        body=np.zeros((1,10));body[0,3]=1.
        gains=np.array([[1,.1,.5,.5,.8,1,2,.015,.4,.02,.1,0,.5,1,.01,.01,190,15,80,5.,
                         1.,-2.,3.,-2.,1.,-12.,3.,-5.,8.,1.]])
        policy=StandTrajectory(np.ones((1,12,4,3))*.01,ref,.2,1,gains)
        policy.endpoint=np.zeros((1,2))
        for t in (.20,.205,.53,.80,.81):
            goal,active,hold=policy.goals(np.array([t]),q,q*0,q*0,feet,np.full((1,4),50.),body,np.zeros(1))
            self.assertTrue(active[0])
            self.assertEqual(hold[0],t>=.80)
            self.assertTrue(np.isfinite(goal).all())
            if hold[0]:np.testing.assert_array_equal(goal,q)
        settle=np.zeros((1,2,4,3));settle[...,0]=.004
        policy=StandTrajectory(np.zeros((1,12,4,3)),ref,.2,1,gains,settle=settle)
        policy.endpoint=np.zeros((1,2))
        for t in (.20,.81,.95,1.07):
            goal,_,hold=policy.goals(np.array([t]),q,q*0,q*0,feet,np.full((1,4),50.),body,np.zeros(1))
            self.assertEqual(hold[0],t>=.95)
            if t==.81:self.assertGreater(np.max(abs(goal-q)),1.e-4)
            if hold[0]:np.testing.assert_array_equal(goal,q)
