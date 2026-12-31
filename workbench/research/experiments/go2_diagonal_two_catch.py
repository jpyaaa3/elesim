"""Use the accepted forward stop's measured landing stages for the first diagonal catch."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from go2_diagonal_feedback_ppo import Rollout
from go2_diagonal_stop import mirror_joints
from go2_forward_two_catch import ForwardTwoCatch
from go2_stop28 import limits


class TwoCatch(Rollout):
    def __init__(self,reference,impulse,settings,*,profile):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.settings=settings
        self.profile=profile
        self.groups=[]

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        entry=lanes[(t[lanes]==0.)&self.impulse.enabled[lanes]&(self.settings[lanes,0]>0)]
        if len(entry):
            self.groups.append((entry,None))
        if not self.groups:return tau
        result=tau.copy()
        for index,(ids,catch) in enumerate(self.groups):
            if not np.isin(ids[0],lanes):continue
            tick=round(100*t[ids[0]])
            if tick>31:continue
            if not np.all(t[ids]==t[ids[0]]) or not np.isin(ids,lanes).all():
                raise ValueError('Catch lanes must have the same request and native handoff time')
            right=self.goal[ids,1]<0
            sign=np.where(right,-1.,1.)
            reflect=np.column_stack((np.ones(len(ids)),sign,np.ones(len(ids))))
            order=np.where(right[:,None],[1,0,3,2],[0,1,2,3])
            feet=self.log['feet'][-1][ids][np.arange(len(ids))[:,None],order]*reflect[:,None]
            load=self.log['load'][-1][ids][np.arange(len(ids))[:,None],order]
            pos=self.log['pos'][-1][ids]*reflect
            rpy=self.log['rpy'][-1][ids]
            rot=Rotation.from_euler('xyz',rpy)
            vel=rot.apply(self.log['vel'][-1][ids])*reflect
            angle=Rotation.from_euler('xyz',rpy*np.column_stack((sign,np.ones(len(ids)),sign)))
            quat=angle.as_quat()[:,[3,0,1,2]]
            body=np.column_stack((pos,quat,vel))
            if catch is None:
                h=angle.as_euler('xyz')[:,2]
                footvel=plant.robot.get_links_vel()[:,self.foot_links].cpu().numpy()[ids]
                footvel=footvel[np.arange(len(ids))[:,None],order]*reflect[:,None]
                samples=SimpleNamespace(body=[body],positions=[feet-.01*footvel,feet],loads=[load])
                lo,hi=limits()
                stop=SimpleNamespace(samples=samples,trial=SimpleNamespace(plant=plant,h=h),
                                     lo=lo,hi=hi,onsets=np.zeros(len(ids),int),handoff=np.zeros(len(ids),int))
                settings=np.tile(self.profile['two_catch'],(len(ids),1))
                settings[:,14]=self.settings[ids,2]
                settings[:,2:4]*=np.sign(self.goal[ids,0,None])
                catch=ForwardTwoCatch(stop,settings)
                catch.shape=np.tile(self.profile['catch_shape'],(len(ids),1))
                self.groups[index]=(ids,catch)
            else:
                catch.samples.positions=[catch.samples.positions[-1],feet]
                catch.samples.body=[body]
                catch.samples.loads=[load]
            ang=plant.robot.get_ang().cpu().numpy()[ids]*reflect*sign[:,None]
            def canonical(v):return np.where(right[:,None],mirror_joints(v),v)
            out=catch.effort(tick//2,tick%2,canonical(q[ids]),canonical(dq[ids]),canonical(tau[ids]),angular_velocity=ang)
            if tick==0:
                side=np.column_stack((-np.sin(catch.h),np.cos(catch.h)))
                catch.ybase+=self.settings[ids,2,None]*(vel[:,:2]*side).sum(1)[:,None]
            duration=self.settings[ids,1]
            weight=self.settings[ids,0]*np.clip((duration+.06-t[ids])/.06,0.,1.)
            result[ids]+=weight[:,None]*(canonical(out)-tau[ids])
        return result
