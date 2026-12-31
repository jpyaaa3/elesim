"""Contact-aware placement into the loaded Home Stand, shared by both walking directions."""
import numpy as np
from scipy.spatial.transform import Rotation

import go2_flat_ab as ab
from go2_stop28 import leg_angles
from go2_stand_trajectory import STAND_Q


class StandFinish:
    def __init__(self,stop,path,direction,trajectory=None):
        self.stop=stop
        self.plant=stop.trial.plant
        with np.load(path) as archive:
            self.reference=dict(archive)
        self.direction=direction
        lanes=len(stop.onsets)
        self.trajectory=None
        self.lead=None
        if trajectory is not None:
            from go2_stand_trajectory import StandTrajectory
            with np.load(trajectory) as file:
                if float(file['direction'])!=direction:
                    raise ValueError('Stand trajectory belongs to the opposite walking direction')
                if 'signatures' in file:
                    self.library=file['coeff']
                    self.signatures=file['signatures']
                    self.feedback_library=file.get('feedback')
                    self.selected=np.zeros(lanes,bool)
                    coeff=np.tile(self.library[0],(lanes,1,1,1))
                else:
                    coeff=np.broadcast_to(file['coeff'],(lanes,*file['coeff'].shape))
                feedback=None
                if 'feedback' in file:
                    template=self.feedback_library[0] if hasattr(self,'library') else file['feedback']
                    feedback=np.tile(template,(lanes,1))
                if 'lead_records' in file:
                    from go2_stand_trajectory import BrakeLead
                    self.lead_library=file['lead_records']
                    self.trim_library=self.library[:,:3]
                    self.library=self.library[:,3:]
                    coeff=coeff[:,3:]
                    self.lead=BrakeLead(np.repeat(self.lead_library[:1],lanes,axis=0),
                                        np.repeat(self.trim_library[:1],lanes,axis=0),float(file['lead_begin']))
                settle=None
                if bool(file.get('settle',False)):
                    self.settle_library=self.library[:,-2:]
                    self.library=self.library[:,:-2]
                    settle=coeff[:,-2:]
                    coeff=coeff[:,:-2]
                self.trajectory=StandTrajectory(coeff,self.reference,float(file['start']),direction,feedback,float(file.get('blend',.11)),float(file.get('hold_age',.60)),settle,
                                                front_handoff=int(file.get('front_handoff',0)))
        self.leg=np.full(lanes,-1)
        self.started=np.zeros(lanes)
        self.launch=np.zeros((lanes,3))
        self.owner=np.zeros(lanes,bool)
        self.align=np.zeros(lanes,bool)
        self.air=np.zeros(lanes,bool)
        self.lift_time=np.zeros(lanes)
        self.handover=np.zeros(lanes)
        self.joints=[];self.owners=[];self.alignments=[]

    def sample(self):
        self.joints.append(self.plant.joints()[0].copy())
        self.owners.append(self.owner.copy())
        self.alignments.append(self.align.copy())

    def score(self,data,frame,lane,rows):
        from go2_stand_return import compare_stand
        data.update(joints=np.stack(self.joints)[frame,lane],stand_owner=np.stack(self.owners)[frame,lane],
                    aligning=np.stack(self.alignments)[frame,lane],travel_sign=self.direction)
        if self.trajectory is not None and self.trajectory.front_handoff:
            data['first_front']=self.trajectory.order[lane,0]
            data['second_front_release_s']=self.trajectory.start+self.trajectory.release_time[lane]
        compare_stand(data,self.reference,rows)

    def effort(self,q,dq,nominal):
        s=self.stop.samples
        ages=(len(s.body)-2*self.stop.onsets)*.01
        if self.trajectory is not None:
            if self.lead is not None:
                new=(ages>=self.lead.begin-1.e-8)&~self.selected
                if new.any():
                    nearest=self.select_profiles(new,q,dq)
                    self.lead.records[new]=self.lead_library[nearest]
                    self.lead.trim[new]=self.trim_library[nearest]
                nominal=self.lead.effort(ages,q,dq,nominal)
            if ages.max()<self.trajectory.start-1.e-8:return nominal
            if not hasattr(self.trajectory,'endpoint'):
                self.trajectory.endpoint=np.zeros((len(q),2))
            entering=(ages>=self.trajectory.start-1.e-8)
            if hasattr(self.trajectory,'begun'):entering&=~self.trajectory.begun
            if entering.any():
                lane=np.flatnonzero(entering)
                samples=np.stack(s.body)[2*self.stop.onsets[lane]-1,lane]
                h=self.stop.trial.h[lane]
                axis=np.column_stack((np.cos(h),np.sin(h)))
                self.trajectory.endpoint[lane]=samples[:,:2]+.48*(samples[:,7:9]*axis).sum(1)[:,None]*axis
            if hasattr(self,'library'):
                new=(ages>=self.trajectory.start-1.e-8)&~self.selected
                if new.any():self.select_profiles(new,q,dq)
            self.goal,self.align,hold=self.trajectory.goals(ages,q,dq,nominal,s.positions[-1],s.loads[-1],s.body[-1],self.stop.trial.h,
                                                           previous_load=s.loads[-2] if len(s.loads)>1 else None)
            handoff=hold&~self.owner
            self.handover[handoff]=ages[handoff]
            self.owner|=hold
            self.speed=dq.copy();self.measured=q.copy()
            if not hasattr(self,'gain_set'):self.gain_set=np.zeros(len(q),bool)
            return nominal
        start_at=.57 if self.direction>0 else .63
        begin=(ages>=start_at)&~self.align
        if not (begin|self.align).any():return nominal
        n=len(q)
        if not hasattr(self,'entry_q'):
            self.entry_q=np.zeros_like(q)
            self.gain_set=np.zeros(n,bool)
            self.completed=np.zeros((n,4),bool)
        feet=s.positions[-1];load=s.loads[-1];body=s.body[-1]
        actual=Rotation.from_quat(body[:,[4,5,6,3]]).as_matrix()
        local=np.einsum('nji,nfj->nfi',actual,feet-body[:,:3][:,None])
        ref=self.reference
        self.entry_q[begin]=q[begin]+(nominal[begin]+ref['kd']*dq[begin])/ref['kp']
        self.align|=begin
        idx=np.arange(n)
        gap=np.linalg.norm(local[:,:,:2]-ref['feet'][:,:2],axis=-1)
        elapsed=ages-self.started
        k=np.maximum(self.leg,0)
        liftoff=(self.leg>=0)&~self.air&(load[idx,k]<1.)&(elapsed>=.03)
        self.lift_time[liftoff]=ages[liftoff]
        self.air|=liftoff
        touch_age=ages-self.lift_time
        touched=(self.leg>=0)&self.air&(load[idx,k]>3)&(touch_age>.075)
        self.completed[idx[touched],k[touched]]=True
        self.leg[touched]=-1
        ready=self.align&~self.owner&(self.leg<0)
        choices=np.where(self.completed,-1.,gap)
        k=choices.argmax(1)
        # Choose the largest remaining footprint error; keep the initial
        # diagonal loaded until at least three feet can take the weight.
        move=ready&(choices[idx,k]>.008)&((load>1).sum(1)>=3)
        self.leg[move]=k[move]
        self.launch[move]=local[idx[move],k[move]]
        self.started[move]=ages[move]
        self.air[move]=False
        handoff=ready&~move&(choices.max(1)<=.008)&(load>1).all(1)
        self.owner|=handoff
        self.handover[handoff]=ages[handoff]
        k=np.maximum(self.leg,0)
        elapsed=np.maximum(ages-self.started,0)
        u=np.where(self.air,np.clip((ages-self.lift_time)/.095,0,1),0.)
        blend=u*u*(3-2*u)
        step=(1-blend[:,None])*self.launch+blend[:,None]*ref['feet'][k]
        lift=np.minimum(.08,.90*elapsed)
        step[:,2]+=lift*(1-u*u)-.015*np.clip((ages-self.lift_time-.095)/.06,0,1)*self.air
        targets=np.broadcast_to(ref['feet'],(n,4,3)).copy()
        moving=self.leg>=0
        targets[idx[moving],k[moving]]=step[moving]
        desired=leg_angles(targets)-leg_angles(np.tile(ref['feet'],(n,1,1)))
        goal=STAND_Q+desired.reshape(n,12)[:,ab.JOINT_ORDER]
        # Remove the loaded joint deflection from the airborne leg command.
        swing=np.zeros((n,4),bool)
        swing[idx[moving],k[moving]]=True
        goal+=np.tile(swing,(1,3))*(ref['joints']-STAND_Q)
        # Implicit native joint PD, identical to the idle Stand actuator.
        # Blend from the torque actually requested at the handover.
        u=np.clip((ages-start_at)/.13,0,1)
        w=(u*u*(3-2*u))[:,None]
        self.goal=self.entry_q*(1-w)+goal*w
        self.goal[self.owner]=STAND_Q
        self.speed=dq.copy()
        self.measured=q.copy()
        return nominal

    def select_profiles(self,new,q,dq):
        signature=np.column_stack((q[new],dq[new]*.08))
        nearest=np.linalg.norm(signature[:,None]-self.signatures,axis=2).argmin(1)
        self.trajectory.coefficients[new]=self.library[nearest]
        if hasattr(self,'settle_library'):self.trajectory.settle[new]=self.settle_library[nearest]
        if self.feedback_library is not None:self.trajectory.feedback[new]=self.feedback_library[nearest]
        self.selected[new]=True
        return nearest

    def hand_to_stand(self):
        if not self.align.any():return
        import torch
        robot=self.plant.robot
        envs=np.flatnonzero(self.align)
        device=robot.get_pos().device
        ids=torch.as_tensor(envs,device=device)
        if not self.gain_set.any():
            for method,key in [(robot.set_dofs_kp,'kp'),(robot.set_dofs_kv,'kd')]:
                method(np.broadcast_to(self.reference[key],(12,)).copy(),dofs_idx_local=self.plant.legs)
            self.gain_set[:]=True
        dq=self.speed[envs]
        kp,kd=self.reference['kp'],self.reference['kd']
        q=self.measured[envs]
        torque=np.clip(kp*(self.goal[envs]-q)-kd*dq,
                       np.clip(23.5*(-1-dq/30),-23.5,0),np.clip(23.5*(1-dq/30),0,23.5))
        robot.control_dofs_position(q+(torque+kd*dq)/kp,dofs_idx_local=self.plant.legs,envs_idx=ids)


class BrakeRecording:
    """Record free physical states and the legacy motor effort for shooting trials."""
    def __init__(self,stop):
        self.stop=stop
        self.state=[];self.velocity=[];self.efforts=[]

    def record(self,demand):
        s=self.stop
        if len(s.samples.body)<2*min(s.onsets)-1:
            return
        if not self.state:self.first=len(s.samples.body)
        plant=s.trial.plant
        self.state.append(plant.robot.get_qpos().cpu().numpy().copy())
        self.velocity.append(plant.robot.get_dofs_velocity().cpu().numpy().copy())
        self.efforts.append(demand.copy())

    def save(self,data,lanes,path):
        times=2*self.stop.onsets[lanes][None]+np.arange(220)[:,None]-self.first
        np.savez_compressed(path,**data,state=np.stack(self.state)[times,lanes],
                            velocity=np.stack(self.velocity)[times,lanes],effort=np.stack(self.efforts)[times,lanes],
                            arm=self.stop.trial.plant.targets[lanes])
