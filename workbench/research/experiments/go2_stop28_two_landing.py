"""Sensor-triggered two-diagonal placement on the #28 braking trajectory."""
import numpy as np
from scipy.spatial.transform import Rotation


class TwoLandings:
    def __init__(self,n):
        self.stage=np.zeros(n,int)
        self.first=np.zeros((n,4),bool)
        self.start=np.zeros((n,4,3))
        self.anchor=self.start.copy()
        self.previous_target=self.start.copy()
        self.transfer_offset=self.start.copy()
        self.goal=self.start.copy()
        self.origin=np.zeros((n,3))
        self.air=np.zeros_like(self.first)
        self.planted=np.zeros_like(self.first)
        self.loaded_ticks=np.zeros(n,int)
        self.stage_tick=np.zeros(n,int)
        self.events=np.full((n,2),-1)
        self.targets=np.zeros((n,2,4,2))
        self.support=np.zeros_like(self.first)

    def update(self,age,heading,pos,speed,travel,feet,loads,stand,velocity,quat=None,*,stop_xy=None):
        on=age>=0
        enter=age==0
        axis=np.column_stack((np.cos(heading),np.sin(heading)))
        side=axis[:,::-1]*[-1,1]
        # Register feet in the original command frame; anchors never move with the body.
        self.origin[enter]=pos[enter]
        delta=feet[:,:,:2]-self.origin[:,None,:2]
        local=np.stack(((delta*axis[:,None]).sum(2),(delta*side[:,None]).sum(2),feet[:,:,2]),axis=2)
        a=np.array([True,False,False,True])
        # In split contact choose the more heavily loaded diagonal as the support.
        first_a=loads[:,a].sum(1)<loads[:,~a].sum(1)
        self.first[enter]=(a==first_a[:,None])[enter]
        self.start[enter]=self.anchor[enter]=local[enter]
        moving=np.where((self.stage==0)[:,None],self.first,~self.first)
        contact=loads>1.
        self.air|=moving & ~contact & (on&(self.stage<2))[:,None]
        # One partner often lands earlier. Freeze that foot independently; a
        # late partner must not pull the first across the ground.
        descending=(age-self.stage_tick)>=np.where(self.stage==0,4,5)
        landed=moving&self.air&(loads>8)&~self.planted&descending[:,None]&(self.stage<2)[:,None]
        self.anchor[landed]=local[landed]
        self.planted|=landed
        # Two consecutive 20 ms observations with load on both feet.
        loaded=(~moving|((loads>8)&self.air)).all(1)&((loads*moving).sum(1)>65.)
        loaded &= (self.stage==1)|((moving|contact).all(1))
        self.loaded_ticks=np.where(loaded & on,self.loaded_ticks+1,0)
        transition=(self.stage<2)&(self.loaded_ticks>=2)&((age-self.stage_tick)>=4)
        self.events[transition,self.stage[transition]]=age[transition]
        self.anchor=np.where((moving&transition[:,None])[:,:,None],local,self.anchor)
        self.stage[transition]+=1
        self.start[transition]=local[transition]
        self.stage_tick[transition]=age[transition]
        self.loaded_ticks[transition]=0
        self.air[transition]=False
        self.planted[transition]=False
        moving=np.where((self.stage==0)[:,None],self.first,~self.first)&(self.stage<2)[:,None]
        new=enter|(transition&(self.stage==1))
        # First diagonal bridges the approaching and final body frames. The
        # second lands around the stopping point; measured velocity trims its placement.
        actual=((pos[:,:2]-self.origin[:,:2])*axis).sum(1)
        along=(velocity*axis).sum(1)
        endpoint=-.48*speed
        first_center=np.maximum(endpoint,actual+.34*along)
        center=np.where(self.stage==0,first_center,endpoint+np.clip(.075*(along+.28),-.035,.035))
        self.goal[new,:,0]=center[new,None]+stand[:,0]
        actual_y=((pos[:,:2]-self.origin[:,:2])*side).sum(1)
        lateral_velocity=(velocity*side).sum(1)
        center_y=np.where(self.stage==0,np.clip(actual_y+.28*lateral_velocity,-.075,.075),
                          np.clip(.10*lateral_velocity,-.025,.025))
        self.goal[new,:,1]=stand[:,1]+center_y[new,None]
        if stop_xy is not None:
            # For diagonal braking the endpoint is supplied in the departure
            # frame, while the Stand footprint keeps the chassis heading.
            actual_xy=np.column_stack((actual,actual_y))
            vel_xy=np.column_stack((along,lateral_velocity))
            remaining=stop_xy-actual_xy
            frac=np.clip(.10*(vel_xy*remaining).sum(1)/np.maximum(1.e-6,(remaining**2).sum(1)),0.,1.)
            stance_center=np.where(self.stage[:,None]==0,actual_xy+frac[:,None]*remaining,stop_xy)
            self.goal[new,:,:2]=stand[:,:2]+stance_center[new,None]
        self.targets[new,self.stage[new]]=self.goal[new,:,:2]
        duration=np.where(self.stage==0,8.,10.)
        u=np.clip((age-self.stage_tick)/duration,0,1)
        blend=(3-2*u)*u*u
        swing=self.start[:,:,:2]+blend[:,None,None]*(self.goal[:,:,:2]-self.start[:,:,:2])
        airborne_target=moving&~self.planted
        planned=np.where(airborne_target[:,:,None],swing,self.anchor[:,:,:2])
        # Blend measured and reference trunk translation. The remaining position
        # feedback comes from the original #28 wrench controller.
        desired_x=.75*actual-.25*travel
        target=np.empty_like(local)
        target[:,:,0]=planned[:,:,0]-desired_x[:,None]
        target[:,:,1]=planned[:,:,1]-.75*actual_y[:,None]
        target[:,:,2]=stand[:,2]
        lift=.068*np.sin(np.pi*u)**2
        initial_z=np.maximum(0.,self.start[:,:,2]-.022)
        target[:,:,2]+=moving*(lift[:,None]+initial_z*(1-blend[:,None]))
        # On approach, preload the arriving diagonal before asking the opposite
        # legs to swing; after transfer keep the new support from unloading.
        preload=.020*np.clip((u-.55)/.45,0.,1.)
        target[:,:,2]-=preload[:,None]*moving
        target[:,:,2]-=.012*((self.stage==1)[:,None]&~moving)
        if quat is not None:
            # A banked trunk can raise one foot while both legs track the same
            # nominal extension. Place the swinging foot in the world floor frame.
            world_xy=self.origin[:,None,:2]+planned[:,:,0,None]*axis[:,None]+planned[:,:,1,None]*side[:,None]
            z=.022+lift[:,None]+initial_z*(1-blend[:,None])-preload[:,None]
            relative=np.concatenate((world_xy-pos[:,None,:2],(z-pos[:,2,None])[:,:,None]),axis=2)
            rotation=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()
            measured=np.einsum('nki,nij->nkj',relative,rotation)
            target=np.where(moving[:,:,None],measured,target)
        # Preserve actuator position references through each load exchange. A
        # vertical jump at touchdown unloads the foot we just registered.
        self.transfer_offset*=.78
        self.transfer_offset[transition]=self.previous_target[transition]-target[transition]
        target+=self.transfer_offset
        self.previous_target[on]=target[on]
        self.support=on[:,None]&~airborne_target
        return target
