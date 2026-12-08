"""Fixed-displacement Home primitives, with a new origin only on entry."""
import numpy as np

from .equations import JOINT_ORDER, LEG_ORDER, STAND_Q, leg_angles, mirror
from .straight import bounded_effort
from .straight_tracking import foot_offsets

SHIFTS = {'shift_forward': (.010,0.), 'shift_backward': (-.025,0.),
          'shift_left': (0.,.025), 'shift_right': (0.,-.025)}


class PlantedShift:
    def __init__(self,gait,s):
        self.xy = np.array(SHIFTS[gait.mode])
        self.world = self.xy[0]*gait.axis[0]+self.xy[1]*gait.side[0]
        self.feet = s.feet.copy()
        self.initial = (s.q-STAND_Q)[:,LEG_ORDER]
        # Match the already loaded Stand torque when entering the 20/.5 servo.
        self.anchor = ((s.q-STAND_Q)+(gait.ref['kp']*(STAND_Q-s.q)
                        +(.5-gait.ref['kd'])*s.dq)/20)[:,LEG_ORDER]/.25
        self.target = STAND_Q.copy()
        self.terminal = None
        self.hold_target = None
        self.fore_aft_trim = 0.
        self.min_load = np.full(4, np.inf)
        self.max_slip = np.zeros(4)

    def position_target(self, gait, s):
        # Preserve the force servo's supporting effort when the Stand servo takes over.
        demand = bounded_effort(20*(self.target-s.q)-.5*s.dq, s.dq)
        return s.q + (demand + gait.ref['kd']*s.dq)/gait.ref['kp']

    def advance(self,gait,s):
        drift = np.linalg.norm(s.feet[0, :, :2] - self.feet[0, :, :2], axis=1)
        self.min_load = np.minimum(self.min_load, s.loads[0])
        self.max_slip = np.maximum(self.max_slip, drift)
        low = s.loads[0] <= 1.
        slipped = drift > .01
        if np.any(low | slipped):
            feet = ("FL", "FR", "RL", "RR")
            details = ", ".join(
                f"{feet[i]} load={s.loads[0,i]:.3f}N slip={1000*drift[i]:.3f}mm "
                f"low={bool(low[i])} slipped={bool(slipped[i])}"
                for i in np.flatnonzero(low | slipped))
            raise ValueError(f"planted shift lost anchored support ({details})")
        if gait.phase=='brake':
            if self.terminal is None:
                self.terminal = self.target.copy()
                if self.xy[0] and self.hold_target is None:
                    self.terminal = self.position_target(gait, s)
            u=np.clip((gait.tick*.01-gait.stop)/.5,0,1)
            self.target=self.terminal+(STAND_Q-self.terminal)*u*u*(3-2*u)
            gait.robot.control_dofs_position(self.target.reshape(12)[LEG_ORDER],dofs_idx_local=gait.indices)
            if u==1:
                gait.loaded_stand_target=STAND_Q[LEG_ORDER].copy()
            return
        if self.xy[0] and gait.tick >= (40 if self.xy[0] > 0 else 100):
            # The trained ramp produces the shift. Hold its endpoint from measured
            # body error, so a continuing actor output cannot wind up in the hold.
            if self.hold_target is None:
                self.hold_target = self.position_target(gait, s)
                self.hold_feet = foot_offsets(self.hold_target[0, LEG_ORDER].reshape(4, 3))
            error = (self.world - (s.pos-gait.origin)[0, :2]) @ gait.axis[0]
            limit = abs(self.xy[0]) + .01  # one requested stroke plus anchor tolerance
            self.fore_aft_trim = np.clip(self.fore_aft_trim + .01*error, -limit, limit)
            feet = self.hold_feet.copy()
            feet[:, 0] -= self.fore_aft_trim
            delta = (leg_angles(feet)-leg_angles(self.hold_feet)).reshape(1, 12)
            self.target = self.hold_target + delta[:, JOINT_ORDER]
            gait.robot.control_dofs_position(self.target[0, LEG_ORDER], dofs_idx_local=gait.indices)
            return
        if gait.tick%2==0:
            t=gait.tick//2+1
            context=np.zeros((1,45),np.float32)
            context[:,3]=context[:,6]=1
            frames=gait.frames
            if self.xy[1]:
                # The accepted common-Stand pair uses the canonical leftward
                # ramp and reflects its complete joint target for rightward shifts.
                fraction=min(1.,t/50)
                context[:,20]=context[:,44]=.025
                context[:,21]=fraction
                context[:,5]=(1-fraction)*.025
                frames=np.zeros_like(frames)
            else:
                gravity=s.rot.apply([0,0,-1])
                frames[:,:-1]=frames[:,1:].copy()
                frames[:,-1]=np.column_stack((s.omega*.25,gravity,np.zeros((1,3)),
                    (s.q-STAND_Q)[:,LEG_ORDER],s.dq[:,LEG_ORDER]*.05,gait.action))
                relative=self.world-(s.pos-gait.origin)[0,:2]
                context[:,4:6]=s.rot.apply([*relative,0])[:,:2]
                context[:,7:19]=self.anchor
                context[:,19:21]=s.rot.apply([*self.world,0])[:,:2]
                context[:,21]=min(1.,t/(20 if self.xy[0]>0 else 50))
                drift=s.feet[0,:,:2]-self.feet[0,:,:2]
                context[:,22:30]=(drift@s.rot.as_matrix()[0,:2,:2].T).reshape(1,8)
                context[:,30]=gait.origin[0,2]-s.pos[0,2]
                context[:,31:43]=self.initial
                context[:,43]=self.xy[0]>0
            torch=gait.torch
            with torch.inference_mode():
                action=gait.planted_actor(torch.from_numpy(frames),torch.from_numpy(context)).numpy()
            gait.action=action
            scale=.1484 if self.xy[1] else 1.
            target=STAND_Q+.25*scale*action[:,JOINT_ORDER]
            if self.xy[1]<0:
                target=mirror(target[:,LEG_ORDER])[:,JOINT_ORDER]
            self.target=target
        if not np.isfinite(self.target).all():
            raise ValueError('nonfinite planted shift')
        if self.xy[1]:
            gait.robot.control_dofs_position(self.target[0,LEG_ORDER],dofs_idx_local=gait.indices)
        else:
            tau=bounded_effort(20*(self.target-s.q)-.5*s.dq,s.dq)
            gait.robot.control_dofs_force(tau[0,LEG_ORDER],dofs_idx_local=gait.indices)
