"""One measured Stand-to-Stand segment. MPC owns every tick not consumed here."""
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import logging

import numpy as np
from scipy.spatial.transform import Rotation

from ..planted_stance import anchored_joint_target
from ..foot_workspace import foot_position_body
from ..locomotion.types import Go2Command
from .entry_steps import EntrySteps
from .equations import (
    DT, JOINT_ORDER, LEG_ORDER, STAND_Q, LateralGait, PivotSteps, distance, ease, mirror,
)

from .planted import SHIFTS, PlantedShift
from .straight import StraightGait
from elesim_protocol.messages import DIAGONAL_VELOCITIES

ROOT = Path(__file__).parent
REFERENCE = STAND_Q  # CTS reference in joint-major order
LOG = logging.getLogger(__name__)
STRAIGHT = ('forward', 'backward')
DIRECTION = {'forward': 1, 'backward': -1, **dict.fromkeys(SHIFTS, 1), 'left': 1, 'right': -1, 'ccw': 1, 'cw': -1,
             **{name: np.sign(vy) for name, (_, vy) in DIAGONAL_VELOCITIES.items()}}


def array(value):
    return value.detach().cpu().numpy()


@dataclass
class Sample:
    pos: np.ndarray
    rot: Rotation
    world_velocity: np.ndarray
    omega: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    feet: np.ndarray
    loads: np.ndarray

    @property
    def rpy(self):
        return self.rot.inv().as_euler('xyz')

    def planted(self):
        return (np.all(self.loads > 5.) and np.ptp(self.feet[0, :, 2]) < .01
                and np.max(abs(self.rpy[0, :2])) <= .06
                and np.linalg.norm(self.world_velocity) < .02 and np.linalg.norm(self.omega) < .08)


class HomeGait:
    def __init__(self, robot, floor, indices):
        import torch
        self.torch = torch
        self.actor = torch.jit.load(str(ROOT/'pivot.pt'), map_location='cpu').eval()
        self.diagonal_actor = torch.jit.load(str(ROOT/"diagonal_cts.pt"), map_location="cpu").eval()
        self.planted_actor = torch.jit.load(str(ROOT/"planted.pt"), map_location="cpu").eval()
        self.data = {}
        for name in ('diagonal_brake', 'loaded_stand', 'lateral_35', 'pivot_015', 'pivot_080_short_step',
                     'pivot_080_brake', 'pivot_080_phase_landing', 'forward_80_regulated_params',
                     'backward_28_centered_params','forward_80_regulated','forward_80_stand_return',
                     'backward_28_stand_return'):
            with np.load(ROOT/f'{name}.npz', allow_pickle=False) as f:
                self.data[name] = dict(f)
        self.ref = self.data['loaded_stand']
        self.robot, self.floor, self.indices = robot, floor, indices
        self.rebind(robot)

    def rebind(self, robot):
        self.robot = robot
        self.feet = [robot.get_link(f'{leg}_foot') for leg in ('FL','FR','RL','RR')]
        self.foot_ids = [foot.idx_local for foot in self.feet]
        self.clear()

    def clear(self):
        from .transfer import MovingTransfer
        self.transfer = MovingTransfer()
        self.policy = None
        self.loaded_stand_target = None
        self.packet = None
        self.packet_age = 0
        self.phase = 'idle'
        self.entry_ticks = 0
        self.entry_steps = None
        self.replanted = False
        self.alignment = None
        self.entry_origin = None
        self.segment = None
        self.entry_segment = None
        self.request_circle = self.entry_circle = None
        self.wrote_legs = False
        self.mode = None
        self.request = None
        self.solved_loads = None
        self.reason = ''
        self.loads = deque(maxlen=25)
        self.tick = self.quiet = self.airborne_ticks = 0
        self.stop = np.inf
        self.frames = np.zeros((1,5,45), np.float32)
        self.action = np.zeros((1,12))
        self.cts = STAND_Q[None].copy()

    @property
    def active(self):
        return self.phase in ('travel', 'brake')

    def receive(self, request, sequence, segment=None, brake_circle=None):
        self.request_circle = brake_circle
        self.segment = segment
        if sequence != self.packet:
            self.packet = sequence
            self.packet_age = 0
        self.request = request

    def sample(self):
        robot = self.robot
        # Copy the complete observation to CPU once per motor tick.
        tensors = (robot.get_pos(), robot.get_quat(), robot.get_vel(), robot.get_ang(),
                   robot.get_dofs_position(dofs_idx_local=self.indices),
                   robot.get_dofs_velocity(dofs_idx_local=self.indices),
                   robot.get_links_pos(links_idx_local=self.foot_ids),
                   robot.get_links_quat(links_idx_local=self.foot_ids))
        packet = array(self.torch.cat([v.reshape(-1) for v in tensors]))
        if not np.isfinite(packet).all() or not np.isfinite(self.solved_loads).all():
            raise ValueError('nonfinite gait feedback')
        pos, quat, vel, ang, q, dq, feet, foot_quat = np.split(packet,[3,7,10,13,25,37,49])
        rotation = Rotation.from_quat(quat[[1,2,3,0]][None]).inv()
        foot_rot = Rotation.from_quat(foot_quat.reshape(4,4)[:,[1,2,3,0]])
        feet = feet.reshape(4,3) + foot_rot.apply([-.002,0,0])
        return Sample(pos[None], rotation, vel[None], rotation.apply(ang[None]),
                      q[None,JOINT_ORDER], dq[None,JOINT_ORDER], feet[None], self.solved_loads)

    def capture_loads(self):
        contacts = self.robot.get_contacts(with_entity=self.floor, is_padded=True)
        normal = contacts['force_a'][...,2].abs() * contacts['valid_mask']
        loads = self.torch.stack([(normal*((contacts['link_a']==f.idx) |
                                  (contacts['link_b']==f.idx))).sum() for f in self.feet])
        self.solved_loads = array(loads)[None]

    def in_stand(self, sample):
        if not sample.planted():
            return False
        local_feet = sample.rot.apply((sample.feet-sample.pos[:,None])[0])
        return (np.max(abs(sample.q-self.ref['joints'])) <= np.deg2rad(3)
                and np.max(np.linalg.norm(local_feet[:,:2]-self.ref['feet'][:,:2],axis=1)) <= .01
                and abs(sample.pos[0,2]-self.ref['body'][2]) <= .01
                and np.max(abs(sample.rpy[0,:2]-self.ref['rpy'][:2])) <= np.deg2rad(1))

    def entry_measurement(self, s):
        local = s.rot.apply((s.feet-s.pos[:, None])[0])
        return dict(height_m=float(s.pos[0,2]), height_goal_m=float(self.ref['body'][2]),
                    tilt_error_rad=(s.rpy[0,:2]-self.ref['rpy'][:2]).tolist(),
                    foot_xy_errors_m=np.linalg.norm(local[:,:2]-self.ref['feet'][:,:2],axis=1).tolist(),
                    leg_errors_rad=(s.q[0]-self.ref['joints']).tolist(),
                    foot_loads_n=s.loads.ravel().tolist(), feet_z_span_m=float(np.ptp(s.feet[0,:,2])),
                    speed_m_s=float(np.linalg.norm(s.world_velocity)), omega_rad_s=float(np.linalg.norm(s.omega)))

    def prepare_entry_feet(self, s, mpc):
        """Run a measured single-foot transfer or finish in loaded Stand."""
        if self.replanted:
            origin, rotation = self.entry_origin
            if (np.linalg.norm(s.pos-origin) > .03 or
                    (rotation.inv()*s.rot.inv()[0]).magnitude() > .05 or np.min(s.loads)<=5. or
                    np.max(np.linalg.norm(s.feet-self.settle_anchors,axis=2)) > .01):
                raise ValueError('replanted Stand left checked support')
            blend = float(ease((self.entry_ticks-self.settle_start)*DT/.65))
            target = self.settle_target + blend*(STAND_Q[LEG_ORDER]-self.settle_target)
            self.robot.control_dofs_position(target,dofs_idx_local=self.indices)
            return
        if self.entry_steps is not None:
            cmd = self.entry_steps.command(s, mpc._foot_lower, mpc._foot_upper)
            if cmd is not None:
                self.robot.control_dofs_position(cmd, dofs_idx_local=self.indices)
                self.wrote_legs = True
            else:
                self.entry_origin = self.entry_steps.origin, self.entry_steps.rotation
                self.settle_anchors = s.feet.copy()
                self.settle_target = self.entry_steps.commanded.ravel().copy()
                self.settle_start = self.entry_ticks
                self.robot.set_dofs_kp(self.ref['kp'][LEG_ORDER],dofs_idx_local=self.indices)
                self.robot.set_dofs_kv(self.ref['kd'][LEG_ORDER],dofs_idx_local=self.indices)
                self.entry_steps = None
                self.replanted = True
            return
    def align_stand(self, s, mpc):
        """Prefer planted alignment before stepping into the required footprint."""
        if self.entry_steps is not None or self.replanted:
            self.prepare_entry_feet(s, mpc)
            return
        if self.alignment is None:
            report = self.entry_measurement(s)
            print(f'[home-gait] segment={self.segment} entry={report}', flush=True)
            if not s.planted():
                raise ValueError('entry requires stationary loaded feet')
            rot = s.rot.inv()[0]
            dest = s.pos[0].copy()
            dest[2] = self.ref['body'][2]
            final = Rotation.from_euler('xyz', [*self.ref['rpy'][:2], s.rpy[0,2]])
            angle = (rot.inv()*final).as_rotvec()
            shift = rot.inv().apply(dest-s.pos[0])
            if np.linalg.norm(shift) > .03 or np.linalg.norm(angle) > .05:
                raise ValueError('alignment outside checked body sweep')
            future = final.inv().apply(s.feet[0]-dest)
            if np.max(np.linalg.norm(future[:,:2]-self.ref['feet'][:,:2],axis=1)) > .01:
                manual_entry = self.entry_segment == 'teleop-' + self.mode
                automatic_pivot = (self.entry_segment and not self.entry_segment.startswith('teleop-')
                                   and self.mode in ('cw', 'ccw'))
                if not (manual_entry or automatic_pivot):
                    raise ValueError('fixed feet cannot reach policy footprint')
                targets = dest + final.apply(self.ref['feet'])
                stance = mpc._stance_hold
                held = mpc._standing_q if stance is None else stance.command
                self.entry_steps = EntrySteps(s, targets, held, mpc._config.stand_kp)
                self.prepare_entry_feet(s, mpc)
                return
            q = s.q[0,LEG_ORDER]
            feet = np.array([foot_position_body(i,v) for i,v in enumerate(q.reshape(4,3))])
            stance = mpc._stance_hold
            held = mpc._standing_q if stance is None else stance.command
            preload = np.asarray(held)-q
            lower, upper = mpc._foot_lower, mpc._foot_upper
            end = anchored_joint_target(feet,shift,Rotation.from_rotvec(angle).as_matrix(),lower,upper)
            if np.max(abs(end-self.ref['joints'][LEG_ORDER])) > np.deg2rad(3):
                raise ValueError('fixed feet cannot reach policy leg angles')
            self.entry_origin = (s.pos.copy(), rot)
            self.alignment = (s.feet.copy(),feet,shift,angle,preload,lower,upper,self.entry_ticks)
        anchors, feet, shift, angle, preload, lower, upper, start = self.alignment
        origin, rotation = self.entry_origin
        if (np.linalg.norm(s.pos-origin) > .03 or
                (rotation.inv()*s.rot.inv()[0]).magnitude() > .05):
            raise ValueError('alignment left checked body sweep')
        if np.min(s.loads)<=5 or np.max(np.linalg.norm(s.feet-anchors,axis=2))>.01:
            raise ValueError('alignment lost planted support')
        fraction = float(ease((self.entry_ticks-start)*DT/.8))
        q = anchored_joint_target(feet, fraction*shift, Rotation.from_rotvec(fraction*angle).as_matrix(),
                                  lower, upper) + preload
        if np.any(q<lower.ravel()) or np.any(q>upper.ravel()):
            raise ValueError('loaded alignment exceeds leg limits')
        self.robot.control_dofs_position(q, dofs_idx_local=self.indices)
        self.wrote_legs = True

    def begin(self,s):
        self.origin = s.pos.copy()
        self.heading = s.rpy[:,2].copy()
        self.axis = np.column_stack((np.cos(self.heading),np.sin(self.heading)))
        self.side = self.axis[:,::-1]*[-1,1]
        self.sign = np.array([DIRECTION[self.mode]])
        load = np.mean(self.loads,axis=0)
        self.pivot = self.mode in ('cw','ccw')
        if self.mode in DIAGONAL_VELOCITIES or self.manual_straight():
            from .diagonal import DiagonalGait
            # Teleop can release during the first stride, from a live loaded Stand.
            # The recorded straight trials require their recorded idle and stop phase.
            velocity = ((.8 if self.mode == 'forward' else -.8, 0.) if self.manual_straight()
                        else DIAGONAL_VELOCITIES[self.mode])
            self.policy = DiagonalGait(self, velocity)
        elif self.mode in STRAIGHT:
            self.policy = StraightGait(self,s)
        elif self.mode in SHIFTS:
            self.policy = PlantedShift(self,s)
        elif self.pivot:
            self.policy = PivotSteps(self.ref,self.data['pivot_080_short_step']['params'][None],
                self.sign,self.origin,self.heading,s.rot,s.feet,load,.8,self.data['pivot_080_brake']['brake'][None])
            self.policy.phase_table = self.data['pivot_080_phase_landing']
        else:
            weight = load.sum(1)
            offset = s.rot.apply((s.feet*load[:,:,None]).sum(1)/weight[:,None]-s.pos)
            offset[:,2] = 0.
            self.policy = LateralGait(self.ref,self.data['lateral_35']['params'][None],self.sign,
                                      self.axis,self.side,weight,offset)
        self.robot.set_dofs_kp(self.ref['kp'][LEG_ORDER],dofs_idx_local=self.indices)
        self.robot.set_dofs_kv(self.ref['kd'][LEG_ORDER],dofs_idx_local=self.indices)
        self.phase = 'travel'
        LOG.info("Home gait entered %s", self.mode)

    def predict_pivot(self,s,t,cmd):
        sign = DIRECTION[self.mode]
        polar = np.array([1,sign,1])
        def canonical(q):
            return mirror(q) if sign < 0 else q
        sensors = np.column_stack((s.omega*polar*sign*.25,s.rot.apply([0,0,-1])*polar,
            cmd*[2,2,.25]*[1,sign,sign],canonical((s.q-REFERENCE)[:,LEG_ORDER]),
            canonical(s.dq[:,LEG_ORDER])*.05,self.action))
        self.frames[:,:-1] = self.frames[:,1:].copy()
        self.frames[:,-1] = sensors
        with self.torch.inference_mode():
            action = self.actor(self.torch.from_numpy(self.frames),
                                self.torch.tensor([[0.,0.,1.,0.,0.,0.]])).numpy()
        self.action = ease(t/.22)*action
        self.cts = REFERENCE+.25*canonical(action)[:,JOINT_ORDER]

    def manual_straight(self):
        return self.mode in STRAIGHT and self.entry_segment == 'teleop-' + self.mode

    def warm_actor(self, s):
        if self.mode in DIAGONAL_VELOCITIES or self.manual_straight():
            from .diagonal import predict
            predict(self, s, np.zeros((1,3)), right=False)
        elif self.mode in ('cw','ccw'):
            self.predict_pivot(s,0.,np.zeros((1,3)))

    def advance(self,s):
        if self.mode in DIAGONAL_VELOCITIES or self.mode in STRAIGHT or self.mode in SHIFTS:
            self.policy.advance(self, s)
            self.tick += 1
            return
        t = self.tick*DT
        delta = s.pos[:,:2]-self.origin[:,:2]
        x,y = (delta*self.axis).sum(1),(delta*self.side).sum(1)*self.sign
        vx,vy = (s.world_velocity[:,:2]*self.axis).sum(1),(s.world_velocity[:,:2]*self.side).sum(1)*self.sign
        yaw = s.rpy[:,2]-self.heading
        yaw = np.arctan2(np.sin(yaw),np.cos(yaw))*self.sign
        if self.pivot:
            desired = .8*min(t,self.stop)
            error = np.arctan2(np.sin(desired-yaw),np.cos(desired-yaw))
            if np.linalg.norm(delta)>.05 or abs(error[0])>.28:
                raise ValueError('pivot tracking')
            vel = s.rot.apply(s.world_velocity)
            if self.tick%2==0:
                cmd = np.zeros((1,3))
                cmd[:,:2] = np.clip(4*s.rot.apply(self.origin-s.pos)[:,:2]-.3*vel[:,:2],-.2,.2)
                cmd[:,2] = self.sign*np.clip((.8+self.data['pivot_015']['params'][6])*(t<self.stop)+2*error,-.95,.95)
                self.predict_pivot(s,t,cmd)
            goal = self.policy.step(t,self.stop,s.pos,s.rot,vel,s.omega,s.q,s.feet,s.loads,self.cts)
        else:
            if abs(x[0])>.05 or abs(y[0]-distance(t,self.stop))>.10 or abs(yaw[0])>.20:
                raise ValueError('lateral tracking')
            goal = self.policy.step(t,self.stop,s.pos,s.rot,s.world_velocity,s.omega,s.q,s.feet,
                                    s.loads,s.rpy,(x,y,vx,vy,yaw))
        kp,kd = self.ref['kp'],self.ref['kd']
        tau = np.clip(kp*(goal-s.q)-kd*s.dq,np.clip(23.5*(-1-s.dq/30),-23.5,0),
                      np.clip(23.5*(1-s.dq/30),0,23.5))
        target = (s.q+(tau+kd*s.dq)/kp)[0,LEG_ORDER]
        if not np.isfinite(target).all():
            raise ValueError('nonfinite motor target')
        self.robot.control_dofs_position(target,dofs_idx_local=self.indices)
        self.tick += 1
        if self.tick == 1:
            print(f"[home-gait] segment={self.segment} first motor output={self.mode}", flush=True)

    def handoff(self,mpc,reason):
        LOG.info("Home gait %s -> MPC at tick %d (%s)", self.mode, self.tick, reason)
        print(f"[home-gait] segment={self.segment} mode={self.mode} outputs={self.tick} handoff={reason}", flush=True)
        if isinstance(self.policy, PlantedShift):
            print(f"[home-gait] {self.mode} feet=FL,FR,RL,RR "
                  f"min_load_n={self.policy.min_load.round(3).tolist()} "
                  f"max_slip_mm={(1000*self.policy.max_slip).round(3).tolist()}", flush=True)
        self.reason = reason
        if not self.wrote_legs and self.tick == 0:
            self.phase = 'mpc'
            return
        self.phase = 'landing'
        mpc.set_command(Go2Command())
        if reason == 'stand' and self.loaded_stand_target is not None:
            mpc.adopt_external_stand(self.loaded_stand_target)
        else:
            mpc.resume_from_external_gait()

    def reached_local_brake(self, sample):
        if self.entry_circle is None:
            return False
        x, y, radius = self.entry_circle
        return np.hypot(sample.pos[0, 0]-x, sample.pos[0, 1]-y) >= radius

    @staticmethod
    def arm_allows(mode, arm_home):
        # Planted translations control only the legs. Walking policies still
        # require their calibrated arm configuration, including during braking.
        return arm_home or mode in SHIFTS

    def drive(self,mpc,arm_home,moving):
        req = self.request
        # Pilot reserves half a second of travel beyond its latest clearance
        # check. Enforce that lease in physics time even during accelerated Sim.
        if self.packet is not None:
            self.packet_age += 1
            neutral_stop = req == 'brake' and self.segment == 'teleop-brake' and not moving
            if self.packet_age > 50 and req is not None and not neutral_stop:
                mpc.set_command(Go2Command())
                moving = False
                req = None
        if self.phase=='landing':
            mpc.set_command(Go2Command())
            if mpc.locomotion_stage=='stand':
                self.phase='mpc'
            return False
        live = (hasattr(mpc, 'take_running_gait') and mpc._solver.backend == 'jax_mppi'
                and self.packet is not None and self.packet_age <= 50 and self.request_circle is None)
        if self.phase == 'mpc':
            if (live and req in STRAIGHT and self.segment == 'teleop-'+req
                    and moving and arm_home and not mpc.fault_reason):
                try:
                    if self.transfer.enter(self, mpc, req):
                        if self.phase == 'travel':
                            self.advance(self.sample())
                            return True
                        return False
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    self.handoff(mpc, str(exc))
                    return False
            else:
                self.transfer.wait = 0
            # Other modes still require a measured Stand before entry.
            if (req in DIRECTION and self.segment == 'teleop-'+req
                    and req != self.mode and self.arm_allows(req, arm_home) and not mpc.fault_reason):
                mpc.set_command(Go2Command())
                if mpc.locomotion_stage == 'stand':
                    packet, age = self.packet, self.packet_age
                    segment, circle = self.segment, self.request_circle
                    self.clear()
                    self.receive(req, packet, segment, circle)
                    self.packet_age = age
                return False
            if not moving and req not in DIRECTION and mpc.locomotion_stage=='stand':
                packet, age = self.packet, self.packet_age
                self.clear()
                self.packet, self.packet_age = packet, age
            return False
        if self.phase=='idle':
            if req not in DIRECTION or not self.arm_allows(req, arm_home) or mpc.locomotion_stage!='stand' or mpc.fault_reason:
                if moving:
                    self.phase='mpc'
                return False
            self.entry_segment=self.segment
            self.entry_circle=self.request_circle
            self.mode=req
            self.phase='entry'
        try:
            if self.phase=='entry':
                self.entry_ticks += 1
                mpc.set_command(Go2Command())
                if (req!=self.mode or self.segment!=self.entry_segment or not self.arm_allows(self.mode, arm_home) or mpc.fault_reason
                        or self.request_circle != self.entry_circle):
                    self.handoff(mpc,'entry withdrawn')
                    return False
                if self.entry_ticks > (1350 if self.entry_steps is not None or self.replanted else 150):
                    self.handoff(mpc,'entry timeout')
                    return False
                if mpc.locomotion_stage != 'stand':
                    self.handoff(mpc,'MPC left Stand during entry')
                    return False
                if self.solved_loads is None:
                    mpc.set_command(Go2Command())
                    return False
                s=self.sample()
                if self.reached_local_brake(s):
                    self.handoff(mpc,'entry reached local brake')
                    return False
                ready = self.entry_steps is None and self.in_stand(s)
                if not ready or ((self.replanted or self.alignment is not None) and len(self.loads)<24):
                    self.align_stand(s, mpc)
                    if not ready:
                        self.loads.clear()
                        self.frames.fill(0.)
                        self.action.fill(0.)
                    if not ready or len(self.loads)<24:
                        if ready:
                            self.loads.append(s.loads)
                            if len(self.loads)%2:
                                self.warm_actor(s)
                        return True
                self.loads.append(s.loads)
                if len(self.loads)%2:
                    self.warm_actor(s)
                if len(self.loads)<25:
                    mpc.set_command(Go2Command())
                    return False
                self.begin(s)
            else:
                s=self.sample()
            self.airborne_ticks = self.airborne_ticks+1 if np.max(s.loads)<1. else 0
            if (not self.arm_allows(self.mode, arm_home) or req is None or mpc.fault_reason or self.airborne_ticks>=10 or
                    np.max(abs(s.rpy[0,:2]))>.22 or s.pos[0,2]<.20):
                self.handoff(mpc,'outside gait envelope')
                return False
            if live and self.phase == 'travel' and self.manual_straight():
                exit_status = self.transfer.exit(self,mpc,s)
                if exit_status is True:
                    return False
                if exit_status is None:
                    self.advance(s)
                    return True
            if (req!=self.mode or self.segment!=self.entry_segment or self.reached_local_brake(s)
                    or self.request_circle!=self.entry_circle) and self.phase=='travel':
                self.stop=self.tick*DT
                self.phase='brake'
                LOG.info("Home gait %s braking at tick %d", self.mode, self.tick)
            diagonal = self.mode in DIAGONAL_VELOCITIES
            quiet_ticks = 100 if diagonal or self.mode in STRAIGHT else 12
            settle_start = self.stop if diagonal or self.mode in STRAIGHT else self.stop+1.03
            self.quiet = self.quiet+1 if self.tick*DT>=settle_start and self.in_stand(s) else 0
            if self.mode in STRAIGHT and self.loaded_stand_target is None:
                self.quiet = 0
            if self.quiet>=quiet_ticks or self.tick*DT>self.stop+2.2:
                self.handoff(mpc,'stand' if self.quiet>=quiet_ticks else 'brake timeout')
                return False
            self.advance(s)
            return True
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            self.handoff(mpc,str(exc))
            return False
