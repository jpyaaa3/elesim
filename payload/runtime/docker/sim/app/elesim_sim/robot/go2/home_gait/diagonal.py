"""Fixed-speed CTS cruise and contact-conditioned stop on the measured Home model."""
import numpy as np
import torch

from .equations import JOINT_ORDER, LEG_ORDER, STAND_Q, mirror
from .diagonal_brake import DiagonalBrake



class BrakeFeedback:
    """Genesis dynamics at one physics tick. Jacobians are shared by both brake stages."""
    def __init__(self, gait, sample):
        self.robot = gait.robot
        self.feet = gait.feet
        self.ids = gait.foot_ids
        self.legs = np.asarray(gait.indices)[JOINT_ORDER]
        self.angular = sample.rot.inv().apply(sample.omega)
        self.jacobians = {}

    def jacobian(self, foot):
        if foot.idx_local not in self.jacobians:
            j = self.robot.get_jacobian(foot, [-.002, 0., 0.]).detach().cpu().numpy()
            self.jacobians[foot.idx_local] = j.reshape(1, *j.shape[-2:])
        return self.jacobians[foot.idx_local]

    def mass_matrix(self):
        m = self.robot.get_mass_mat().detach().cpu().numpy()
        return m.reshape(1, *m.shape[-2:])

    def full_velocity(self):
        return self.robot.get_dofs_velocity().detach().cpu().numpy().reshape(1, -1)

    def foot_velocity(self):
        return self.robot.get_links_vel(links_idx_local=self.ids).detach().cpu().numpy().reshape(1, 4, 3)


@torch.inference_mode()
def predict(gait, sample, command, right):
    frames = gait.frames
    frames[:, :-1] = frames[:, 1:].copy()
    frames[:, -1] = np.column_stack((sample.omega*.25, sample.rot.apply([0, 0, -1]),
        command*[2, 2, .25], (sample.q-STAND_Q)[:, LEG_ORDER], sample.dq[:, LEG_ORDER]*.05, gait.action))
    if right:
        frames = frames.copy()
        frames[:, :, :9] *= [-1, 1, -1, 1, -1, 1, 1, -1, -1]
        for i in (9, 21, 33):
            frames[:, :, i:i+12] = mirror(frames[:, :, i:i+12])
    h = torch.from_numpy(frames)
    latent = gait.diagonal_actor.student_encoder(h.flatten(1))
    action = gait.diagonal_actor.actor(torch.cat((latent, h[:, -1]), dim=1)).numpy()
    gait.action = mirror(action) if right else action
    gait.cts = STAND_Q + .25*gait.action[:, JOINT_ORDER]


class DiagonalGait:
    def __init__(self, gait, velocity):
        self.velocity = np.asarray(velocity)
        self.brake = DiagonalBrake(gait.ref, gait.data['diagonal_brake'], self.velocity[None])
        self.integral = 0.

    def advance(self, gait, s):
        delta = s.pos[0, :2] - gait.origin[0, :2]
        xy = np.array([gait.axis[0] @ delta, gait.side[0] @ delta])
        yaw = s.rpy[0, 2] - gait.heading[0]
        yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
        cross_track = abs(self.velocity[0]*xy[1] - self.velocity[1]*xy[0])/np.linalg.norm(self.velocity)
        braking = gait.phase == 'brake'
        speed = np.linalg.norm(self.velocity)
        # The 32 accepted departures lag the cruise reference by up to 127 mm.
        progress_error = xy @ self.velocity/speed - speed*gait.tick*.01
        if cross_track > .10 or abs(yaw) > .20 or (not braking and not -.20 <= progress_error <= .10):
            raise ValueError('diagonal tracking')
        if gait.tick % 2 == 0:
            cmd = np.zeros((1, 3))
            if not braking:
                self.integral = np.clip(self.integral+.02*yaw, -.05, .05)
                vx, vy = self.velocity*1.09 + np.clip(1.5*(self.velocity*(gait.tick*.01)-xy), -.18, .18)
                c, sn = np.cos(yaw), np.sin(yaw)
                cmd[0] = [c*vx+sn*vy, -sn*vx+c*vy, np.clip(-5*yaw-.10*s.omega[0,2]-6*self.integral, -.55, .55)]
            predict(gait, s, cmd, self.velocity[1] < 0)
        demand = 20*(gait.cts-s.q)-.5*s.dq
        if braking:
            t = np.array([(gait.tick-round(gait.stop/.01))*.01])
            tau = self.brake.finish(BrakeFeedback(gait,s), t, s.q, s.dq, s.pos, s.rot, s.feet,
                                    s.loads, s.rot.apply(s.world_velocity), gait.heading, demand)
        else:
            tau = np.clip(demand, np.clip(23.5*(-1-s.dq/30),-23.5,0), np.clip(23.5*(1-s.dq/30),0,23.5))
        if not np.isfinite(tau).all():
            raise ValueError('nonfinite diagonal motor effort')
        if braking and t[0] >= self.brake.params[0, 0]:
            # Genesis recomputes the reference position servo on every substep
            # after the first catch. An equivalent initial torque is not the same hold.
            goal = s.q + (tau + gait.ref['kd']*s.dq)/gait.ref['kp']
            gait.loaded_stand_target = goal[0, LEG_ORDER]
            gait.robot.control_dofs_position(gait.loaded_stand_target, dofs_idx_local=gait.indices)
        else:
            effort = tau[0, LEG_ORDER]
            if gait.manual_straight() and not braking:
                effort = gait.transfer.effort(effort, s.dq[0, LEG_ORDER])
            gait.robot.control_dofs_force(effort, dofs_idx_local=gait.indices)
