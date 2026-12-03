"""Opt-in CTS driver for Sim flat forward walking, in FL/FR/RL/RR order."""
from collections import deque
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .locomotion.types import Go2Command


class FlatCts:
    reference = np.array([.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5])
    digest = '3e102d0d5e69aebd25e071bcdd87637596561111f924b160ed5ceb0d5c70f400'

    def __init__(self, path, dt):
        import torch
        path = Path(path)
        if sha256(path.read_bytes()).hexdigest() != self.digest or abs(dt - .01) > 1e-9:
            raise ValueError('CTS requires the verified actor and 100 Hz leg control')
        self.torch = torch
        self.policy = torch.jit.load(str(path), map_location='cpu').eval()
        self.history = deque(maxlen=5)
        self.clear()

    def clear(self):
        self.history.clear()
        self.previous = np.zeros(12)
        self.goal = self.reference.copy()
        self.command = np.zeros(3)
        self.enabled = False
        self.active = False
        self.landing = False
        self.tick = 0
        self.fault = None

    def output(self, obs):
        with self.torch.inference_mode():
            result = self.policy(self.torch.as_tensor(obs, dtype=self.torch.float32)[None])
            action = result.numpy().reshape(12)
        if not np.isfinite(action).all():
            raise ValueError('invalid CTS action')
        return action

    def drive(self, robot, indices, mpc):
        def read(tensor):
            return tensor.detach().cpu().numpy().reshape(-1)
        eligible = self.enabled and self.fault is None and np.allclose(self.command, [.5, 0., 0.], rtol=0, atol=1e-6)
        if self.active and not eligible:
            self.active = False
            self.landing = True
            self.history.clear()
            mpc.resume_from_external_gait()
        if self.landing:
            if mpc.locomotion_stage != 'stand':
                mpc.set_command(Go2Command())
                return False
            mpc.set_command(Go2Command(*self.command))
            self.landing = False
        if not eligible or mpc.fault_reason:
            self.history.clear()
            self.tick = 0
            return False
        q = read(robot.get_dofs_position(dofs_idx_local=indices))
        dq = read(robot.get_dofs_velocity(dofs_idx_local=indices))
        if self.tick % 2 == 0:
            quat = read(robot.get_quat())
            inv = Rotation.from_quat(quat[[1, 2, 3, 0]]).inv()
            omega = inv.apply(read(robot.get_ang()))
            # MPC does not issue CTS actions. Measured posture is the seed for
            # the previous-target channel during the five-frame handoff.
            previous = self.previous if self.active else (q - self.reference) / .25
            obs = np.r_[omega*.25, inv.apply([0., 0., -1.]), self.command*[2, 2, .25],
                        q-self.reference, dq*.05, previous]
            self.history.append(obs)
            try:
                if not self.active and len(self.history) == 5:
                    self.policy.reset()
                    for sample in list(self.history)[:-1]:
                        self.output(sample)
                    self.active = True
                if self.active:
                    self.previous = self.output(obs)
                    self.goal = self.reference + .25 * self.previous
            except (ValueError, RuntimeError) as exc:
                self.fault = str(exc)
                if self.active:
                    self.active = False
                    self.landing = True
                    mpc.resume_from_external_gait()
                    mpc.set_command(Go2Command())
                return False
        self.tick += 1
        if self.active:
            torque = 20*(self.goal-q) - .5*dq
            robot.control_dofs_force(np.clip(torque, np.clip(23.5*(-1-dq/30), -23.5, 0),
                                              np.clip(23.5*(1-dq/30), 0, 23.5)), dofs_idx_local=indices)
        return self.active
