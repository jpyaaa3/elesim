"""Live handovers between the manual CTS straight gait and JAX MPPI turns."""
from collections import deque

import numpy as np

from ..locomotion.types import Go2Command


class MovingTransfer:
    def __init__(self):
        self.command = Go2Command()
        self.load = deque(maxlen=4)
        self.previous = None
        self.wait = 0
        self.blend = 0

    def enter(self, gait, mpc, req):
        """Keep MPPI driving while priming five CTS frames. False uses the Stand path."""
        sign = 1 if req == 'forward' else -1
        if (abs(self.command.vx - sign*.8) > 1e-6 or self.command.vy or self.command.yaw_rate
                or mpc.locomotion_stage != 'walk' or mpc._settling or
                mpc._cmd.vx * sign < .4 or mpc._walking_recovery):
            return False
        # Stop sampling after the admission window. Keep the current
        # controller until a new request instead of forcing an unsafe jump.
        if self.wait >= 60:
            return True
        # Arm position writes can invalidate live Genesis contacts. Use
        # the forces captured immediately after the preceding solve.
        gait.solved_loads = mpc._normal_contact_forces()[None]
        s = gait.sample()
        self.wait += 1
        if self.wait % 2:
            from .diagonal import predict
            predict(gait, s, np.array([[sign*.8,0.,0.]]), False)
        v = s.rot.apply(s.world_velocity)[0]
        loads = s.loads[0]
        if (self.wait < 10 or s.pos[0,2] < .20 or abs(s.omega[0,2]) > .5 or abs(v[1]) > .3 or
            v[0]*sign < .35 or np.max(abs(s.rpy[0,:2])) > .14 or
            not any(np.all(loads[p] > 10) and np.all(mpc._contact_gait.confirmed[p])
                    for p in ([0,3],[1,2]))):
            return True
        gait.mode = req
        gait.entry_segment = gait.segment
        gait.entry_circle = None
        gait.tick = gait.quiet = gait.airborne_ticks = 0
        gait.stop = np.inf
        gait.loads.append(s.loads)
        self.previous = mpc._tau_hold.copy()
        self.blend = 4
        self.load.clear()
        mpc._set_stand_actuation()
        gait.begin(s)
        gait.wrote_legs = True
        self.wait = 0
        return True

    def effort(self, torque, rates):
        if self.blend:
            torque = self.previous + (torque-self.previous) / (self.blend+1)
            # The last MPPI effort was bounded at a different motor speed.
            torque = np.clip(torque, np.clip(23.5*(-1-rates/30), -23.5, 0),
                             np.clip(23.5*(1-rates/30), 0, 23.5))
            self.blend -= 1
        self.previous = torque.copy()
        return torque

    def exit(self, gait, mpc, sample):
        """True transfers now, None waits one tick, False uses ordinary gait logic."""
        self.load.append(mpc._normal_contact_forces().copy())
        cmd = self.command
        sign = 1 if gait.mode == 'forward' else -1
        if (gait.request != 'brake' or gait.segment != 'teleop-brake' or
                abs(cmd.vx - sign*.8) > 1e-6 or cmd.vy or abs(abs(cmd.yaw_rate)-.8)>1e-6):
            self.wait = 0
            return False
        self.wait += 1
        if self.wait > 28:
            return False
        if self.previous is not None and len(self.load) == 4 and mpc.take_running_gait(
                self.load, sample, self.previous, cmd):
            gait.phase = 'mpc'
            gait.mode = None
            self.wait = 0
            return True
        return None
