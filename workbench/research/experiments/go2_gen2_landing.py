"""Offline lateral braking intervention on the swing leg alone."""
import numpy as np

if __package__:
    from .go2_compound_finish import LoadedFinish
else:
    from go2_compound_finish import LoadedFinish


def can_retarget(previous, current, gap, displacement):
    # LoadedFinish can close a residual of at most 50 mm per axis when
    # blending the stance and flight commands back together.
    return (previous is not None and 0.<=previous<=5. and 0.<=current<=5.
            and gap>.005 and np.max(abs(displacement[:2]))>.05)


class Landing(LoadedFinish):
    def __init__(self,ref,stand):
        super().__init__(ref,stand)
        self.previous=None
        self.decisions=[]

    def _place(self,s):
        leg=self.leg
        loads=s.loads[0]
        if leg is not None and self.step==self.swing_ticks//2:
            old=None if self.previous is None else self.previous[leg]
            toe=s.feet[0,leg]
            gap=toe[2]-np.median(np.delete(s.feet[0,:,2],leg))
            shift=self.targets[leg]-self.anchors[leg]
            change=can_retarget(old,loads[leg],gap,shift)
            self.decisions.append(np.r_[self.age,leg,self.step,-1. if old is None else old,
                                        loads[leg],gap,shift,change])
            if change:
                # Swing weight is one at this instant. No change to measured
                # contact, preload, phase duration or permission to lift next.
                self.anchors[leg]=self.targets[leg]
        self.previous=loads.copy()
        return super()._place(s)


class ResidualSpeed:
    """One horizontal damping pulse after four feet have accepted the body."""
    def __init__(self):
        self.pending = None
        self.active = False
        self.age = 0

    def observe(self, phase, loads, velocity, gyro):
        if (phase != "hold" or min(loads) <= 5. or np.linalg.norm(gyro) >= .10):
            self.pending = None
            if self.active:
                self.age = 16
            return None
        planar = np.array([velocity[0],velocity[1],0.], dtype=float)
        previous,self.pending = self.pending,planar
        if previous is None:
            return None
        if not self.active:
            # Require two consecutive samples above twice the quiet speed.
            if min(np.linalg.norm(previous),np.linalg.norm(planar)) <= .04 or previous@planar<=0.:
                return None
            self.active = True
        if self.age>=16:
            return None
        self.age += 1
        # Only oppose components expected to persist for the next two ticks.
        future = planar + 2.*(planar-previous)
        rate = np.sign(planar)*np.minimum(abs(planar),abs(future))
        rate[planar*future<=0.] = 0.
        return 1,rate*min(1.,(16-self.age)/8.)


class BrakedLanding(Landing):
    def __init__(self, ref, stand):
        super().__init__(ref,stand)
        if __package__:
            from .go2_gen2_terminal import Terminal
        else:
            from go2_gen2_terminal import Terminal
        self.brake=Terminal()
        self.brake.observer=ResidualSpeed()

    def command(self, s, tau):
        goal=super().command(s,tau)
        if self.fault or goal is None or self.phase!="hold":
            return goal
        return self.brake.apply(self.age,self.phase,s,self.kp,goal)
