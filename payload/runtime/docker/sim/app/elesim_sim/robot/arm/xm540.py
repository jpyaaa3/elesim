"""Mode 5 equivalent model. Angles in Sim are per hinge, not shaft angles."""
from dataclasses import dataclass
import math

import numpy as np

from elesim_protocol.arm_speed import motor_speed_limits

AMP = .00269
RPM_UNIT = .229 * math.tau / 60
ACC_UNIT = 214.577 * math.tau / 3600
# See Native Robot tick_for_degrees (endpoint-inclusive), not encoder resolution.
RAW_MAX = 4095
NORMAL = ((1200,0,0),(1200,0,0),(1200,0,4),(1200,0,2))
COMPLIANT = ((110,0,8),(950,0,55),(400,0,360),(100,0,90))
MODELS = ('XM540-W150','XM540-W150','XM540-W270','XM540-W150')
STALL_NM = (7.3,7.3,10.6,7.3)
FREE_RPM = (53,53,30,53)


@dataclass(frozen=True)
class MotorSettings:
    profile: str = 'normal'
    position_pid: tuple = NORMAL
    goal_current_ma: tuple = (4400,)*4

    def __post_init__(self):
        if self.profile not in ('normal','compliant'):
            raise ValueError('motor_profile must be normal or compliant')
        if len(self.position_pid)!=4 or any(len(row)!=3 or row[0]<=0 or
                any(type(v) is not int or not 0<=v<=16383 for v in row) for row in self.position_pid):
            raise ValueError('expected four XM540 position PID triples with positive P')
        if len(self.goal_current_ma)!=4 or any(type(v) is not int or not 3<=v<=4400 for v in self.goal_current_ma):
            raise ValueError('expected four XM540 current caps in 3..4400 mA')

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg.arm_motor_profile, cfg.arm_position_pid, cfg.arm_goal_current_ma)

    @property
    def gains(self):
        return COMPLIANT if self.profile == 'compliant' else self.position_pid

    @property
    def current_raw(self):
        return tuple(min(ma,4000 if self.profile=='compliant' else 4400)*100//269
                     for ma in self.goal_current_ma)


class MotorBank:
    """Four virtual motors. All effort limits are expressed at the driven DOF."""
    def __init__(self, params, mapping, rates, settings):
        caps = (params.max_linear_m_s,params.max_roll_rad_s,params.max_bend_rad_s,params.max_bend_rad_s)
        self.ratio = np.radians(motor_speed_limits(params,mapping))/caps
        self.speed = np.asarray(rates)
        self.accel = ACC_UNIT*np.array(params.arm_acceleration)/self.ratio
        self.dt = params.dt
        self.velocity = np.zeros(4)
        self.settings = settings
        self.free = np.array(FREE_RPM)*math.tau/60/self.ratio
        self.effort_per_amp = np.array(STALL_NM)/4.4*self.ratio
        self.limit = self.effort_per_amp*AMP*np.array(settings.current_raw)
        # Published gain divisors. PID output counts -> current counts and
        # derivative time base are estimates, not identified firmware constants.
        p,i,d = np.array(settings.gains).T
        k = AMP*self.effort_per_amp*self.ratio
        self.kp = k*p/128*4096/math.tau
        self.ki = k*i/65536*4096/math.tau*1000
        self.kv = k*d/16/RPM_UNIT
        self.origin = np.array([mapping.linear_q_max_m,mapping.roll_q_min_rad,
                                mapping.seg1_q_min_rad,mapping.seg2_q_min_rad])
        self.scale = self.ratio*np.array([-1,1,1,1])*RAW_MAX/math.tau
        self.base_ticks = np.array([mapping.linear_u_min, mapping.roll_u_min,
                                    mapping.seg_u_min, mapping.seg_u_min])*RAW_MAX/360
        self.low = np.array([mapping.linear_q_min_m,*self.origin[1:]])
        self.target_low = self.low.copy()
        self.target_low[0] = max(self.low[0], self.origin[0] +
                          (mapping.linear_u_limit*RAW_MAX/360-self.base_ticks[0])/self.scale[0])
        self.high = np.array([mapping.linear_q_max_m,mapping.roll_q_max_rad,
                              mapping.seg1_q_max_rad,mapping.seg2_q_max_rad])

    def reset(self):
        self.velocity.fill(0.)

    def step(self, position, goal):
        # Native conversion to register ticks, then back to joint coordinates.
        # ID4's shaft inversion cancels when decoding the same coordinate.
        goal = np.clip(goal, self.target_low, self.high)
        ticks = np.rint((goal-self.origin)*self.scale+self.base_ticks).clip(0,RAW_MAX)
        target = (self.origin+(ticks-self.base_ticks)/self.scale).clip(self.target_low,self.high)
        delta = target-position
        dv = self.dt*self.accel
        # Discrete braking distance includes this tick. On a retarget the
        # old reference velocity persists, including during a reversal.
        brake = np.sqrt((dv/2)**2+2*self.accel*np.abs(delta))-dv/2
        requested = np.sign(delta)*np.minimum(self.speed,brake)
        v = self.velocity + np.clip(requested-self.velocity,-dv,dv)
        last = (np.abs(delta)<=np.minimum(self.speed,dv)*self.dt) & (np.abs(delta/self.dt-self.velocity)<=dv)
        v = np.where(last,delta/self.dt,v)
        result = (position+v*self.dt).clip(self.low,self.high)
        self.velocity = (result-position)/self.dt
        return result

    def force_bounds(self, speed):
        # 12 V straight-line torque-speed envelope in motoring quadrants.
        # No mechanical velocity clamp during backdrive.
        available = self.effort_per_amp*4.4
        fraction = np.asarray(speed)/self.free
        return (-np.minimum(self.limit,available*np.maximum(0.,1+fraction)),
                np.minimum(self.limit,available*np.maximum(0.,1-fraction)))
