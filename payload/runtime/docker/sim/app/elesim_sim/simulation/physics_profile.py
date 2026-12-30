"""Bounded description of actual runtime dynamics; no object pose or authority."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
from elesim_sim.robot.arm.xm540 import MotorSettings, MODELS
from .physics_options import urdf_options,rigid_options

SUPPORTED_SLEW=(.05,1.,.3,.3)


def make_profile(config,params,locomotion,urdf,*,command_rates,fixed_base=False,stationary_projection=False):
    model=Path(urdf)
    data=dict(schema_version=1,arm_control_mode=config.arm_control_mode,
        dt_s=params.dt,substeps=params.substeps,body_mode='fixed' if fixed_base else 'free',
        friction=dict(arm=config.arm_friction,floor=config.floor_friction,feet=locomotion.mpc_physical_friction),
        urdf_options=urdf_options(),rigid_options=dict(constraint_solver='Newton',**rigid_options()),
        command_slew_per_s=[min(limit,rate) for limit,rate in zip(SUPPORTED_SLEW,command_rates)],
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        genesis_version=importlib.metadata.version('genesis-world'))
    if config.arm_control_mode == 'ideal':
        data['prescribed_motion'] = ('linear_substeps_stationary_projection_v1' if stationary_projection
                                     else 'linear_substeps_v1')
    settings = MotorSettings.from_config(config)
    data['gains'] = dict(model="xm540_mode5_12v_v1", motors=list(MODELS),
        profile=settings.profile, automatic_goal=settings.automatic_goal,
        position_pid=[list(row) for row in settings.gains],
        current_raw=list(settings.current_raw), velocity_raw=list(params.arm_velocity),
        acceleration_raw=list(params.arm_acceleration), max_rates=list(command_rates),
        claw=[config.arm_linear_kp,config.arm_linear_ki,config.arm_linear_kv,config.arm_force_limit])
    data['arm_transmission'] = 'equal_angle_2x5_v1'
    data['bend_armature'] = .01
    data['sha256']=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return data
