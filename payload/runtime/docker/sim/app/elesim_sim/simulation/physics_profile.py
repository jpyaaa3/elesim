"""Bounded description of actual runtime dynamics; no object pose or authority."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
from elesim_sim.robot.arm.actuation import PositionGains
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
    data['gains'] = asdict(PositionGains(config.arm_kp, config.arm_kv, config.arm_linear_kp,
                                              config.arm_linear_kv, config.arm_force_limit))
    data['sha256']=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return data
