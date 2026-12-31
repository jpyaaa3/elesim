"""Pre-screen one-factor development probes. No sealed data or weight selection."""
from pathlib import Path
import json
import numpy as np

from workbench.research.experiments.go2_gen2_arm import HOME, diagnose
from workbench.research.experiments.go2_compound_domains import certify_arm
from workbench.research.experiments.go2_repair_evaluation import controller, velocity
from workbench.research.experiments.go2_robust_factor_design import COMMANDS


def sweeps(seed):
    from elesim_sim.config.loader import load_app_config
    from elesim_sim.robot.arm.rates import command_rates
    from elesim_pilot.robot.arm.predicted_manual import ServoProfile
    cfg=load_app_config(Path("payload/config/sim/config.yaml"),mode="remote")
    profile=ServoProfile(cfg.mapping_config)
    limits=np.minimum(command_rates(cfg.sim_param,cfg.mapping_config),profile.speed)
    rng=np.random.default_rng(seed)
    for i,key in enumerate(COMMANDS):
        axis=i%4
        # Generate per-node angles. Speed and acceleration extrema of the
        # quintic are 15/8 and 10/sqrt(3), in normalized time.
        span=rng.uniform([.023,.252,.041,.041],[.035,.261,.067,.067])[axis]
        if axis==1 and i>=4 or axis==3:
            span=-span
        low=max(np.sqrt(10/np.sqrt(3)*abs(span)/profile.accel[axis]),1.875*abs(span)/(.35*limits[axis]))
        high=1.875*abs(span)/(.20*limits[axis])
        ticks=int(rng.integers(int(np.ceil(100*low)),int(np.floor(100*high))+1))
        u=np.arange(ticks+1)/ticks
        q=np.tile(np.asarray(HOME,dtype=float),(ticks+1,1))
        q[:,axis]+=span*u**3*(10+u*(-15+6*u))
        path=np.concatenate((q,q[-2::-1]))
        info=diagnose(ticks,paths_in={key:path})["paths"][key]
        info.update(q=path.tolist(),half_ticks=ticks,axis=axis,peak_accel=10/np.sqrt(3)*abs(span)/(ticks*.01)**2,
                    speed_limit=limits[axis],accel_limit=profile.accel[axis],
                    trace_substeps=False,pulse_tick=None,point=None,arm="axis")
        yield key,info


def plan(seed=122216):
    cert=certify_arm()
    cases=[]
    for i,(key,data) in enumerate(sweeps(seed)):
        if not (data['sim_samples']['accepted'] and data['legacy_segment']['accepted']
                and data['pilot_tickwise']['accepted'] and min(data['body_floor_min_mm'])>20):
            raise ValueError((key,data['sim_samples'],data['legacy_segment'],data['pilot_tickwise']))
        common=dict(key=key,n=420,tail=220,gen2_first=True)
        cases.append(controller(dict(common,name="axis-"+key,domain="gen2-arm",dynamic=True,
                   arm_certificate=cert,gen2_probe=data),"D2"))
        # Remove yaw for 0.7s then restore the original compound command.
        v=list(velocity(key))
        cases.append(controller(dict(common,name="turn-"+key,gen2_ideal=True,arm_diagnostics=True,
            switch=[[160,[v[0],v[1],0.]], [230,v]]),"D2"))
    return cases


if __name__=="__main__":
    print(json.dumps(plan(),allow_nan=False))
