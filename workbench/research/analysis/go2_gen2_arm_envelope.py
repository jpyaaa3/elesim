"""Compare prescribed paths with Sim, Pilot and native four-axis speed profiles."""
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import yaml
from elesim_protocol import SimMappingConfig
from elesim_protocol.arm_speed import PhysicalArmLimits,physical_joint_rates
from elesim_pilot.robot.arm.predicted_manual import ServoProfile
from elesim_sim.config.loader import load_app_config
from elesim_sim.robot.arm.rates import command_rates


def bounds():
    native=yaml.safe_load(Path("payload/config/robot/default.yaml").read_text())
    params=PhysicalArmLimits(**{f.name:native["arm"][f.name] for f in fields(PhysicalArmLimits)
                                if f.name in native["arm"]})
    rates=physical_joint_rates(params,SimMappingConfig(**native["mapping"]))
    sim=load_app_config(Path("payload/config/sim/config.yaml"),mode="remote")
    pilot=ServoProfile(sim.mapping_config)
    limit=command_rates(sim.sim_param,sim.mapping_config)
    return dict(native=rates,pilot=pilot.speed.tolist(),sim=list(limit),
                common=np.minimum(np.minimum(limit,pilot.speed),rates).tolist())


def profile(q, limits):
    # The arm API uses per-node bend angles, not the sum over five hinges.
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[1]!=4 or len(q)<2 or not np.isfinite(q).all():
        raise ValueError("expected 100 Hz, four-axis target samples")
    peak=np.max(np.abs(np.diff(q,axis=0)),axis=0)*100.
    ratios={}
    for label,rate in limits.items():
        if np.shape(rate)!=(4,) or not np.isfinite(rate).all() or min(rate)<=0:
            raise ValueError("invalid axis limit")
        ratios[label]=(peak/rate).tolist()
    return dict(span=np.ptp(q,axis=0).tolist(),peak=peak.tolist(),ratio=ratios)


def report(paths):
    limits=bounds()
    batches={}
    for p in paths:
        raw=p.read_bytes()
        cases=json.loads(raw)
        rows=[]
        for c in cases:
            if not c.get("dynamic"):
                raise ValueError("not a moving-arm panel")
            probe=c["gen2_probe"]
            if "speed_limits" in probe:
                np.testing.assert_allclose(probe["speed_limits"],limits["common"],rtol=0,atol=1e-12)
            rows.append(profile(probe["q"],limits))
        peaks={label:np.max([r["ratio"][label] for r in rows],axis=0).tolist() for label in limits}
        batches[str(p)]=dict(sha256=sha256(raw).hexdigest(),cases=rows,max_fraction=peaks)
    return dict(measured=False,promotion=False,units=["m/s","rad/s","rad/s/node","rad/s/node"],
                limits=limits,batches=batches)


if __name__=="__main__":
    print(json.dumps(report(map(Path,sys.argv[1:])),indent=2,allow_nan=False))
