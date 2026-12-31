"""Frozen-state pitch sensitivity at the v10 torque writer. No physics or training."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_brake_authority as brake
from . import go2_gen2_deadline_rail_crossover as cross
from .go2_gen2_deadline_transfer_pairs import contents, require
from ..experiments.go2_gen2_actor import FEATURES

PITCH = FEATURES.index("pitch")


def proposals(obs, opts, option, weights, tick):
    """Hold all features except pitch, and the original support-gated basis, fixed."""
    basis=brake._basis(obs[tick])
    if option == -1:
        require(abs(basis).max()<=1.e-10,"inactive nonzero basis")
        return np.zeros((5,12)),False
    choice=opts[option]
    at=int(choice[0])
    pitch=obs[at,4]/.11
    original=choice[7+PITCH]
    require(abs(np.clip(pitch,-1.,1.)-original)<1.e-6,"different pitch observation")
    gains=np.array([choice[2],choice[2]+weights[PITCH]*(pitch-np.clip(pitch,-1.,1.)),
                    choice[2]+weights[PITCH]*(obs[tick,4]/.11-original)])
    return np.outer(np.r_[np.tanh(gains),-1.,1.],basis),abs(pitch)>1.


def replay(z, start, weights):
    info=brake.window(z,start,weights)
    require(info["complete"],"incomplete brake window")
    obs,opts,ids=z["robust_feedback"],z["rl_options"],z["rl_index"]
    goals,x=z["robust_targets"],z["rows"]
    deltas=[goals[start-1,14:26]]*5
    differences=[]
    saturated=0
    for tick in range(start,start+24):
        if tick%2==0:
            index=int(ids[tick//2,brake.BRAKE])
            values,clipped=proposals(obs,opts,index,weights,tick)
            saturated+=int(clipped)
            deltas=[brake.bounded(value,prev) for value,prev in zip(values,deltas)]
        np.testing.assert_allclose(deltas[0],goals[tick,14:26],rtol=2.e-6,atol=1.e-9)
        tau=np.stack([brake._torque(goals[tick,26:38]+delta,x[tick]) for delta in deltas])
        np.testing.assert_allclose(tau[0],z["write"][tick,-12:],rtol=1.e-7,atol=4.e-6)
        differences.append(np.max(abs(tau[1:]-tau[0]),axis=1))
    a,b,c,d=np.max(differences,axis=0)
    return dict(start=start,clipped_uses=saturated,peak_original_nm=info["peak_nm"],
                servo_peak_nm=info["servo_peak_nm"],unclip_nm=a,refresh_pitch_nm=b,
                negative_nm=c,positive_nm=d)


def analyze(base, measure=replay):
    results=[]
    prepared=cross.rail.prepare(base)
    for seed,material in prepared.items():
        path=base/f"jobs-brake780-dr{seed}/optimized/work/trials/results/dr{seed}-v10.npz"
        with np.load(BytesIO(contents(path,brake.V10[seed])),allow_pickle=False) as cp:
            require(tuple(cp["features"])==FEATURES,"wrong features")
            weights=cp["actor"][brake.BRAKE]
        seen=set()
        for record in cross.panel(base,seed,material):
            for i,label in enumerate(("control","changed")):
                r,ref=record[label],record["receipts"][i]
                if ref["sha256"] in seen:
                    continue
                seen.add(ref["sha256"])
                folder=base/"v2-raw1234"/("jobs-"+ref["job"])/"optimized/work/trials/results"
                with np.load(BytesIO(contents(folder/(r["name"]+".npz"),ref["sha256"])),allow_pickle=False) as z:
                    for start in (180,560):
                        results.append(dict(name=r["name"],seed=seed,raw=ref["sha256"],passed=r["passed"],
                                            **measure(z,start,weights)))
        require(len(seen)==6,"missing crossover traces")
    return results


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("base",type=Path)
    args=cli.parse_args()
    print(json.dumps(analyze(args.base),allow_nan=False,indent=2))
