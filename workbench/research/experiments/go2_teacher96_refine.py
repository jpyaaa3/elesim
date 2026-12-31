"""One true 24-tick local action-space search, with exact prefix rebuilds.

Development diagnostic only. 448 is the first scheduled query in #24 after
the rail has settled. The command, rail setpoint and surface are constant
through the prediction interval. No candidate may consume future telemetry.
Always reset and replay the entire prefix; no contact-cache reconstruction.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_teacher96_live import Controller, capture, match, require, setup
from .go2_teacher96_action import LIMITS, confirmed_support, project_action, wrench_from_forces
from .go2_teacher96_solver import inventory, support_trace

POINT = 24
BEGIN, HORIZON = 448, 24
SIGMAS = (.3,.18,.1)
KEY = 226102
PIN = "f4e57c6852e6f85ddf055477deca610f180a3f986ea1e2ebe57558a44d65010f"


def signature(obs, prev, phase):
    return (phase,*confirmed_support(obs,prev,phase),*(obs[12:16]>5.),*obs[:3])


def commands(knots):
    """Three eight-tick targets. First ramp starts at zero."""
    u = np.asarray(knots,dtype=float)
    require(u.shape==(3,6) and np.isfinite(u).all() and abs(u).max()<=1.,"wrong normalized knots")
    nodes = np.vstack((np.zeros(6),u))
    cmd = np.zeros((HORIZON,9))
    for i in range(3):
        for j in range(4):
            cmd[8*i+2*j,:6] = (nodes[i]+(nodes[i+1]-nodes[i])*(j+1)/4.)*LIMITS[:6]
    return cmd


class Candidate(Controller):
    """Contact changes invalidate the applied block, not the safety monitor."""
    def __init__(self, row, knots, deploy):
        self.deploy=deploy
        self.token=None
        self.cancel=None
        schedule=np.zeros((BEGIN+HORIZON,9))
        schedule[BEGIN:]=commands(knots)
        super().__init__(dict(row,local_begin=BEGIN,
                              local_end_exclusive=BEGIN+(8 if deploy else HORIZON)),
                         "short",None,schedule)

    def decide(self,k,sample,obs,phase,target,prior):
        if self.b<=k<self.e:
            state=signature(obs,self.obs,phase)
            if self.token is None:
                self.token=state
            if self.deploy and state!=self.token:
                self.e=k
                self.cancel=k
            if sum(state[1:5])<2:
                self.replay[k]=0.
        return super().decide(k,sample,obs,phase,target,prior)


def initial(path, parent, mode, row):
    if mode=="action":
        return np.zeros((3,6))
    require(sha256(path.read_bytes()).hexdigest()==PIN,"changed paired packet")
    with np.load(path,allow_pickle=False) as p, np.load(parent,allow_pickle=False) as z:
        meta=json.loads(str(p["metadata"]))
        require(meta["rank"]==POINT and meta["source_sha256"]==row["sha256"]
                and meta["budgets"]==[[4096,2],[32768,8]],"wrong action anchor")
        i,=np.flatnonzero(p["tick"]==BEGIN)
        ix=int(mode=="high")
        require(p["valid"][i,ix],"no initial force")
        fb=z["robust_feedback"]
        phases=z["robust_phase"]
        mask,ramp=support_trace(fb[:BEGIN+1],phases[:BEGIN+1])
        require(np.array_equal(p["contacts"][i,0].astype(bool),mask[-1]),"wrong stance")
        base=fb[BEGIN]
        target=z["robust_targets"][BEGIN]
        zero=project_action(np.zeros(9),base,fb[BEGIN-1],phases[BEGIN],target,
                            base_position=z["rows"][BEGIN,1:4],
                            previous_delta=z["robust_targets"][BEGIN-1,14:26],
                            loads=ramp[-1],allowed=mask[-1])
        require(zero.active[:6].all(),"unreachable proposal")
        result=[]
        for step in (0,4,8):
            f=p["forces"][i,ix,step]*p["loads"][i,step,:,None]
            d=Rotation.from_euler("z",-base[5]).apply(f)-zero.nominal
            w=wrench_from_forces(zero.arms,d*mask[-1,:,None])
            result.append(np.clip(w/LIMITS[:6],-1.,1.))
    return np.asarray(result)


def score(z):
    """No final outcome enters this short search. Public gates score the selected block separately."""
    b,e=BEGIN,BEGIN+HORIZON
    rows=z["rows"]
    if len(rows)<=e:
        return None
    # A fault may append the last observed state before any new write. A
    # later fault belongs to full-episode scoring, never to this forecast.
    if len(rows)==e+1 and str(z["fault"]):
        return None
    contacts=z["domain_contacts"]
    if len(contacts) and ((contacts[:,0]>=b)&(contacts[:,0]<=e)).any():
        return None
    x=rows[b:e+1]
    cmd=x[0,56:59]
    arms=z["arm_target"]
    material=z["gen2_material"][b:e]
    require(np.all(x[:-1,56:59]==cmd) and cmd.any() and not z["g2_applied"].size
            and not z["domain_force"].size and np.all(material==material[0])
            and np.all(arms[b-2:e]==arms[b]),"held-input forecast differed from physics")
    require(np.all(z["robust_phase"][b:e]=="walk"),"not a cruise block")
    if (not np.isfinite(x).all() or np.max(abs(x[:,4:6]))>15.
            or np.min(x[:,3])<.20 or np.any(x[:,7]!=0)
            or (z["write"][b:e,0]!=1).any()):
        return None
    # Use the measured displacement and unwrapped heading change per physical tick.
    yaw=np.unwrap(np.deg2rad(x[:,6]))
    vel=np.diff(x[:,1:3],axis=0)/.01
    c,s=np.cos(yaw[:-1]),np.sin(yaw[:-1])
    rate=np.column_stack((c*vel[:,0]+s*vel[:,1],-s*vel[:,0]+c*vel[:,1],np.diff(yaw)/.01))
    tracking=(((rate-cmd)/[.8,.35,.8])**2).sum(axis=1)
    tilt=(np.maximum(abs(x[1:,4:6])-6.,0.)/6.)**2
    balance=tilt.sum(axis=1)+(x[1:,17:19]**2).sum(axis=1)
    # Use centre travel, the same conservative convention as the primary
    # stance gate. Rolling-corrected travel is a separate readback metric.
    centres=x[:,44:56].reshape(-1,4,3)
    stance=(x[:-1,10:14]>5.) & (x[1:,10:14]>5.)
    slip=(((np.diff(centres[:,:,:2],axis=0)/.001)**2).sum(axis=2)*stance).sum(axis=1)
    slip/=np.maximum(1,stance.sum(axis=1))
    # There is no commanded receiving foot in the v10 tape. Charge a deficit
    # of confirmed supports, without assuming a particular stepping order.
    support=(np.maximum(0,2-stance.sum(axis=1))/2.)**2
    delta=z["robust_targets"][b-1:e,14:26]
    change=((np.diff(delta,axis=0)/.01)**2).mean(axis=1)
    terms=dict(tracking=4*tracking.mean(),balance=3*balance.mean(),support=3*support.mean(),
               contact_speed=2*slip.mean(),smooth=.2*change[::2].mean(),
               terminal=(4*tracking[-4:]+3*balance[-4:]).mean())
    require(np.isfinite(list(terms.values())).all(),"non-finite objective")
    return {k:float(v) for k,v in terms.items()}


def search(seed, evaluate):
    """Each iteration checks 32 proposals and the weighted mean in physics."""
    rng=np.random.default_rng(KEY)
    center=seed.copy()
    best=None
    for generation,sigma in enumerate(SIGMAS):
        noise=rng.normal(size=(15,3,6))*sigma
        random=np.clip(center+np.concatenate([noise,-noise]),-1.,1.)
        population=[np.zeros_like(seed),seed,*random]
        costs=[evaluate(generation,i,u) for i,u in enumerate(population)]
        good=np.isfinite(costs[2:])
        if good.any():
            scores=np.array(costs[2:])[good]
            weights=np.exp(-(scores-scores.min())/max(float(scores.std()),.01))
            center=np.clip(np.average(random[good],axis=0,weights=weights),-1.,1.)
        population.append(center.copy())
        costs.append(evaluate(generation,32,center))
        ix=int(np.argmin(costs))
        if np.isfinite(costs[ix]) and (best is None or costs[ix]<best[0]):
            best=(float(costs[ix]),population[ix].copy(),generation,ix)
    return best


def run_block(a, plan, ab, row):
    bundle=setup(a,plan,ab)
    case,=[c for c in plan if c["name"]==row["source"] and c["robust"]["sha256"]==row["actor_sha256"]]
    old=a.base/row["relative_to_bound320"]
    require(sha256(old.read_bytes()).hexdigest()==row["sha256"],"stale original")
    work=a.output/f"{POINT:03d}"
    work.mkdir()
    parent=work/"P.npz"
    capture(bundle,case,parent)
    require(not match(old,parent),"parent did not match the registered tape")
    seed=initial(a.packet,parent,a.mode,row)
    print("REFINE",a.mode,BEGIN,seed.tolist(),flush=True)
    records=[]
    with TemporaryDirectory(prefix="branch-",dir=work) as temp:
        def evaluate(generation,i,knots):
            p=Path(temp)/"candidate.npz"
            before=time.monotonic()
            probe=Candidate(row,knots,False)
            capture(bundle,case,p,probe)
            require(not match(parent,p,BEGIN),"branch prefix changed")
            if not np.any(knots):
                require(not match(parent,p),"zero action changed trajectory")
            with np.load(p,allow_pickle=False) as z:
                terms=score(z)
                n=int(z["teacher_active"][BEGIN:BEGIN+HORIZON].sum())
            result=dict(generation=generation,i=i,knots=knots.tolist(),terms=terms,
                        active=n,wall_s=time.monotonic()-before,sha256=sha256(p.read_bytes()).hexdigest())
            records.append(result)
            with (work/"search.jsonl").open("a") as out:
                print(json.dumps(result,allow_nan=False),file=out,flush=True)
                os.fsync(out.fileno())
            p.unlink()
            j=sum(terms.values()) if terms else np.inf
            print("CANDIDATE",a.mode,generation,i,round(j,6),n,flush=True)
            return j
        best=search(seed,evaluate)
    require(len(records)==99 and best is not None,"no feasible short rollout")
    _,knots,generation,i=best
    actor=Candidate(row,knots,True)
    trial=work/"action.npz"
    replay=work/"action-replay.npz"
    capture(bundle,case,trial,actor)
    with np.load(trial,allow_pickle=False) as z:
        action=z["teacher_action"]
        applied=int(z["teacher_active"].sum())
    capture(bundle,case,replay,Controller(dict(row,local_begin=BEGIN,local_end_exclusive=BEGIN+8),
                                         "replay",None,action))
    require(not match(trial,replay) and not match(parent,trial,BEGIN),"applied branch replay failed")
    return dict(mode=a.mode,objective=best[0],seed=seed.tolist(),winner=[generation,i],
                knots=knots.tolist(),begin=BEGIN,cancel=actor.cancel,applied=applied,
                samples=len(records),physical_replays=True,matched=True)


def main(argv=None):
    p=ArgumentParser()
    for name in ("source","config","model","output","base","plan","packet","inventory","engine"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--mode",choices=["action","high","low"],required=True)
    a=p.parse_args(argv)
    plan=json.loads(a.plan.read_text())
    require(len(plan)==16 and all(r["split"]=="screen" and "train_block" not in r for r in plan),
            "public 1206 panel required")
    row,=inventory(a.inventory,str(POINT))
    os.environ["GO2_TRIAL_MODEL_DIR"]=str(a.model)
    os.environ["GO2_TRIAL_SIM_CONFIG"]=str(a.config)
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"]="false"
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR","/tmp/torch_go2")
    sys.path.insert(0,str(a.source))
    from go2_gen2_engine import activate
    owner=activate(a.engine,a.output)
    try:
        import go2_flat_ab as ab
        import go2_gen2_phase_worker as phase
        phase.check_panel(plan)
        with phase.assembly(ab,plan,a.output):
            stats=run_block(a,plan,ab,row)
    finally:
        owner.cleanup()
    with (a.output/"receipt.json").open("x") as f:
        json.dump(dict(accepted=True,scope="one action-space query",training=False,promote=False,
                       refinement=stats),f,sort_keys=True)


if __name__=="__main__":
    main()
