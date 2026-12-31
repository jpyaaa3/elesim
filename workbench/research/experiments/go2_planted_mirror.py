"""Export and replay the Home planted shift with one canonical left lateral policy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

EVIDENCE=Path(__file__).resolve().parents[2]/'evidence'
SOURCE=EVIDENCE/'generated/cts-local-planted-issued'
SOURCE_HASH='adffe16835f7b5a6e4d3ad076e3413a8e18ae58108c475f04d9b250359cd6af0'
ARTIFACT=EVIDENCE/'curated/planning/go2_home_planted_left_mirror.pt'


class LeftPlanted(torch.nn.Module):
    def __init__(self,source):
        super().__init__()
        self.source=source
        self.issued_lateral=True
        self.register_buffer('leg_index',torch.tensor([1,0,3,2]))
        self.register_buffer('joint_index',torch.tensor([3,4,5,0,1,2,9,10,11,6,7,8]))
        self.register_buffer('joint_sign',torch.tensor([-1.,1.,1.]*4))
        # Axial angular velocity, gravity, and body vx/vy/yaw command.
        self.register_buffer('sensor_sign',torch.tensor([-1.,1.,-1.,1.,-1.,1.,1.,-1.,-1.]))
        self.register_buffer('xy_sign',torch.tensor([1.,-1.]))

    def joints(self,x):
        return x.index_select(-1,self.joint_index)*self.joint_sign

    def history(self,h):
        return torch.cat((h[:,:,:9]*self.sensor_sign,self.joints(h[:,:,9:21]),
                          self.joints(h[:,:,21:33]),self.joints(h[:,:,33:45])),dim=2)

    def context(self,c):
        drift=c[:,22:30].reshape(-1,4,2).index_select(1,self.leg_index)*self.xy_sign
        return torch.cat((c[:,:4],c[:,4:6]*self.xy_sign,c[:,6:7],self.joints(c[:,7:19]),
                          c[:,19:21]*self.xy_sign,c[:,21:22],drift.flatten(1),c[:,30:31],
                          self.joints(c[:,31:43]),c[:,43:44]),dim=1)

    def forward(self,frames:torch.Tensor,task:torch.Tensor)->torch.Tensor:
        # Column 44 latches the original signed lateral request throughout the hold.
        # Body-frame residuals can change sign even while holding one target.
        torch._assert(task.size(1)==45,'Expected planted context with issued lateral displacement')
        c=task[:,:44]
        right=(c[:,6:7]>0)&(task[:,44:45]<0)
        h=torch.where(right.unsqueeze(2),self.history(frames),frames)
        command=self.source(h,torch.where(right,self.context(c),c))
        return torch.where(right,self.joints(command),command)


def audit(actor,source):
    errors={'unchanged':0.,'reflected_left':0.,'mirrored_right_state':0.}
    counts=dict.fromkeys(errors,0)
    def check(key,actual,expected):
        errors[key]=max(errors[key],float((actual-expected).abs().max()))
        counts[key]+=1
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for heading in ('plus','minus'):
        with np.load(SOURCE/heading/'verify.npz') as trace:
            for h,c in zip(trace['probe_history'],trace['probe_task']):
                for i,case in enumerate(trace['cases']):
                    frame=torch.from_numpy(h[i:i+1])
                    ctx=torch.from_numpy(c[i:i+1])
                    lateral=float(case[2]) if ctx[0,6]>0 else 0.
                    issued=ctx.new_full((1,1),lateral)
                    args=torch.cat((ctx,issued),1)
                    output=actor(frame,args)
                    if lateral>=0:
                        check('unchanged',output,source(frame,ctx))
                    if lateral>0:
                        mirrored=torch.cat((actor.context(ctx),-issued),1)
                        check('reflected_left',actor(actor.history(frame),mirrored),actor.joints(output))
                    if lateral<0:
                        check('mirrored_right_state',output,actor.joints(source(actor.history(frame),actor.context(ctx))))
    return {'samples':counts,'max_joint_command_error':errors}


def replay(actor,out):
    from go2_cts_planted_ppo import CASES,MOTION_TICKS,HOLD_TICKS,WARMUP_TICKS
    from go2_cts_rollout import Plant,collect
    plant=Plant(4,physics_seed=83)
    for angle in (.05,-.05):
        plant.set_heading(angle)
        data,_=collect(plant,SimpleNamespace(actor=actor),CASES,MOTION_TICKS,HOLD_TICKS,WARMUP_TICKS,
                       evaluation=True,planted_context=True,support_feedback=True,joint_anchor=True)
        np.savez_compressed(out/('plus.npz' if angle>0 else 'minus.npz'),**data)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',action='store_true')
    p.add_argument('--out',type=Path,default=EVIDENCE/'generated/planted-left-mirror')
    a=p.parse_args()
    path=SOURCE/'train/actor.pt'
    if sha256(path.read_bytes()).hexdigest()!=SOURCE_HASH:raise ValueError('unexpected source policy')
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    with torch.no_grad():
        original=torch.jit.load(str(path),map_location='cpu').eval()
        policy=torch.jit.script(LeftPlanted(original).eval())
        trial=a.out/'actor.pt'
        policy.save(str(trial))
        policy=torch.jit.load(str(trial)).eval()
        result=audit(policy,original)
        ARTIFACT.write_bytes(trial.read_bytes())
        (a.out/'audit.json').write_text(json.dumps(result,indent=2))
        print(result,flush=True)
        if a.replay:replay(policy,a.out)
