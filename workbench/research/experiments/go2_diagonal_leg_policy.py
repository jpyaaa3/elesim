"""Shared leg policy and supervised initialization from measured leftward contact traces."""
import csv
from pathlib import Path
import numpy as np
import torch
from torch import nn


class SharedLegActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('side',torch.tensor([1.,-1.,1.,-1.]))
        self.register_buffer('front',torch.tensor([1.,1.,-1.,-1.]))
        self.register_buffer('partner',torch.tensor([3,2,1,0]))
        self.encoder=nn.Sequential(nn.Linear(31,64),nn.Tanh(),nn.Linear(64,48),nn.Tanh())
        self.leg=nn.Sequential(nn.Linear(96,48),nn.Tanh(),nn.Linear(48,5))
        self.timing=nn.Sequential(nn.Linear(96,32),nn.Tanh(),nn.Linear(32,4))
        for head in (self.leg[-1],self.timing[-1]):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)

    def forward(self,x):
        n=len(x)
        sign=torch.stack((self.side,torch.ones_like(self.side),torch.ones_like(self.side)),1)
        joints=x[:,:24].reshape(n,2,3,4).permute(0,3,1,2)*sign[None,:,None]
        joints=joints.reshape(n,4,6)
        load=x[:,24:28,None]
        xy=torch.stack((torch.ones_like(self.side),self.side),1)
        drift=x[:,28:36].reshape(n,4,2)*xy
        vel=x[:,36:44].reshape(n,4,2)*xy
        body=x[:,None,44:52].expand(-1,4,-1)
        frame=torch.ones((4,8),device=x.device)
        frame[:,[1,3,5,7]]=self.side[:,None]
        typ=torch.stack((self.side,self.front),1).expand(n,-1,-1)
        state=torch.cat((joints,joints[:,self.partner],load,load[:,self.partner],
                         drift,vel,body*frame,x[:,None,52:].expand(-1,4,-1),typ),dim=2)
        encoded=self.encoder(state)
        pooled=encoded.mean(1)
        command=self.leg(torch.cat((encoded,pooled[:,None].expand(-1,4,-1)),2))
        torques=(command[:,:,:3]*sign).transpose(1,2).reshape(n,12)
        fore_hind=(encoded*self.front[None,:,None]).mean(1)
        timing=self.timing(torch.cat((pooled,fore_hind),1))
        geometry=torch.cat((command[:,:,3:]*xy,timing[:,:,None]),dim=2)
        return torch.cat((torques,geometry.reshape(n,12)),dim=1)


def examples(folder):
    folder=Path(folder)
    with np.load(folder/'teachers.npz') as tape:
        feat=tape['x'];tau=tape['tau'];geom=tape['geometry'];d=tape['direction']
    xx=[];yy=[];weights=[];offset=0
    for name in ('reflected','original'):
        with (folder/name/'braking.csv').open() as stream:rows=list(csv.DictReader(stream))
        with np.load(folder/name/'braking.npz') as log:
            n=len(rows); lanes=np.arange(n)
            t0=np.argmax(log['age']==0,axis=0)
            yaw0=log['rpy'][t0,lanes,2]
            for k in range(13):
                tick=4*k
                i=t0+tick
                f=feat[offset:offset+n,tick]
                q=log['q'][i,lanes]
                load=log['load'][i,lanes]/100.
                rpy=log['rpy'][i,lanes]
                yaw=rpy[:,2]-yaw0
                omega=(log['rpy'][i+1,lanes,2]-rpy[:,2])/.01
                body=np.column_stack((log['vel'][i,lanes],rpy[:,:2]*5.,yaw*20.,
                                      (log['pos'][i,lanes,2]-.30)*10.,omega))
                x=np.column_stack((q-np.repeat([0.,.9,-1.6],4),f[:,12:24]*.07/.022,
                    load,f[:,28:36]*80./9.,f[:,36:44]/.065,body,1.-2*d[offset:offset+n],
                    np.full(n,np.sin(np.pi*k/15)),np.full(n,k/15))).clip(-4,4)
                # The policy holds each decision for four simulation samples.
                y=np.column_stack((tau[offset:offset+n,tick:tick+4].mean(1)/12.,
                                   geom[offset:offset+n].reshape(n,12)/5.)).clip(-.98,.98)
                quality=np.array([max(float(r['slip_mm'])/10.,float(r['max_cycle_net_deg'])/.25)
                                  if int(r['stand_ok']) else 10. for r in rows])
                w=np.exp(-4.*np.maximum(0.,quality-1.))
                xx.extend(x);yy.extend(y);weights.extend(np.column_stack((w,w*(k==0))))
        offset+=n
    return tuple(torch.from_numpy(np.array(a,np.float32)) for a in (xx,yy,weights))


@torch.enable_grad()
def initialize(policy,folder,optimizer):
    x,y,w=examples(folder)
    for _ in range(100):
        for ids in torch.randperm(len(x)).split(192):
            action=torch.tanh(policy.actor(x[ids]))
            err=(action-y[ids]).square()
            loss=(err[:,:12].mean(1)*w[ids,0]).mean()+(
                err[:,12:].mean(1)*w[ids,1]).sum()/w[ids,1].sum().clamp_min(1)
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(policy.actor.parameters(),1.)
            # Supervised initialization updates only the actor.
            for v in policy.critic.parameters():v.grad=torch.zeros_like(v)
            optimizer.step()
    print('left teacher observations',len(x),'bootstrap loss',float(loss.detach()),flush=True)
