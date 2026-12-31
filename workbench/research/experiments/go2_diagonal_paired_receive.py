"""Choose forward and backward contact responses on matched left trials and mirror each."""
import argparse
from pathlib import Path

import numpy as np
import torch

import go2_diagonal_impulse as imp
from go2_diagonal_contact_dynamics import ContactDynamics
from go2_diagonal_feedback_ppo import Policy, Residual, Rollout
from go2_diagonal_mirror import replay
from go2_diagonal_rear_placement import RearPlacement
from go2_diagonal_rear_receive import RearReceive


FILTERS={'left':(RearReceive,{}),'predict':(RearReceive,{'anticipate':True}),
         'transfer':(RearReceive,{'anticipate':True,'transfer':True}),
         'placement':(RearPlacement,{}),'dynamics':(ContactDynamics,{}),
         'traction':(ContactDynamics,{'traction':True})}


def choose(root):
    refs=np.load(root/'references/references.npz')['metrics']
    limits=refs[:,:2,:,2:4].min(1)
    names=[];settings=[];outcomes=[]
    for name in FILTERS:
        with np.load(root/name/'settings.npz') as archive:
            data=archive['metrics']
            np.testing.assert_array_equal(refs[:,2],data[:,0])
            outcomes.append(data)
            settings.extend(archive['profiles'])
            names.extend([name]*data.shape[1])
    data=np.concatenate(outcomes,axis=1)
    eligible=(data[...,2:4]<=limits[:,None]).all(3)&(data[...,4]>0)
    severity=np.maximum(data[...,0]/10.,data[...,1]/.25)
    passed=eligible&(severity<=1.)
    def best(ids,d):
        return max(range(len(names)),key=lambda j:(passed[ids,j,d].sum(),
                   -np.mean(severity[ids,j,d]+2.*~eligible[ids,j,d])))
    selected=[]
    for d in (0,1):
        # Both stationary warmups of each start remain in the same fold.
        n=len(data)
        held=np.array([best(np.arange(n)%8!=i%8,d) for i in range(n)])
        print('held-out left',d,int(passed[np.arange(n),held,d].sum()),'/',n)
        j=best(np.arange(n),d)
        selected.append((names[j],settings[j]))
    return selected


class DirectionalBrake(Rollout):
    def __init__(self,reference,impulse,selected):
        super().__init__(reference,True,load_brake=True,impulse=impulse)
        self.filters=[]
        for name,settings in selected:
            cls,options=FILTERS[name]
            self.filters.append(cls(reference,impulse,np.tile(settings,(len(impulse.enabled),1)),**options))

    def attach(self,plant,goal,wait,heading):
        super().attach(plant,goal,wait,heading)
        for controller in self.filters:
            controller.attach(plant,goal,wait,heading)
            controller.log=self.log

    def filter_motor_effort(self,plant,t,lanes,tau,q,dq):
        result=tau.copy()
        for d,controller in enumerate(self.filters):
            subset=lanes[((self.goal[lanes,0]<0)==d)&~self.impulse.control[lanes]]
            if len(subset):
                result[subset]=controller.filter_motor_effort(plant,t,subset,tau,q,dq)[subset]
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('actor','reference','seed','policy','root','out'):p.add_argument(name,type=Path)
    p.add_argument('--encoder')
    p.add_argument('--video-start',type=int,choices=range(8),default=4)
    a=p.parse_args();imp.KNOTS=imp.FINE_KNOTS
    policy=Policy()
    with np.load(a.policy) as z:policy.load_state_dict({k:torch.from_numpy(z[k]) for k in policy.state_dict()})
    with np.load(a.seed) as z:primary=dict(z)
    selected=choose(a.root)
    res=Residual(32,primary,policy,0,0.,impact=True)
    study=DirectionalBrake(a.reference,res,selected)
    replay(a.actor,a.out,imp.STARTS,a.encoder,study,a.video_start)
    np.savez(a.out/'choice.npz',kind=[k for k,_ in selected],settings=[s for _,s in selected])
    print('paired left choices',selected,flush=True)


if __name__=='__main__':
    main()
