"""Close the entry yaw loop against a drift-free reference from measured walking."""
import argparse
from pathlib import Path
import numpy as np


def make_reference(trace):
    with np.load(trace) as d:
        states=d['state'][:12*24+1]
    w,x,y,z=states[:,:,3:7].transpose(2,0,1)
    yaw=np.rad2deg(np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)),axis=0))
    phase=np.arange(25)/24
    ramp=phase**2*(3-2*phase)
    ref=[]
    for k in range(12):
        y=yaw[k*24:k*24+25]-yaw[k*24]
        usable=states[k*24:k*24+25,:,2].min(0)>.28
        wave=np.median((y-ramp[:,None]*y[-1])[:,usable],axis=1)
        wave-=2*np.mean(wave[:-1])*np.sin(np.pi*phase)**2
        ref.extend(wave[:-1])
    ref=np.r_[ref,0.]
    return ref,np.gradient(ref,.02)


class WavePlacement:
    def __init__(self,trial,settings,reference):
        self.trial=trial
        self.k,self.lead,self.limit,self.ratio,self.look=np.repeat(settings,4,axis=0).T
        self.reference=reference['yaw']
        self.rate=reference['rate']
        self.records=[]

    def apply(self,tick,goal,quat):
        if tick>=288:
            return
        w,x,y,z=quat.T
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        if not tick:
            self.origin=yaw.copy()
            self.last=yaw.copy()
            return
        angle=np.rad2deg(np.arctan2(np.sin(yaw-self.origin),np.cos(yaw-self.origin)))
        rate=np.rad2deg(np.arctan2(np.sin(yaw-self.last),np.cos(yaw-self.last)))/.02
        self.last=yaw.copy()
        j=np.minimum(tick+self.look.astype(int),288)
        error=self.reference[j]-angle+self.lead*(self.rate[j]-rate)
        u=np.clip(self.k*error,-self.limit,self.limit)*min(1.,(288-tick)/48.)
        from go2_forward_entry_placement import move_feet
        move_feet(self.trial,goal,u,self.ratio)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    yaw,rate=make_reference(args.trace)
    np.savez_compressed(args.out,yaw=yaw,rate=rate)
