"""Finite-horizon joint feedback with an explicit whole-stride angular-change cost."""
import argparse
from pathlib import Path
import numpy as np
from go2_forward_stride_regulator import HORIZON, identify


def design(A,B,b,ref,control,weight):
    size=37
    V=np.zeros((size,size))
    value=np.zeros(size)
    K=np.empty((HORIZON,12,size))
    feed=np.empty((HORIZON,12))
    diff=np.zeros(size)
    diff[5]=1
    diff[36]=-1
    for t in reversed(range(HORIZON)):
        stage=np.r_[[.2,1.5,1.,1.,1.,.04,.5,.24,.2,.08,.08,.1],np.full(12,.05),np.full(12,.03),0.]
        Q=np.diag(stage)
        if (t+1)%24==0:
            Q+=weight*np.outer(diff,diff)
            Q[5,5]+=.15*weight
        M=V+Q
        F=np.zeros((size,size))
        F[:36,:36]=A[t]
        # On the first transition of a stride, memorize its starting
        # angle. At the endpoint x' therefore still contains the old start.
        F[36,5 if t%24==0 else 36]=1.
        G=np.zeros((size,12))
        G[:36]=B[t]
        offset=np.r_[b[t],0.]
        H=G.T@M@G+control*np.eye(12)
        mix=G.T@M@F
        K[t]=-np.linalg.solve(H,mix)
        slope=value+M@offset
        feed[t]=-np.linalg.solve(H,G.T@slope)
        V=F.T@M@F+mix.T@K[t]
        V=(V+V.T)*.5
        value=F.T@slope+mix.T@feed[t]
    return K,feed


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('original',type=Path)
    p.add_argument('samples',nargs='+',type=Path)
    a=p.parse_args()
    ref,A,B,b=identify(a.samples)
    with np.load(a.original) as d:
        np.testing.assert_array_equal(d['reference'],ref)
        old_K=d['K'][0]
        old_feed=d['feed'][0]
    settings=[(c,w,blend) for c in (.25,1.) for w in (3.,15.,75.) for blend in (.35,.7,1.)]
    Ks=[];memory=[];fs=[]
    for c,w,blend in settings:
        kk,ff=design(A,B,b,ref,c,w)
        Ks.append(old_K+blend*(kk[:,:,:36]-old_K))
        memory.append(blend*kk[:,:,36])
        fs.append(old_feed+blend*(ff-old_feed))
    np.savez_compressed(a.out,K=Ks,memory=memory,feed=fs,reference=ref,design=settings)
