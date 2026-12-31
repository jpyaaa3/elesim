"""Score recorded development walks and clearly labelled synthetic degradations."""
import argparse
from pathlib import Path

import numpy as np

from .go2_compound_score import write_table
from ..experiments.go2_repair_reward import returns


def controls(r,n=350):
    def value(a,failed=False):
        ticks=np.arange(0,min(n,len(a)-1),20)
        result,_=returns(a,ticks,np.zeros((len(ticks),3)),n,failed)
        return float(result.sum())

    if len(r)!=n+221 or not r[-100:,9].all():
        raise ValueError('The motion control must be a completed, measured success')
    actual=value(r)
    outputs={'recorded':actual}
    for name,gain in [('reverse',-1.),('underspeed',.7),('still',0.)]:
        a=r.copy()
        a[:,1:3]=a[0,1:3]+gain*(r[:,1:3]-r[0,1:3])
        if name=='still':
            # Idealize perfectly quiet, planted, upright standing for a hard control.
            a[:,:56]=r[0,:56]
            a[:,0]=np.arange(len(a))
            a[:,9]=0
            a[n+1:,9]=1
        outputs[name]=value(a)
    a=r.copy()
    a[:n,10:14]=50.
    a[:n,44:56].reshape(n,4,3)[:,:,:2]+=np.arange(n)[:,None,None]*.003
    outputs['drag']=value(a)
    outputs['short']=value(r[:130],True)
    if actual<=max(x for k,x in outputs.items() if k!='recorded'):
        raise ValueError(outputs)
    return outputs


def check_pairs(root):
    pairs=[]
    for key in ('AQ','DE','WQ'):
        with np.load(root/f'causal-0-{key}.npz') as a,np.load(root/f'causal-1-{key}.npz') as b:
            fields=('rows','write','stages','trace','source','history0','stand','arm0','stride_trace')
            for field in fields:
                np.testing.assert_array_equal(a[field],b[field],err_msg=key+' '+field)
            if np.any(b['draw_action']):
                raise ValueError('Nonzero initial residual')
            pairs.append(dict(key=key,trial='zero',ticks=len(b['write']),equal=True,
                              action_rad=0.,movement_m=0.,brake_change=0.))
    for key in ('AQ','WE'):
        with np.load(root/f'probe-fixed-{key}.npz') as a,np.load(root/f'probe-sampled-{key}.npz') as b:
            n=344
            use=min(len(a['rows']),len(b['rows']))
            target_delta=abs(a['stride_trace'][:n//2,1:13]-b['stride_trace'][:n//2,1:13]).max()
            brake_delta=abs(a['trace'][n:n+24,:3]-b['trace'][n:n+24,:3]).max()
            position=np.linalg.norm(a['rows'][:use,1:3]-b['rows'][:use,1:3],axis=1)
            if not (position.max()>1.e-5 and max(target_delta,brake_delta)>1.e-5):
                raise ValueError('Correction cannot affect gait')
            pairs.append(dict(key=key,trial='sampled',ticks=use-1,equal=False,
                              action_rad=target_delta,movement_m=position.max(),brake_change=brake_delta))
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--causal',action='store_true')
    args=p.parse_args()
    results=args.root/'results'
    table=[]
    for path in sorted(results.glob('s2-slope-*.npz')):
        with np.load(path) as z:
            table.append(dict(name=path.stem,**controls(z['rows'])))
    write_table(args.root/'checks'/'reward_controls.csv',table)
    if args.causal:
        pairs=check_pairs(results)
        write_table(args.root/'checks'/'causal.csv',pairs)


if __name__=='__main__':
    main()
