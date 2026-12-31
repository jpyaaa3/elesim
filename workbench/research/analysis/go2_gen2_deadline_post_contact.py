"""Check the first changed stance action and measured feedback after four landings."""
from pathlib import Path
import json
import numpy as np
from .go2_gen2_deadline_restart_mirror import record,require,replay


def events(z):
    r=z['rows']
    ph=z['robust_phase']
    settle=next((i for i in range(560,len(ph)) if ph[i]=='settle'),None)
    if settle is None:
        return dict(settle=None,hold=None,rebound=None)
    hold=next((i for i in range(settle,len(ph)) if ph[i]=='hold'),None)
    end=hold if hold is not None else len(ph)
    f=z['robust_feedback'][settle:end]
    q=(f[:,12:16]>5.).all(1)
    gap=np.ptp(f[:,42:52:3],axis=1)
    confirmed=next((i for i in range(1,len(q)) if q[i] and q[i-1]),None)
    recovery=None if confirmed is None else next((i for i in range(confirmed+1,len(q)) if not q[i] and gap[i]<.01),None)
    return dict(settle=settle,hold=hold,confirmed=None if confirmed is None else settle+confirmed,
                rebound=None if recovery is None else settle+recovery,
                unloading_ticks=int(np.sum(~q)),rear_edges=np.count_nonzero(np.diff(f[:,14:16]>5.,axis=0),axis=0).tolist())


def compare(base,sid):
    old=replay(base,sid,.5,late_hind=True)
    new=replay(base,sid,.5,post_contact=True)
    out=[]
    for x,y in zip(old,new,strict=True):
        require(x['name']==y['name'],'different restart')
        with record(base,x) as a,record(base,y) as b:
            m=min(len(a['write']),len(b['write']))
            prior,changed=events(a),events(b)
            ticks=np.flatnonzero(np.any(a['write'][:m,-12:]!=b['write'][:m,-12:],axis=1))
            k=int(ticks[0]) if ticks.size else m
            require(np.array_equal(a['rows'][:k+1],b['rows'][:k+1]) and
                    np.array_equal(a['write'][:k],b['write'][:k]) and
                    np.array_equal(a['arm_target'][:m],b['arm_target'][:m]) and
                    np.array_equal(a['rows'][:m+1,56:],b['rows'][:m+1,56:]),'unmatched history')
            if ticks.size:
                require(prior['rebound'] is not None and prior['rebound']==changed['rebound']
                        and k>=prior['rebound'] and a['robust_phase'][k]=='settle'
                        and np.array_equal(a['robust_feedback'][k],b['robust_feedback'][k]),'unexpected intervention')
            else:
                require(x['ticks']==y['ticks'] and x['passed']==y['passed'],'unmatched unchanged pair')
            peaks=[float(abs(z['rows'][560:,4:6]).max()) for z in (a,b)]
            out.append(dict(original=x,changed=y,first_motor_tick=k if ticks.size else None,
                            prior=prior,after=changed,peak_deg=peaks))
    return out

if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
