"""Verify the delivered hind support contrast at the first diagonal forefoot lift."""
from pathlib import Path
import json
import numpy as np
from .go2_gen2_deadline_restart_mirror import record,require,replay
from .go2_gen2_deadline_late_hind import assess,initial_delta


def compare(base,sid):
    old=replay(base,sid,.5,post_contact=True)
    new=replay(base,sid,.5,overlap=True)
    out=[]
    for x,y in zip(old,new,strict=True):
        require(x['name']==y['name'],'different restart')
        with record(base,x) as a,record(base,y) as b:
            m=min(len(a['write']),len(b['write']))
            prior,changed=assess(a),assess(b)
            ticks=np.flatnonzero(np.any(a['write'][:m,-12:]!=b['write'][:m,-12:],axis=1))
            k=int(ticks[0]) if ticks.size else m
            require(np.array_equal(a['rows'][:k+1],b['rows'][:k+1]) and
                    np.array_equal(a['write'][:k],b['write'][:k]) and
                    np.array_equal(a['arm_target'][:m],b['arm_target'][:m]) and
                    np.array_equal(a['rows'][:m+1,56:],b['rows'][:m+1,56:]),'unmatched history')
            if ticks.size:
                leg=2 if prior['leg']=='place_RL' else 3
                f=a['robust_feedback'][k]
                require(k==prior['start']+prior['duration'] and prior['duration']>14
                        and 5.<f[12+leg]<15. and min(prior['loads'][-2:])>5.
                        and a['robust_phase'][k]==('place_FR' if leg==2 else 'place_FL')
                        and np.array_equal(f,b['robust_feedback'][k]),'unexpected intervention')
                delta=b['write'][k,-12:]-a['write'][k,-12:]
                np.testing.assert_allclose(delta,initial_delta(f,leg),rtol=1.e-5,atol=2.e-7)
            else:
                require(x['ticks']==y['ticks'] and x['passed']==y['passed'],'unmatched unchanged pair')
            peaks=[float(abs(z['rows'][560:,4:6]).max()) for z in (a,b)]
            out.append(dict(original=x,changed=y,first_motor_tick=k if ticks.size else None,
                            prior=prior,after=changed,peak_deg=peaks))
    return out

if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
