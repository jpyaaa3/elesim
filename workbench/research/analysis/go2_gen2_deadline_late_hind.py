"""Check paired contact search in the original, unmirrored 500 g restart."""
from pathlib import Path
from io import BytesIO
from .go2_gen2_deadline_return_force import STAND_FILE, STAND, rotation, LEG_ORDER, _reaction_torque
from .go2_gen2_deadline_transfer_pairs import contents
import json
import numpy as np
from .go2_gen2_deadline_restart_mirror import record, replay, require


def assess(z):
    phase=z['robust_phase']
    r=z['rows']
    onset=[k for k in range(560,len(phase)) if phase[k].startswith('place_') and phase[k]!=phase[k-1]]
    require(len(onset)>=2 and {phase[t] for t in onset[:2]}=={'place_RL','place_RR'},'different hind order')
    t=onset[1]
    leg=12 if phase[t]=='place_RL' else 13
    stop=next((k for k in range(t,len(phase)) if phase[k]!=phase[t]),len(phase))
    return dict(start=t,duration=stop-t,leg=str(phase[t]),loads=r[t:stop+1,leg].tolist(),
                exit=str(phase[stop]) if stop<len(phase) else None,
                peak_deg=float(np.max(np.abs(r[560:,4:6]))))


def initial_delta(feedback, leg):
    require(leg in (2,3) and feedback.shape==(52,) and np.isfinite(feedback).all(), 'bad second contact')
    with np.load(BytesIO(contents(STAND_FILE,STAND)),allow_pickle=False) as ref:
        kp=ref['kp'][LEG_ORDER].reshape(4,3)
    force=np.zeros((4,3))
    force[leg,2]=-2.
    q=feedback[16:28][LEG_ORDER].reshape(4,3)
    return np.clip(_reaction_torque(q,force@rotation(feedback[3:6]))/kp,-.035,.035).ravel()


def compare(base,sid):
    old=replay(base,sid,.5)
    new=replay(base,sid,.5,late_hind=True)
    out=[]
    for y in new:
        x,=[r for r in old if r['name']==y['name']]
        with record(base,x) as a, record(base,y) as b:
            m=min(len(a['write']),len(b['write']))
            prior,changed=assess(a),assess(b)
            require(prior['start']==changed['start'] and prior['leg']==changed['leg'] and
                    np.array_equal(a['trim_warm'],b['trim_warm']) and
                    np.array_equal(a['arm_target'][:m],b['arm_target'][:m]) and
                    np.array_equal(a['rows'][:m+1,56:],b['rows'][:m+1,56:]),'different scene')
            ticks=np.flatnonzero(np.any(a['write'][:m,-12:]!=b['write'][:m,-12:],axis=1))
            k=int(ticks[0]) if ticks.size else m
            require(np.array_equal(a['rows'][:k+1],b['rows'][:k+1]) and
                    np.array_equal(a['write'][:k],b['write'][:k]),'diverged before intervention')
            audit=None
            if ticks.size:
                leg=2 if prior['leg']=='place_RL' else 3
                delta=b['write'][k,-12:]-a['write'][k,-12:]
                require(k>=prior['start']+14 and a['robust_phase'][k]==prior['leg']
                        and a['rows'][k,10+leg]<15. and np.max(abs(delta))<=.035001
                        and np.count_nonzero(np.delete(delta.reshape(4,3),leg,axis=0))==0,
                        'unexpected first action')
                f=a['robust_feedback'][k]
                require(np.array_equal(f,b['robust_feedback'][k]) and a['write'][k,1]==b['write'][k,1]==1,
                        'wrong intervention mode')
                expected=initial_delta(f,leg)
                np.testing.assert_allclose(delta,expected,rtol=1.e-5,atol=2.e-7)
                audit=dict(max_error_rad=float(np.max(abs(delta-expected))),
                           peak_rad=float(np.max(abs(delta))),force_n=2.)
            else:
                require(x['ticks']==y['ticks'] and x['passed']==y['passed'] and prior==changed,
                        'changed outcome without action')
            if changed['exit'] is not None:
                require(min(changed['loads'][-2:])>5.,'unconfirmed landing')
            out.append(dict(audit=audit,original=x,changed=y,first_motor_tick=k if ticks.size else None,
                            prior=prior,after=changed,peak_deg=[prior['peak_deg'],changed['peak_deg']]))
    return out

if __name__=='__main__':
    import sys
    print(json.dumps(compare(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False,default=lambda v:v.tolist()))
