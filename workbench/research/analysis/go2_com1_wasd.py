"""Read the measured force stream and distinguish planned swing from loss of a confirmed leg."""
from pathlib import Path
from argparse import ArgumentParser
import json
from hashlib import sha256

import numpy as np


def longest(mask):
    edges = np.diff(np.r_[False,mask,False].astype(int))
    return int((np.flatnonzero(edges<0)-np.flatnonzero(edges>0)).max(initial=0))


def report(path, case):
    with np.load(path,allow_pickle=False) as f:
        assert json.loads(str(f['case'])) == case
        s,t,c,m,w = (f[k] for k in ('state','trace','contacts','modes','writes'))
        fault = str(f['fault'])
    count = len(t)
    assert count and s.shape==(count,48) and c.shape==(count,10,4)
    assert np.isfinite(s).all() and np.isfinite(t).all() and np.isfinite(w).all()
    keys = [key for key,duration in case['sequence'] for _ in range(duration)]
    assert (count==len(keys) or fault) and list(m[:,0]) == keys[:count]
    assert np.array_equal(t[:,0], np.arange(count)) and np.array_equal(s[:,0],t[:,0])
    assert np.isin(t[:,2],[1,2]).all()
    command = np.array([[.8*(('W'in a)-('S'in a)),.35*(('A'in a)-('D'in a)),.8*(('Q'in a)-('E'in a))] for a in keys[:count]])
    np.testing.assert_array_equal(s[:,33:36],command)
    home = np.array([-.12,0,np.deg2rad(-34),np.deg2rad(34)])
    arm = s[:,29:33]
    np.testing.assert_array_equal((abs(arm-home)<=[.001,.015,.015,.015]).all(1),t[:,1])
    measured = np.isfinite(c[:,0,0])
    assert np.isfinite(c[measured]).all() and np.isnan(c[~measured]).all()
    normal,z,prior,confirmed,search,age,missing,load,swing,loss=c.transpose(1,0,2)
    event = (prior==1) & (search==1)
    loss_events = []
    for k,i in zip(*np.where(event)):
        cause = 'height' if z[k,i]>.03 else 'force' if loss[k,i]>=.08-1e-9 else 'other'
        loss_events.append(dict(tick=int(k),foot=('FL','FR','RL','RR')[i],cause=cause,
          force=float(normal[k,i]),height_mm=float(z[k,i]*1000),loss_ms=float(1000*loss[k,i]),
          actual_N=s[k,7:11].tolist(),angles=s[k,4:6].tolist(),cmd=t[k,6:9].tolist()))
    assert case['sequence'][-1][0] == ''
    n = len(keys)-case['sequence'][-1][1]
    yaw = np.deg2rad(s[:,6])
    body = np.column_stack([s[:,23]*np.cos(yaw)+s[:,24]*np.sin(yaw),
                            s[:,24]*np.cos(yaw)-s[:,23]*np.sin(yaw)])
    results={}
    windows = [('move',0,n),('stop',n,count),('all',0,count)]
    cursor = 0
    for key, length in case['sequence']:
        windows.append((f'{cursor}-{key or "release"}',cursor,cursor+length))
        cursor += length
    for name,start,end in windows:
        end=min(count,end)
        if end<=start:
            continue
        span=slice(start,end)
        a=t[span]
        both=np.array([1,2])
        ground=s[span,7:11]
        idx=measured[span]
        paired=confirmed[span][:,both]==1
        free=(ground[:,both]<=2.).all(1)
        results[name]=dict(ticks=end-start,mpc=int((a[:,2]==1).sum()),home=int((a[:,2]==2).sum()),
            cts_calls=int(a[:,4].sum()),recovery=int(a[:,9].sum()),
            body_mean_mps=body[span].mean(0).tolist(),
            home_travel=int(np.sum((a[:,2]==2)&(m[span,3]=='travel'))),
            home_brake=int(np.sum((a[:,2]==2)&(m[span,3]=='brake'))),
            last_pitch=float(s[end-1,5]),
            peak=np.abs(s[span,4:6]).max(0).tolist(),
            rms=np.sqrt((s[span,4:6]**2).mean(0)).tolist(),
            max_pair_unloaded_ms=10*longest(free),
            max_pair_confirmed_low_ms=10*longest(free & paired.all(1)),
            max_air_ms=10*longest(ground.sum(1)<1.),
            max_missing_ms=(missing[span][idx].max(0)*1000).round(3).tolist() if idx.any() else None,
            mean_N=ground.mean(0).tolist(),last_stage=m[end-1,4])
    change=np.flatnonzero((m[1:,:5]!=m[:-1,:5]).any(axis=1)|(t[1:,2]!=t[:-1,2]))+1
    recovery_start=np.flatnonzero(np.diff(np.r_[0,t[:,9]])>0)
    # Older captures only logged torque recovery. Count a contiguous
    # intervention once even if it changes actuation mode.
    stabilizing = t[:,13].astype(bool) if t.shape[1] > 13 else np.zeros(count,bool)
    interventions = stabilizing | t[:,9].astype(bool)
    tilt = np.cos(np.deg2rad(s[:,4])) * np.cos(np.deg2rad(s[:,5]))
    tipped = np.flatnonzero(tilt <= 0.)
    settled = np.flatnonzero((m[:,4] == 'stand') & (np.arange(count) >= n))
    final_stand = int(settled[0]) if (len(settled) and len(settled)==count-settled[0]) else None
    return dict(name=case['name'], sha256=sha256(path.read_bytes()).hexdigest(),fault=fault,
                initial_arm=arm[0].tolist(),max_arm_delta=abs(arm-arm[0]).max(0).tolist(),
                ownership=[[int(k),*m[k,:5],int(t[k,2])] for k in np.r_[0,change]],
                recovery_ticks=recovery_start.tolist(),
                stand_balance_ticks=np.flatnonzero(np.diff(np.r_[0,stabilizing])>0).tolist(),
                intervention_starts=np.flatnonzero(np.diff(np.r_[0,interventions])>0).tolist(),
                first_tip_tick=int(tipped[0]) if len(tipped) else None,
                final_stand_tick=final_stand,
                last_loads_N=s[-1,7:11].tolist(),lost=loss_events,**results)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    root=p.parse_args().folder
    out=[]
    for case in json.loads((root/'plans/wasd.json').read_text()):
        path=root/'results'/(case['name']+'.npz')
        row=report(path,case)
        out.append(row)
        a=row['all']
        print(row['name'],a['ticks'],row['move']['home'],row['move']['cts_calls'],
              np.round(a['peak'],2),a['max_missing_ms'],a['max_air_ms'],len(row['lost']),row['fault'])
    (root/'checks/summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
