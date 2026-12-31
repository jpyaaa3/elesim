"""Measure the second front foot relative to its hip pivot in the travel direction."""
import numpy as np
from scipy.spatial.transform import Rotation


def add_measurements(rows,data,shear,brake):
    for i,row in enumerate(rows):
        front=int(np.flatnonzero(~brake.first[i,:2])[0])
        body=data['body'][:,i]
        h=data['heading'][i]
        axis=np.array([np.cos(h),np.sin(h)])
        rotation=Rotation.from_quat(body[:,[4,5,6,3]])
        hip=body[:,:3]+rotation.apply([.1934,.0465*(1-2*front),0])
        reach=(data['feet'][:,i,front,:2]-hip[:,:2])@axis
        first,second=np.rint(100*brake.events[i]).astype(int)
        row['front_at_hold_m']=reach[-1]
        row['front_peak_m']=reach.max()
        row['front_at_second_m']=reach[second] if second>=0 else np.nan
        row['first_pair_braking_ns']=np.nan
        row['transfer_speed_drop_m_s']=np.nan
        if 0<=first<second:
            reaction=shear[first+1:second+1,i][:,brake.first[i]].sum(1)@axis
            row['first_pair_braking_ns']=-.01*reaction.sum()
            row['transfer_speed_drop_m_s']=(body[first,7:9]-body[second,7:9])@axis


def fit(out,parent,cfgs,rounds):
    import json
    from go2_forward_brake_fit import replay
    rng=np.random.default_rng(421)
    n=len(cfgs); cases=len(parent.h)//n
    base=cfgs[0]
    template=np.r_[base['two_catch'],base['catch_shape'],base['joint_tracking']]
    # Tunable body advance, second rear landing, stance height, and swing time.
    indices=[14,3,20,7,1,23,24,30,31,8,9,0,19,16,17,25,26,28,39,42,5,6,10,15]
    knobs=list(base['short_front'])
    if len(knobs)==3:knobs.append(1.)
    if len(knobs)==4:knobs.extend([0.,0.,0.])
    if len(knobs)==7:knobs.extend([.91,8.])
    if len(knobs)==9:knobs.append(.20)
    if len(knobs)==10:knobs.append(.045)
    servo=np.asarray(base['slip_settings'])
    origin=np.r_[knobs,template[indices],servo[[0,1,2,4,6]]]
    scale=np.array([.012,6,.013,.19,.013,.018,.015,.055,7.,.22,.032,.014,.018,.018,.009,.025,.012,.014,.012,.010,.012,5.,.008,.012,18.,21.,3.5,.36,.045,.075,6.,110.,3.,.085,.12,.010,.001,320,400,65])
    pool=np.array([origin])
    for gen in range(rounds):
        opt=pool[rng.integers(len(pool),size=n)]+rng.normal(size=(n,len(origin)))*scale*rng.choice([.22,.6,1.3],size=(n,1))
        opt[:len(pool)]=pool
        opt[:,:11]=np.clip(opt[:,:11],[.01,3,0,1,-.02,0.,0.,.66,0.,0.,0.],[.12,48,.10,2.8,.09,.12,.10,1.16,55.,1.25,.22])
        opt[:,11:]=np.clip(opt[:,11:],origin[11:]-4*scale[11:],origin[11:]+4*scale[11:])
        designs=np.tile(template,(n,1));end=11+len(indices)
        designs[:,indices]=opt[:,11:end]
        controls=np.tile(servo,(n,1))
        controls[:,[0,1,2,4,6]]=np.clip(opt[:,end:],[.01,.003,100,100,-600],[.10,.009,4500,4500,600])
        controls[:,3]=controls[:,2];controls[:,5]=controls[:,4]
        parent.trial_slip=np.repeat(controls,cases,axis=0)
        parent.trial_short=np.repeat(opt[:,:11],cases,axis=0)
        m=replay(parent,designs)
        slip=m[:,:,2]*1000;knee=m[:,:,9]*100;reach=m[:,:,10]*100
        loss=(.8*np.maximum(slip-9.3,0)+.65*np.maximum(15.5-knee,0)+1.4*np.maximum(4.95-m[:,:,12],0)+.18*np.maximum(reach-9,0)
              +.10*np.maximum(m[:,:,11]*100-22,0)+4*(1-m[:,:,1])+.10*np.minimum(m[:,:,8],40)
              +70*np.maximum(abs(m[:,:,3])-.043,0))
        score=loss.max(1)+.55*loss.mean(1);order=np.argsort(score);pool=opt[order[:4]].copy();i=order[0]
        cfg=dict(base,short_front=opt[i,:11].tolist(),slip_settings=controls[i].tolist(),two_catch=designs[i,:19].tolist(),
                 catch_shape=designs[i,19:-6].tolist(),joint_tracking=designs[i,-6:].tolist())
        (out/'selected.json').write_text(json.dumps(cfg,indent=2))
        print(gen,'knee cm',round(knee[i].min(),2),'reach cm',round(reach[i].max(),2),'slip mm',round(slip[i].max(),2),'impulse',round(m[i,:,12].min(),2),'physical',int(m[i,:,1].sum()),flush=True)


def fit_torques(out,parent,cfgs,rounds):
    """Fit a common torque waveform against the physical contact and knee limits."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack, eye, vstack
    from go2_forward_brake_fit import replay
    from go2_forward_brake_impulse import KNOTS
    n=len(cfgs);c=len(parent.h)//n
    base=cfgs[0]
    params=np.r_[base['two_catch'],base['catch_shape'],base['joint_tracking']]
    center=parent.brake_curve[0].copy()
    rng=np.random.default_rng(1081)
    proposals=[]
    for gen in range(rounds):
        spread=[.13,.065,.23,.095,.38][gen%5]
        curves=center+rng.normal(size=(n,c,len(KNOTS),12))*spread
        common=[center,*proposals]
        for j,curve in enumerate(common):curves[j]=curve
        parent.trial_curves=curves.reshape(-1,len(KNOTS),12)
        m,d=replay(parent,np.tile(params,(n,1)),profiles=True)
        # Each column is signed excess in comparable units. The 100 Hz foot
        # data constrain every tenth of a second, including the one-second hold.
        blocks=np.linalg.norm(d,axis=-1).reshape(n,c,22,10,4).max(3)*1000
        columns=np.concatenate((blocks.reshape(n,c,-1)-9.65,
            (1.8*(15.35-100*m[:,:,9]))[:,:,None],(2.5*(4.9-m[:,:,12]))[:,:,None],
            (.3*(100*m[:,:,10]-9.))[:,:,None],(100*(np.abs(m[:,:,3])-.046))[:,:,None]),axis=2)
        bad=columns.max(2)+12*(1-m[:,:,1])+.07*np.minimum(m[:,:,8],60)
        value=bad.max(1)+.5*np.quantile(bad,.9,axis=1)+.3*np.maximum(columns,0).max(2).mean(1)
        i=int(value[:len(common)].argmin());center=curves[i,0].copy()
        np.savez_compressed(out/'curve.npz',curve=center)
        passed=(m[i,:,1]>0)&(m[i,:,2]<=.01)&(m[i,:,9]>=.15)
        print(gen,'pass',passed.sum(),'of',c,'knee',round(100*m[i,:,9].min(),2),'slip',round(1000*m[i,:,2].max(),2),
              'impulse',round(m[i,:,12].min(),2),'front',round(100*m[i,:,10].max(),2),flush=True)
        dx=(curves-center).reshape(n,c,-1)
        rows=[];limits=[]
        for k in np.flatnonzero(columns[i].max(0)>-2):
            y=columns[:,:,k]-columns[i,:,k]
            time=(k//4+.5)*.1 if k<88 else [.38,.43,1.10,1.10][k-88]
            mask=np.repeat((KNOTS<time+.15)&(KNOTS>min(time,1.1)-.48),12)
            for case in np.flatnonzero(columns[i,:,k]>-1.8):
                near=np.argsort(abs(columns[i,:,k]-columns[i,case,k]))[:min(c,12)]
                x=dx[:,near,:][:,:,mask].reshape(-1,mask.sum())
                v=y[:,near].ravel()
                w=np.minimum(1,1.8/np.maximum(abs(v),1e-6))
                grad=np.linalg.solve(x.T@(w[:,None]*x)+np.eye(mask.sum())*spread**2*3.,x.T@(w*v))
                row=np.zeros(dx.shape[2]);row[mask]=grad
                rows.append(row);limits.append(columns[i,case,k])
        J=np.array(rows);v=np.array(limits)
        ids=np.argsort(v)[-min(len(v),160):];J=J[ids];v=v[ids]
        r=len(v);cols=J.shape[1]
        mat=vstack((hstack((csr_matrix(J),-np.ones((r,1)),csr_matrix((r,r)))),
                    hstack((csr_matrix(J),np.zeros((r,1)),-eye(r))))).tocsr()
        proposals=[]
        for radius in [spread,2.7*spread]:
            lp=linprog(np.r_[np.zeros(cols),1.,np.full(r,.8/r)],A_ub=mat,b_ub=np.r_[-v,-v],
                       bounds=[(-radius,radius)]*cols+[(-2,None)]+[(0,None)]*r,method='highs')
            if lp.success:
                change=lp.x[:cols].reshape(center.shape)
                proposals.extend(np.clip(center+rate*change,-6,6) for rate in (.22,.6,1.3))
        local=bad.argmin(0);weights=np.maximum(bad[i]+.10,.05)**2
        move=np.average(curves[local,np.arange(c)]-center,axis=0,weights=weights)
        proposals.extend(center+rate*move for rate in (.6,1.5))


def export_brake(source,coefficients,curve,out):
    import json
    with np.load(source) as archive:
        result=dict(archive)
    config=json.loads(coefficients.read_text())
    for key in ('two_catch','catch_shape','short_front','slip_settings','joint_tracking','response_settings'):
        result[key]=np.asarray(config[key])
    if curve is not None:
        with np.load(curve) as archive:
            result['curve']=archive['curve']
    np.savez_compressed(out,**result)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    parser=argparse.ArgumentParser(description='Export a first-pair brake as a single replayable profile')
    for field in ('source','coefficients','output'):parser.add_argument(field,type=Path)
    parser.add_argument('--curve',type=Path)
    args=parser.parse_args()
    export_brake(args.source,args.coefficients,args.curve,args.output)
