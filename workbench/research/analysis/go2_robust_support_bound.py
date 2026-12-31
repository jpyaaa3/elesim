"""Optimistic instantaneous wrench bounds. These are never used as actuator requests."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

from .go2_robust_acceptance_registry import read, require, fingerprint
from .go2_robust_refit_compare import records
from ..experiments.go2_robust_support_couple import couple
from ..experiments.go2_robust_rear_damping import _arms_and_jacobian


def bound(x, prev, phase, age, demand):
    # Independent FK and force mapping. Box constraints relax the per-foot
    # ellipsoid, so the optimum can overstate the feasible torque projection.
    feet,jac = _arms_and_jacobian(x[16:28].reshape(3,4))
    rotation = Rotation.from_euler('xyz',[x[3],x[4],0.])
    feet = rotation.apply(feet)
    velocity = Rotation.from_euler('z',-x[5]).apply(x[6:9])
    velocity[2] = 0.
    low = np.minimum(prev[12:16],x[12:16]+age*np.minimum(x[12:16]-prev[12:16],0.))
    room = np.maximum(low-5.,0.)
    if phase.startswith('place_'):
        room[('FL','FR','RL','RR').index(phase[-2:])] = 0.
    limit = (room[:,None]*[.06,.06,.12]).ravel()
    response = np.zeros((12,12))
    moment = np.empty((3,12))
    for i in range(4):
        j = slice(3*i,3*i+3)
        response[j,j] = jac[i].T@rotation.as_matrix().T
        moment[:,j] = np.cross(feet[i],np.eye(3)).T
    objective = demand@moment[:2]/(demand@demand)
    equality = np.stack([moment[2],np.tile([0.,0.,1.],4)])
    inequality = np.vstack([response,-response,-np.tile(velocity,4)])
    result = linprog(-objective,A_ub=inequality,b_ub=np.r_[np.full(24,.005*90.),0.],
                     A_eq=equality,b_eq=np.zeros(2),bounds=np.column_stack((-limit,limit)),
                     method='highs')
    require(result.success, 'invalid wrench bound')
    return float(-result.fun)


def audit(root):
    controls = {}
    for group in ('aligned','second'):
        report = read(root/'checks'/('replication-'+group+'.json'))
        for (name,label),row in records(root,group,report).items():
            controls[group,name,label] = row
    out=[]
    for r in read(root/'checks/support-tilt.json'):
        if r['first_tilt'] is None:
            continue
        c,p,_ = controls[r['group'],r['name'],r['label']]
        require(fingerprint(p)==r['sha256'],'wrong source')
        with np.load(p,allow_pickle=False) as z:
            obs,clock,phase=z['robust_feedback'],z['rl_clock'][:,1],z['robust_phase']
        for item in r['samples']:
            if item['age'] < r['first_tilt']-12:
                continue
            k=c['n']+item['age']
            dq,force,m,d = couple(k,phase[k],obs[k],obs[k-1],clock[k],clock[k-1],horizontal=True)
            np.testing.assert_allclose(m,item['moment_nm'],atol=1.e-10,rtol=0.)
            upper=bound(obs[k],obs[k-1],phase[k],k-clock[k],d)
            actual=float((m@d)/(d@d))
            require(upper>=actual-1.e-7, 'inconsistent dynamics or invalid bound')
            out.append(dict(group=r['group'],name=r['name'],label=r['label'],k=k,
                            support=item['support'],lost=item['lost'],actual=actual,upper=upper))
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    rows=audit(root)
    (root/'checks/support-bound.json').write_text(json.dumps(rows,indent=2)+'\n')
    for n in (2,3,4):
        selected=[r for r in rows if r['support']==n]
        if selected:
            print(n,len(selected),np.median([r['actual'] for r in selected]),
                  np.percentile([r['upper'] for r in selected],[0,50,100]))
