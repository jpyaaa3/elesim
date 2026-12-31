"""Boundary and tamper cases for the predeclared compound score."""
import json
import numpy as np
import pytest
from workbench.research.analysis.go2_compound_score import (
    velocity, score, solver_audit, stance_excursion, stable, final_hold, within)


def arc(command=(-.8,0,.8), n=350, scale=1.):
    r=np.zeros((n+221,59))
    r[:,0]=np.arange(len(r))
    r[:,6]=np.rad2deg((2.9+.01*command[2]*np.minimum(r[:,0],n)*scale+np.pi)%(2*np.pi)-np.pi)
    r[:n,56:]=command
    yaw=np.unwrap(np.deg2rad(r[:,6]))
    mid=(yaw[1:]+yaw[:-1])/2.
    r[1:,1]=np.cumsum(.01*scale*(r[:-1,56]*np.cos(mid)-r[:-1,57]*np.sin(mid)))
    r[1:,2]=np.cumsum(.01*scale*(r[:-1,57]*np.cos(mid)+r[:-1,56]*np.sin(mid)))
    r[:,10:14]=50.
    r[0,9]=1.
    r[-100:,9]=1.
    return r


def make(tmp_path,rows):
    n=len(rows)-1
    w=np.zeros((n,19))
    w[:,0]=1
    case=dict(name='test',path='D0',key='SQ',seed=1,boot=True)
    stats=dict(rows=rows,write=w,ms=np.ones((n,5)),wall=5.,fault='',
               prep=np.zeros(5),boundary=np.zeros(3),boot=True,stages=np.repeat('cts',n+1),
               source=np.tile([2,0,-1,-1,-1,0,0],(n,1)),attempts=[],case=json.dumps(case))
    file=tmp_path/'test.npz'
    np.savez(file,**stats)
    return file,stats,case


@pytest.mark.parametrize('scale',[.9,1.,1.1,0.,-1.])
def test_signed_arc_wrapping(tmp_path,scale):
    r=arc(scale=scale)
    r[28,4]=10
    file,data,case=make(tmp_path,r)
    v=velocity(r)
    np.testing.assert_allclose(v[:350].mean(0),np.array([-.8,0.,.8])*scale,atol=1.e-10)
    out=score(file,case)
    assert out['strict']==(.9<=scale<=1.1)
    assert out['rx']==pytest.approx(scale*100)
    assert out['rw']==pytest.approx(scale*100)
    assert out['independent']
    case['key']='SE'
    r[:350,58]=-.8
    np.savez(file,**{**data,'case':json.dumps(case)})
    assert score(file)['rw']==pytest.approx(-scale*100)


def test_bad_schema_command_and_short_trace(tmp_path):
    for change in ('duplicate','missing','nan','unknown','seed','tail'):
        r=arc()
        if change=='duplicate': r[112,0]=111
        if change=='nan': r[10,6]=np.nan
        if change=='missing': r=r[:-1]
        if change=='unknown': r[0,56]=0
        f,a,c=make(tmp_path,r)
        if change=='seed': c['seed']+=1
        if change=='tail': c['tail']=219
        with pytest.raises(ValueError): score(f,c)


def test_recovery_stand_and_five_newtons(tmp_path):
    assert not final_hold(np.ones(49),50)
    assert not final_hold(np.ones(99),100)
    assert stable(np.r_[False,np.ones(50)],50)
    assert not stable(np.r_[True,False,np.ones(50)],50)
    assert not within(1.,110.0001)
    r=arc()
    r[11,7]=1.
    r[12:21,8]=1.
    r[22,8]=1.
    r[360,9]=1.
    r[2:4,44]=.01
    r[4,10]=5.
    r[5:,44]=.1
    assert stance_excursion(r)[0]==pytest.approx(10.)
    s=score(make(tmp_path,r)[0])
    assert not s['strict'] and s['reentered'] and s['home']
    assert s['recovery']==1 and s['reposition']==2


@pytest.mark.parametrize('reason',['missing','old','submit','fallback','reuse','other','missing_write','constructor'])
def test_no_solver_tampering(tmp_path,reason):
    f,a,c=make(tmp_path,arc())
    if reason=='missing': del a['source']
    if reason=='old': a['boundary'][0]=1
    if reason=='submit': a['write'][5,5]=1
    if reason=='fallback': a['source'][42,-1]=1
    if reason=='reuse': a['source'][42,4]=41
    if reason=='other': a['source'][22,0]=1
    if reason=='missing_write': a['write'][12,0]=0
    if reason=='constructor': a['attempts']=['failed']
    assert not solver_audit(a,c,a['write'])[2]
