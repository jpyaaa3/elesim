from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments.go2_robust_hold_drag import basis, forces

FEET=np.array([[.2,.16,-.28],[.2,-.16,-.28],[-.2,.16,-.28],[-.2,-.16,-.28]])
LOADS=np.array([28.,37.,41.,50.])


def test_planar_opposition_and_bound():
    for v in np.array([[.05,-.03],[-.015,0.],[.1,.2],[-.3,.8]]):
        f=forces(LOADS,FEET,v)
        assert np.all(np.linalg.norm(f,axis=1)<=.08*(LOADS-5.)+1.e-12)
        np.testing.assert_allclose(np.cross(FEET,f).sum(0),0.,atol=1.e-12)
        assert abs(f[:,2].sum())<1.e-12
        assert -f[:,:2].sum(axis=0)@v<0.
    assert not forces(LOADS,FEET,np.array([.01,0.])).any()
    assert not forces(np.array([12.,30.,50.,70.]),FEET,v).any()
    with pytest.raises(ValueError):
        forces(LOADS,FEET,v*np.nan)


def test_rotation_translation_and_expiry():
    def run(angle,age):
        pose=Rotation.from_euler('z',angle)
        sample=SimpleNamespace(rot=[pose.inv()],feet=pose.apply(FEET)[None]+[1.,2.,3.],
                               world_velocity=pose.apply([[.07,.03,0.]]),
                               loads=LOADS[None],q=np.repeat([[0.,.8,-1.5]],4,axis=1))
        return basis(sample,FEET,age)
    q=run(0.,0)
    assert 0.<abs(q).max()<=.006
    np.testing.assert_allclose(q,run(1.2,0),atol=1.e-12)
    assert not run(-.8,30).any()


def test_zero_extension_and_fresh_contact(tmp_path):
    from workbench.research.experiments import go2_robust_hold_policy as hold
    prior=hold.ctx.VERSION,hold.actor.CHANNELS
    old=np.arange(np.prod(hold.rail.SHAPE)).reshape(hold.rail.SHAPE).astype(float)
    wide=hold.expand(old).reshape(4,10,-1)
    assert not wide[:,7].any()
    restored=np.delete(np.delete(wide,7,axis=1),np.s_[-8:-4],axis=2)
    np.testing.assert_array_equal(restored.reshape(old.shape),old)
    with hold.active():
        w=np.zeros(hold.SHAPE)
        w[7,0]=1.
        path=tmp_path/'warm.npz'
        sha=hold.ctx.save(path,w,w)
        model=hold.HoldPolicy(dict(mode='context',path=path,sha256=sha))
        sample=SimpleNamespace(rot=[Rotation.identity()],feet=FEET[None],
                               world_velocity=np.array([[.07,.03,0.]]),
                               loads=LOADS[None],q=np.repeat([[0.,.8,-1.5]],4,axis=1),
                               omega=np.zeros((1,3)),rpy=np.zeros((1,3)))
        model.last=np.array([.8,0.,.8])
        for k in range(33):
            model.observe(k,k,np.zeros(12),np.zeros(12),stamps=[k,max(0,k-2),k,k])
            out=model.step(k,sample,np.zeros(3),'hold',FEET)
            if k%2==0:
                assert bool(out.any())==(4<=k<30)
        trace=model.export()
        assert trace['rl_options'].shape==(1,7+len(hold.FEATURES))
        assert trace['rl_index'][2,7]==0
    assert prior==(hold.ctx.VERSION,hold.actor.CHANNELS)
