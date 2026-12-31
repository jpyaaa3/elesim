"""Physics schedules without importing Genesis or opening a real evaluation draw."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_robust_domain as sim


@dataclass
class Sample:
    pos: np.ndarray
    rot: Rotation
    world_velocity: np.ndarray
    omega: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    feet: np.ndarray
    loads: np.ndarray

    @property
    def rpy(self):
        return self.rot.inv().as_euler('xyz')


def sample(t):
    return Sample(np.full((1,3),t),Rotation.from_euler('z',[-.1*t]),np.full((1,3),-t),
                  np.full((1,3),t),np.full((1,12),t),np.full((1,12),t),
                  np.full((1,4,3),t,dtype=float),np.full((1,4),t,dtype=float))


def case():
    j = [[0,1],[3,2],[5,1]]
    return dict(suite='E2',n=20,noise_seed=27,gyro_sigma=.008,events=[],
                physical=dict(upper_mass_kg=4.5,com_mm=[0.,0.],foot_friction=[.79]*4,
                              delay_ticks=dict(joints=j,loads=j,arm=j,imu=[[0,2],[3,1],[5,2]])))


def test_delivered_feedback_is_causal_and_distinct_from_raw_guard():
    sensor = sim.DelayedSensors(case())
    seen, body = [], []
    samples = [sample(t) for t in range(7)]
    for t, s in enumerate(samples):
        z = sensor.observe(t,s)
        assert z.q[0,0]==z.loads[0,0]==sensor.capture_tick
        assert np.allclose(z.omega[0]-sensor.noise[t],z.pos[0])
        assert z.rpy[0,2]==pytest.approx(z.pos[0,0]*.1)
        seen.append(int(z.q[0,0]))
        body.append(int(z.pos[0,0]))
        z.loads[...] = -11
        z.feet[...] = -9
    assert seen == [0,0,1,1,2,4,5]
    assert body == [0,0,0,2,3,3,4]
    assert all((s.loads==t).all() and (s.feet==t).all() for t,s in enumerate(samples))
    with pytest.raises(ValueError,match='duplicated'):
        sensor.observe(6,samples[6])


@pytest.mark.parametrize('clock',[[[0,-1]],[[1,1]],[[0,2],[2,2],[2,1]],[[0,0]],[[0,1],[999,2]]])
def test_no_future_or_out_of_bounds_clocks(clock):
    c=case()
    c['physical']['delay_ticks']['imu']=clock
    with pytest.raises(ValueError):
        sim.timestamps(c)


def test_material_uses_actual_each_foot_and_lab_heading():
    c=case()
    c['events']=[dict(type='boundary',axis='W',distance_m=.42,after_friction=[.81,.82,.83,.84])]
    event=sim.Excitation(c)
    s=sample(0)
    s.rot=Rotation.from_euler('z',[-np.pi/2])
    s.feet[:,:,0]=2.
    s.feet[:,:,1]=[.6,.3,.41,.45]
    np.testing.assert_allclose(event.sample(0,s)[0],[.81,.79,.79,.84])
    s.feet[0,3,1]=.30
    s.rot=Rotation.from_euler('z',[0.])
    np.testing.assert_allclose(event.sample(1,s)[0],[.81,.79,.79,.79])


@pytest.mark.parametrize('suite', ['E1','E2','E4'])
def test_world_impulse_on_true_load_crossing_or_fixed_tick(suite):
    c=case()
    c['suite']=suite
    pulse=dict(type='push',frame='world',reference='body_com',tick=3,axis='-x',duration=10)
    if suite=='E1':
        pulse.update(acceleration_m_s2=.5,trigger='travel')
    else:
        pulse.update(impulse_ns=.76,trigger='transfer' if suite=='E2' else 'middle',end_search=15)
    c['events']=[pulse]
    event=sim.Excitation(c,20.)
    force=[]
    for t in range(18):
        s=sample(t)
        p=event.sample(t,s)[1]
        if p is not None:
            force.append([t,*p])
    start=6 if suite=='E2' else 3
    np.testing.assert_array_equal(np.array(force)[:,0],np.arange(start,start+10))
    np.testing.assert_allclose(np.sum(force,axis=0)[1:]*.01,[-1. if suite=='E1' else -.76,0.,0.])


@pytest.mark.parametrize('mass,x,y', [(4.5,0.,0.),(4.5,7.68,0.),(4.5,0.,-7.68),(4.725,0.,0.)])
def test_variant_no_geometry_edit_and_physically_admissible_moments(mass,x,y,tmp_path):
    model=Path(__file__).resolve().parents[4]/'payload/data/models/assemblies/zed-mini'
    orig=ET.parse(model/'arm.physics.urdf')
    c=case()
    c['physical'].update(upper_mass_kg=mass,com_mm=[x,y])
    ab=SimpleNamespace(MODEL=model,URDF_HASH=sim.legacy._hash(model/'robot.physics.urdf'))
    try:
        meta=sim.prepare_models(ab,[c],tmp_path)
        actual=ET.parse(ab.MODEL/'arm.physics.urdf')
        assert sum(sim.legacy._masses(actual).values())==pytest.approx(mass)
        for old,new in zip(orig.findall('link'),actual.findall('link'),strict=True):
            assert [ET.tostring(el) for el in old.findall('collision')]==[
                ET.tostring(el) for el in new.findall('collision')]
            if old.find('inertial/mass') is not None:
                a,b,d=np.linalg.eigvalsh(sim.legacy._tensor(new))
                assert a>0 and a+b>=d-1.e-12
        shifted=1000*np.array(meta['plate_shift_m'])*sim.legacy._masses(actual)['plate']/mass
        np.testing.assert_allclose(shifted,[x,y,0.])
        assert meta['source_hash']==sim.legacy._hash(model/'robot.physics.urdf')
        with pytest.raises(ValueError):
            sim.prepare_models(ab,[c],tmp_path)
    finally:
        if hasattr(ab,'robust_tmp'):
            ab.robust_tmp.cleanup()
