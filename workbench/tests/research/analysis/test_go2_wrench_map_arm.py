"""Pinned public trajectory checks and an independent plate-wrench reference."""
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_wrench_map_arm as arm
from workbench.research.experiments.go2_gen2_inverse import InverseArm
from workbench.research.experiments.go2_gen2_arm import samples


def test_motionless_force_and_lever():
    q = np.tile(samples('hold', 1)[0], (5,1))
    empty, _ = arm.payload.compose_urdf('0', 0.)
    full, manifest = arm.payload.compose_urdf('G', 1.)
    a, gravity, _ = arm.solve(empty, q)
    b, static, _ = arm.solve(full, q)
    np.testing.assert_allclose(a, gravity, atol=1.e-11)
    np.testing.assert_allclose(b, static, atol=1.e-11)
    np.testing.assert_allclose(a[:,2], -9.81*4.5, atol=1.e-7)
    link = next(row for row in arm._poses(empty,q) if row[0]=='gripper_base')
    p,rot = link[2][:2]
    center = p[0]+rot[0]@manifest['payload']['center_m']
    force = [0.,0.,-9.81]
    np.testing.assert_allclose(b[0]-a[0], np.r_[force,np.cross(center,force)], atol=1.e-11)


def test_dynamic_inverse_and_shift_to_base():
    q = samples('four', 100)
    raw,_ = arm.payload.compose_urdf('G', 1.)
    wrench,static,effort = arm.solve(raw,q)
    assert np.max(abs(wrench-static)) > .02
    links = list(arm._poses(raw,q))
    joints = {j.find('child').get('link'): j.get('name') for j in ET.fromstring(raw).findall('joint')}
    names = [joints[name] for name,_,_,kind,*_ in links if kind!='fixed']
    info = dict(links=[row[0] for row in links], arm_names=names,
                centers=[row[-1].center for row in links],
                mass=[row[-1].mass for row in links],tensors=[row[-1].inertia for row in links])
    inverse = InverseArm(raw, info)
    dq,ddq,_,_ = arm.rates(q)
    # The reference accumulates at each joint and finally at the plate.
    # Our vectorized model accumulates global moments at the base origin.
    def expand(vec):
        return np.r_[np.repeat(vec,[1,1,5,5]),0.,0.]
    for tick in (1,27,49,51,99,125,162,200):
        poses = [row[2] for row in links]
        xyz = np.array([p[0][tick] for p in poses])
        wxyz = Rotation.from_matrix(np.array([p[1][tick] for p in poses])).as_quat()[:,[3,0,1,2]]
        torque,load = inverse.solve(xyz,wxyz,expand(dq[tick]),expand(ddq[tick]),root_acc=np.zeros(3),
                                    root_omega=np.zeros(3),root_alpha=np.zeros(3))
        load[3:] += np.cross(xyz[0],load[:3])
        np.testing.assert_allclose(wrench[tick],-load,atol=1.e-10)
        np.testing.assert_allclose(effort[tick,::-1],torque/inverse.bounds,atol=1.e-10)


def test_invalid_speed_and_geometry_rejected():
    with pytest.raises(ValueError,match='servo envelope'):
        arm.rates(samples('four',1))
    with pytest.raises(ValueError,match='URDF range'):
        arm.solve(arm.payload.MODEL.read_bytes(), np.tile([-.14,0.,0.,0.],(10,1)))


def test_whole_group_mass_variation():
    # Use the curated rail independently of optional large development archives.
    first = []
    for row in arm.sample_arms():
        first.append(row)
        if len(first)==17:
            break
    assert {r['mode'] for r in first}=={'0','G','H'}
    assert len({r['path_sha256'] for r in first})==1
    assert first[-1]['diameter_mm']==150 and first[-1]['mass_kg']==3.
    assert all(0.<r['peak_effort_ratio']<1. for r in first)
    np.testing.assert_allclose(first[12]['wrench'], (first[0]['wrench']+first[16]['wrench'])/2,atol=1e-11)
    np.testing.assert_allclose(first[16]['wrench'][:,2],-9.81*7.5,atol=1.e-7)
    assert np.any(np.abs(first[16]['wrench'][:,0])>.1)


def test_retiming_is_inertial_only():
    nominal = next(arm.sample_arms())
    fast = next(arm.sample_arms(fast=True))
    factor = fast['speedup']
    assert factor>1 and fast['dt']*factor==pytest.approx(arm.DT)
    assert max(fast['peak_speed_fraction']+fast['peak_accel_fraction'])==pytest.approx(1.)
    np.testing.assert_array_equal(fast['q'],nominal['q'])
    np.testing.assert_array_equal(fast['static'],nominal['static'])
    np.testing.assert_allclose(fast['wrench']-fast['static'],
                               (nominal['wrench']-nominal['static'])*factor**2,atol=1.e-11)
    with pytest.raises(ValueError,match='retimed servo'):
        arm.solve(arm.payload.MODEL.read_bytes(),nominal['q'],factor*1.05)


def test_missing_generated_tree_is_reproducible(monkeypatch,tmp_path):
    original = list(arm.paths())
    monkeypatch.setattr(arm,'ARCHIVE',tmp_path)
    compact = list(arm.paths())
    assert len(compact)==32
    for (a,cert),(b,restored) in zip(original,compact,strict=True):
        np.testing.assert_array_equal(a['q'],b['q'])
        assert a['path_sha256']==b['path_sha256'] and cert==restored
