from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_robust_plate_probe as probe


def test_plate_only(tmp_path, monkeypatch):
    p = probe.plate
    source = tmp_path/'old'
    dest = tmp_path/'new'
    dest.mkdir()
    (source/p.PLATE).parent.mkdir(parents=True)
    (source/p.PLATE).write_bytes(b'first')
    (source/'assets/base').mkdir()
    (source/'assets/base/test.obj').write_bytes(b'unmodified')
    (source/'arm.physics.urdf').write_bytes(b'arm')
    (source/'robot.physics.urdf').write_text(
        '<robot><collision><geometry><mesh filename="assets/plate/plate_mesh.obj"/>'
        '<mesh filename="assets/base/test.obj"/></geometry></collision></robot>')
    current = tmp_path/'current.obj'
    current.write_bytes(b'second')
    old = p.hashes(source)
    for key, value in [('OLD',old[p.PLATE]), ('NEW',sha256(b'second').hexdigest()),
                       ('ARM',old['arm.physics.urdf']), ('ROBOT',old['robot.physics.urdf'])]:
        monkeypatch.setattr(p,key,value)
    record = p.prepare(source,dest,current)
    assert record['original'] == p.hashes(source) == old
    assert record['current'] == {**old, p.PLATE:p.NEW}
    (source/p.PLATE).write_bytes(b'unknown')
    with pytest.raises(ValueError,match='original'):
        p.prepare(source, dest, current)


def test_changed_signals():
    fields = ('rows','robust_feedback','rl_clock','rl_sensors','write','robust_targets',
              'robust_phase','rl_options','landing_log','route_log','fault')
    old = {k:np.zeros((10,4)) for k in fields}
    new = dict(old,write=old['write'].copy(), rows=old['rows'][:8])
    new['write'][4,2] = 1
    assert probe.differences(old, new) == {'write':4,'rows':8}


def test_certificate_rejects_changed_path(monkeypatch):
    rows = [dict(name=f'case-{i}-xc01', arm_certificate={'accepted':True},
                 split='development', boot=True) for i in range(6)]
    monkeypatch.setattr(probe, 'read', lambda path: rows)
    monkeypatch.setattr(probe, 'checked_path', lambda *args: Path('plan'))
    monkeypatch.setattr(probe, 'certify_arm', lambda:dict(probe.CURRENT, accepted=True, capture=[0]))
    with pytest.raises(ValueError, match='path'):
        probe.plan(Path('root'),stage=True)
