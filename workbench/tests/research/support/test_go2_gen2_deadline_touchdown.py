from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.support.go2_gen2_deadline_touchdown import confirm


@pytest.mark.parametrize("leg", [2,3])
def test_notice_only_first_sample_in_double_hind_transfer(leg):
    s = SimpleNamespace(rot=[Rotation.from_euler("xyz", [.1,.2,.3]).inv()],
                        loads=np.array([[111.,88.,10.,10.]]))
    brake = SimpleNamespace(release_tick=4, leg=leg, done=[leg^1], step=13,
                            swing_ticks=12, bearing=1, floor_weight=np.full(4,.80))
    previous = np.ones(4)
    active = [leg^1,leg]
    delta = np.full((4,3),-.03)
    raw = delta[active]*.80
    result = confirm(brake,s,previous,active,delta,raw)
    shift = s.rot[0].inv().apply(result-raw)
    assert np.array_equal(raw[0], result[0])
    assert np.allclose(shift[1,:2], 0.)
    assert -.010 <= shift[1,2] < 0.
    assert np.isclose(-shift[1,2],brake.contact_debit[-1])
    assert brake.bearing == 1 and np.all(brake.floor_weight == .80)
    for key,value in (("done",[]), ("done",[0]), ("bearing",0), ("bearing",2), ("step",11)):
        changed = SimpleNamespace(**(vars(brake)|{key:value}))
        assert confirm(changed,s,previous,active,delta,raw) is raw
    s.loads[0,leg]=5.
    assert confirm(brake,s,previous,active,delta,raw) is raw


@pytest.mark.parametrize("leg", [2, 3])
def test_only_after_a_missed_hind_confirmation(leg):
    from workbench.research.support.go2_gen2_deadline_touchdown import retry
    s = SimpleNamespace(rot=[Rotation.from_euler("xyz", [.1, .2, .3]).inv()],
                        loads=np.full((1, 4), 25.))
    brake = SimpleNamespace(leg=leg, done=[leg ^ 1, leg ^ 2], step=13,
                            swing_ticks=12, bearing=1, floor_weight=np.full(4, .8))
    active = brake.done + [leg]
    delta = np.full((4, 3), -.03)
    raw = delta[active]*.8
    args = (brake, s, np.ones(4), active, delta, raw)
    assert retry(*args) is raw
    brake.bearing = 0
    s.loads[0, leg] = 5.
    assert retry(*args) is raw
    brake.bearing = 1
    s.loads[0, leg] = 13.
    after = retry(*args)
    assert np.array_equal(after[:-1], raw[:-1])
    shift = s.rot[0].inv().apply(after[-1]-raw[-1])
    assert np.allclose(shift[:2], 0.) and -.010 <= shift[2] < 0.
    assert brake.bearing == 1 and np.all(brake.floor_weight == .8)
    for attrs in (dict(leg=0), dict(done=[]), dict(done=[leg ^ 1]), dict(step=10), dict(bearing=2)):
        other = SimpleNamespace(**(vars(brake) | attrs))
        assert retry(other, *args[1:]) is raw
