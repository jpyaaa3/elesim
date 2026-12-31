from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments.go2_robust_corner import Corner, retention, Destination


def test_retention_depends_only_on_measured_loss():
    a = np.array([80., 40., 50., 30.])
    assert retention(a, a, 2, 0) == 0.
    assert retention(a, a, 2, 3) == .5
    assert retention(a+1., a, 2, 3) == .54
    assert retention(a+9., a, 2, 3) == .55
    assert retention(a-1., a, 2, 3) == .5
    assert retention(a*0., a, 2, 3) == 0.


@pytest.mark.parametrize("toe", range(4))
@pytest.mark.parametrize("enabled", [False, True])
def test_only_partner_and_no_extra_motion_outside_swing(monkeypatch, toe, enabled):
    monkeypatch.setattr(Destination, "_place", lambda self,s: np.zeros((4,3)))
    b = Corner.__new__(Corner)
    b.done, b.leg, b.retain = [toe], 3-toe, enabled
    b.preload = np.tile([.1, -.1, .01], (4,1))
    b.share, b.corner, b.swing_ticks = 0., [], 12
    loads = np.full(4, 60.)
    loads[toe] = 12.
    b.landing_loads = SimpleNamespace(k=3, stamp=1, prior_stamp=0, fresh=True,
                                      prior=loads, loads=loads)
    commands = []
    for t in range(14):
        b.step = t
        commands.append(b._place(None))
    a = np.stack(commands)
    assert not a[0].any() and not a[12:].any()
    assert not np.delete(a, toe, axis=1).any()
    assert abs(a).max() == (.03 if enabled else 0.)
    assert abs(np.diff(a,axis=0)).max() <= .0100000001
