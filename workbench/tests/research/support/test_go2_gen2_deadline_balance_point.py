from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_balance_point as bp


def sample():
    s = SimpleNamespace(rpy=np.array([[0., 0., np.pi/2]]), loads=np.array([[65.,65.,35.,35.]]),
                        world_velocity=np.zeros((1,3)), omega=np.zeros((1,3)), pos=np.array([[5.,3.,.30]]))
    s.feet = np.array([[[4.9,3.2,0.],[5.1,3.2,0.],[4.9,2.8,0.],[5.1,2.8,0.]]])
    return s


def test_reserve():
    s = sample()
    bias = bp.estimate(s)
    assert bias == pytest.approx(.06)
    brake = SimpleNamespace(attitude=s.rpy[0])
    assert bp.reserve(brake, s, bias) is None
    s.loads[0] = [90.,90.,10.,10.]
    assert bp.reserve(brake,s,.017) is None
    np.testing.assert_allclose(bp.reserve(brake,s,bias), [.060,.10,0.,.028])
    np.testing.assert_allclose(brake.trunk_reserve, [0.,.028], atol=1.e-12)
    assert bp.reserve(brake,s,bias) is None
    assert bp.reserve(brake,s,.15)[-1] == .030


def test_quiet_only():
    for field in ("world_velocity", "omega", "loads"):
        s = sample()
        getattr(s,field)[0,0] = .5
        assert bp.estimate(s) == 0.


def test_only_after_accepted_entry():
    class Brake:
        age = -1
        guarded = True
        def _advance(self, s):
            self.attitude = s.rpy[0]
        def command(self, s, tau):
            if tau:
                self.age += 1
                self._advance(s)
            return tau
    brake, log, s = Brake(), [], sample()
    s.loads[0] = [90.,90.,10.,10.]
    for k in range(3):
        assert bp.command(brake, s, k, k, .060, log) == k
        assert "_advance" not in vars(brake)
    assert len(log) == 1 and log[0][0] == 1
