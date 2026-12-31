from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_lateral_pick as pick


XY = np.array([[.2, .14], [.2, -.14], [-.2, .14], [-.2, -.14]])
LOADS = np.array([112., 15., 67., 6.])


def test_all_four_define_pressure_and_mirror():
    new, before, after = pick.select(0, [3], -.12, LOADS, XY)
    assert new == 1 and before < 0. < after
    reflected = pick.select(1, [2], .12, LOADS[[1, 0, 3, 2]], XY)
    np.testing.assert_allclose(reflected, [0, before, after])
    # The same world rotation, offset and load scaling cannot change the ranking.
    turned = XY @ np.array([[0., 1.], [-1., 0.]]) + [1., -4.]
    np.testing.assert_allclose(pick.select(0, [3], -.12, LOADS*2, turned), [1, before, after])


@pytest.mark.parametrize("leg,done,angle", [
    (0, [], -.2), (0, [3, 1, 2], -.2), (0, [3], -.11999), (0, [3], .2),
    (0, [3], np.nan), (1, [3], .2), (2, [3], -.2), (0, [0], -.2),
])
def test_leave_existing_choice(leg, done, angle):
    assert pick.select(leg, done, angle, LOADS, XY) is None


def test_no_eligible_alternative():
    assert pick.select(0, [3], -.2, [112., 15., 67., 5.], XY) is None
    assert pick.select(0, [3], -.2, LOADS, XY * 0.) is None
    assert pick.select(0, [3, 1], -.2, LOADS, XY) is None
    assert pick.select(0, [3], -.2, [112., 15., np.nan, 6.], XY) is None


class Brake:
    floor_return = True
    landing_loads = None
    front_ticks = 10
    step = 0

    def _advance(self, s):
        self.leg = 0
        self.done = [3]
        self.phase = "place_FL"

    def command(self, s, tau):
        self._advance(s)
        return self.phase


def test_only_new_selection_before_swing():
    b = Brake()
    s = SimpleNamespace(feet=np.c_[XY, np.ones(4)][None], loads=LOADS[None],
                        rpy=np.array([[-.14, 0., 0.]]))
    log = []
    args = (b, s, None, 617)
    assert pick.command(*args, (.8, 0., .8), 42, log) == "place_FL"
    b.step = 1
    assert pick.command(*args, (0., .35, .8), 42, log) == "place_FL"
    assert not log
    b.step = 0
    assert pick.command(*args, (0., .35, .8), 42, log) == "place_FR"
    assert b.leg == 1 and b.done == [3] and b.swing_ticks == 10 and "_advance" not in vars(b)
    np.testing.assert_array_equal(b.lift, s.feet[0, 1])
    assert log[0][:5] == (617, 575, 1, 0, 1)
    b.command = lambda s, tau: 1/0
    with pytest.raises(ZeroDivisionError):
        pick.command(*args, (0., .35, .8), 42, log)
    assert "_advance" not in vars(b)


def test_replay_checks_missing_and_unjustified_pick():
    n = 52
    z = dict(rows=np.zeros((n+1, 59)), robust_feedback=np.zeros((n, 52)),
             robust_targets=np.zeros((n, 50)), trace=np.zeros((n, 39)),
             robust_phase=np.array(["walk"]+["decel"]*24+["transfer"]*5+
                                   ["place_RR"]*13+["place_FR"]*9))
    z["trace"][0, :3] = [0., .35, .8]
    z["robust_targets"][25:, 1] = 1.
    f = z["robust_feedback"]
    f[:, 40:52] = np.c_[XY, np.zeros(4)].ravel()
    f[:, 12:16] = LOADS
    f[43, 3] = -.14
    d = pick.select(0, [3], -.14, LOADS, XY)
    z["cts_pick_log"] = np.array([[43, 1, 1, 0, *d, -.14, 6.]])
    args = (dict(scene=0, split="screen"), z, ("lateral-pick", set(range(16))))
    pick.verify(*args)
    z["cts_pick_log"][0, 4] = 2
    with pytest.raises(ValueError, match="trace mismatch"):
        pick.verify(*args)
    z["cts_pick_log"] = np.empty((0, 9))
    with pytest.raises(ValueError, match="trace mismatch"):
        pick.verify(*args)
    z["robust_phase"][43:] = "place_FL"
    with pytest.raises(ValueError, match="selection"):
        pick.verify(*args)
