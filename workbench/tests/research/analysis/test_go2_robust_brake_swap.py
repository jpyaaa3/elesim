import numpy as np
import pytest

from workbench.research.experiments.go2_robust_brake_swap import swap


@pytest.mark.parametrize("mode", ["lead", "stand", "base", "both"])
@pytest.mark.parametrize("chosen", [7,113])
def test_separate_initial_torque_and_placement_without_changing_bank(mode, chosen):
    bank = {key:np.broadcast_to(np.arange(140)[:,None,None], (140,8,3))
            for key in ("lead_records", "coeff", "feedback", "signatures")}
    new, indices = swap(bank, chosen, mode)
    lead = 113 if mode in ("both","lead") else chosen
    late = 113 if mode in ("both","stand") else chosen
    assert indices == (chosen,lead,late)
    for key in bank:
        np.testing.assert_array_equal(bank[key][:,0,0],np.arange(140))
        mask = np.arange(140)!=chosen
        np.testing.assert_array_equal(new[key][mask],bank[key][mask])
    np.testing.assert_array_equal(new["signatures"],bank["signatures"])
    for key in ("lead_records","coeff"):
        np.testing.assert_array_equal(new[key][chosen,:3],lead)
    np.testing.assert_array_equal(new["lead_records"][chosen],lead)
    np.testing.assert_array_equal(new["feedback"][chosen],late)
    np.testing.assert_array_equal(new["coeff"][chosen,3:],late)


def test_unregistered_mode_fails():
    with pytest.raises(ValueError):
        swap({},7,"swap")


def test_swap_preserves_robot_link_indices(monkeypatch):
    from types import SimpleNamespace
    from workbench.research.experiments.go2_robust_brake_swap import RepairRegression, SwapRegression

    links = [1, 3, 5, 8]
    def init(self, case, gait):
        self.case, self.gait, self.key, self.indices = case, gait, "W", links

    monkeypatch.setattr(RepairRegression, "__init__", init)
    monkeypatch.setattr(RepairRegression, "step", lambda *args: None)
    monkeypatch.setattr(RepairRegression, "export", lambda self: {})
    bank = {key:np.zeros((140, 24)) for key in ("lead_records", "coeff", "feedback", "signatures")}
    bank["lead_begin"] = .07
    policy = SimpleNamespace(finish=bank, stand=None)
    reg = SwapRegression({"r_swap":"both", "n":100}, SimpleNamespace(policy=policy))
    reg.step(107, SimpleNamespace(q=np.zeros((1, 12)), dq=np.zeros((1, 12))))
    assert policy.finish is bank and reg.indices is links
    np.testing.assert_array_equal(reg.export()["r_swap_indices"], [0, 113, 113])


def test_swing_axis_moves_only_unloaded_pair_and_never_restarts():
    from workbench.research.experiments.go2_robust_brake_swap import SwingAxis
    from workbench.research.analysis.go2_robust_swing_axis import Probe

    def run(direction):
        control = SwingAxis(Probe(), direction)
        q = np.repeat([[0., .7, -1.4]], 4, axis=1)
        feet = np.zeros((1,4,3))
        feet[0,:2,1] = .02
        body = np.array([[0.,0.,.33,1.,0.,0.,0.]])
        values = []
        for tick in range(69, 82):
            loads = np.zeros((1,4))
            if tick == 76:
                loads[0,2] = 1.01
            goal, _, _ = control.goals(np.array([tick*.01]),q,None,None,feet,
                                       loads,body,np.zeros(1))
            values.append(goal[0])
        return np.array(values)
    a = run(1)
    assert np.max(abs(a)) <= .035
    assert not a[:2].any() and not a[7:].any()
    assert not a[:,0::4].any() and not a[:,3::4].any()
    assert a[5,1] < 0 < a[5,2]
    np.testing.assert_array_equal(a,-run(-1))
    assert not run(0).any()
