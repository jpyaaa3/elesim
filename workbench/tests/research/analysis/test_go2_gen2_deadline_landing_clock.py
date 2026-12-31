import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_landing_clock as landing


@pytest.mark.parametrize("leg", (2, 3))
@pytest.mark.parametrize("changed", (0, 1, 2))
def test_only_changed_source_gets_credit(leg, changed):
    base = np.tile(np.array([0., .8, -1.5]*4), (3, 1))
    fixed, policy = np.zeros_like(base), np.zeros_like(base)
    pose = np.zeros(59)
    pose[4:6] = [5., -3.]
    (base, fixed, policy)[changed][2, leg*3+2] += .04
    total = base + fixed + policy
    parts = landing.breakdown(2, leg, pose, base, fixed, policy, total)
    values = list(parts.values())
    assert abs(values[changed]) > 1.
    assert all(abs(v)<1.e-8 for i,v in enumerate(values) if i != changed)


def test_unexplained_output_or_odd_tick_update_invalid():
    base, fixed, policy = np.zeros((3, 2, 12))
    fixed[1, 0] = .02
    args = (1, 2, np.zeros(59), base, fixed, policy)
    with pytest.raises(ValueError, match="odd-tick"):
        landing.breakdown(*args, base+fixed)
    with pytest.raises(ValueError, match="unexplained"):
        landing.breakdown(*args, base)


@pytest.mark.parametrize("stop", (4, 5, 7))
def test_no_future_information_past_phase_or_failure(stop):
    arr = np.zeros((8,12))
    frames, feedback, write = np.zeros((9,59)), np.zeros((8,52)), np.zeros((8,19))
    a = dict(rows=frames, robust_feedback=feedback, write=write)
    frames[3,12] = 20.
    feedback[4,14] = 17.
    contact = dict(tick=3, delivered_N=0., change_mm=dict(joint=0.))
    event = dict(begin=1, stop=stop, leg="RL", returned=contact)
    r = landing.contact_record(event,a,arr,arr,arr,stop)
    assert not r["even"] and r["after_N"] == 0.
    assert r["update_loads_N"] == ([] if stop==4 else [17.])
    assert r["update_ticks"] == ([] if stop==4 else [4])
    assert len(r["physical_N"]) == (3 if stop == 4 else 4)
