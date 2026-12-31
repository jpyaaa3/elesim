"""Causal activation and removal of the early front-foot request."""
from pathlib import Path

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_lead as lead


@pytest.fixture(autouse=True)
def sim_equations(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))


def simulate(study="lead-plus", foot=0, stop=8, low=9, touch=17, opposite=45.,
             command=(.8, 0., .8), actor_after=0.):
    q = np.array([.1,-.1,.1,-.1,.8,.8,1.,1.,-1.5,-1.5,-1.5,-1.5])
    n = 68
    samples = np.zeros((n, 52))
    samples[:stop,:3] = samples[36:40,:3] = command
    samples[:,12:16] = 40.
    samples[:,12+1-foot] = opposite
    samples[low:touch,12+foot] = 5.
    samples[touch+1:,12+foot] = 0.
    samples[:,16:28] = q
    trials = np.where(samples[:,:3].any(1), "walk", "decel")
    y = np.zeros((n,50))
    y[:,0] = np.arange(n)
    y[touch+touch%2:,18+foot] = actor_after
    controller = lead.Lead(study)
    for k in range(n):
        change = controller.apply(k, trials[k], False, samples[k], q, y[k,14:26])
        y[k,26:38] = q + change
        y[k,38:50] = y[k,26:38] + y[k,14:26]
    return dict(robust_targets=y, robust_phase=trials, robust_feedback=samples,
                cts_swing_step=np.array(controller.steps), cts_swing_extra=np.array(controller.log),
                cts_swing_base=np.array(controller.bases))


@pytest.mark.parametrize("foot", [0,1])
@pytest.mark.parametrize("study,sign", lead.SIGNS.items())
def test_symmetric_start_odd_touch_and_no_retry(foot, study, sign):
    z = simulate(study,foot,stop=7,low=6,touch=15)
    delta = z["cts_swing_extra"]
    np.testing.assert_array_equal(delta[1::2], delta[::2])
    assert not delta[:8].any() and np.all(delta[8:22].any(1)) and not delta[22:].any()
    assert np.max(abs(delta)) == pytest.approx(.032)
    assert not np.delete(delta.reshape(-1,3,4), foot, axis=2).any()
    assert (sign*z["cts_swing_step"][8:22,foot] > 0.).all()
    lead.verify(dict(scene=0,split="screen"), z, (study,set(range(16))))
    z["cts_swing_extra"][8,foot] += .0001
    with pytest.raises(ValueError, match="unverified"):
        lead.verify(dict(scene=0,split="screen"), z, (study,set(range(16))))


@pytest.mark.parametrize("kwargs", [dict(low=17,touch=25),dict(opposite=7.),
                                    dict(command=(.8,0.,0.)),dict(command=(-.8,0.,.8)),
                                    dict(command=(.8,.35,.8))])
def test_wrong_phase_support_or_command(kwargs):
    assert not simulate(**kwargs)["cts_swing_extra"].any()


def test_release_without_contact():
    extra = simulate(low=4,touch=29)["cts_swing_extra"]
    assert extra[20].any() and not extra[28:].any()


@pytest.mark.parametrize("actor", [-.009,.009])
def test_combined_limit_even_if_actor_picks_up_contact(actor):
    z = simulate(actor_after=actor)
    y = z["robust_targets"]
    correction = z["cts_swing_extra"] + y[:,14:26]
    assert abs(correction).max() <= .04 and abs(np.diff(correction,axis=0)).max() <= .010000000001
    assert not z["cts_swing_extra"][32:].any()
