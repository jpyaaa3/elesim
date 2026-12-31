import json

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_reach_jump as jump


def test_weight_recovers_gradually_and_reacts_immediately_to_unloading():
    np.testing.assert_allclose(jump.weights([15., 12., 11., 0., 21., 19., 5., 4.]),
                               [0., .3, .4, 1., .8, .6, 1., 1.])


@pytest.mark.parametrize("loads", [[], [np.nan], [np.inf, 0.]])
def test_require_measured_history(loads):
    with pytest.raises(ValueError):
        jump.weights(loads)


def test_damper_uses_only_available_stance_force():
    obs = np.zeros(52)
    obs[6] = .01
    obs[12:16] = 35.
    kp = np.full(12, 90.)
    assert jump.damper(obs, kp) == pytest.approx(-.213*1.05/4./90.)
    obs[15] = 5.
    assert jump.damper(obs, kp) == 0.
    obs[15], obs[6] = 100., 1.
    with pytest.raises(ValueError, match="nonlinear"):
        jump.damper(obs, kp)


def test_peak_decomposition_keeps_state_and_writer_clocks_separate(monkeypatch):
    k = 35
    x, f, y = np.zeros((k+3, 59)), np.zeros((k+2, 52)), np.zeros((k+2, 50))
    y[1:, 1] = 1.
    x[:, 3] = .3
    x[k-1:k+2, 31] = [-1.3, -1.32, -1.31]
    x[:, 13] = 15.
    x[k, 13] = 0.
    f[:, 15], f[:, 27] = x[:-1, 13], x[:-1, 31]
    f[:, 9] = .2
    f[0, 0] = -.8
    ref = dict(body=np.array([0., 0., .3]), rpy=np.zeros(3), kp=np.full(12, 90.),
               feet=np.tile([-.25, -.18, -.28], (4, 1)))
    x[k, 1] = -.02
    trace = np.zeros((2, 39))
    trace[:, 0] = [k-1, k]
    trace[:, 38] = [jump.angles(ref["feet"][3]+[d, 0., 0.], 3)[2] for d in (0., .02)]
    z = dict(rows=x, robust_feedback=f, robust_targets=y, terminal_trace=trace,
             stand=np.tile(jump.angles(ref["feet"][3], 3), 4),
             case=json.dumps(dict(reverse_stop=dict(mode="transfer", power=2., short_swing=True),
                                  reverse_turn=True)))
    diff = trace[1, 38]-trace[0, 38]
    monkeypatch.setattr(jump, "measure", lambda *_: dict(peak=k, loads=x[k-1:k+2, 13],
                        change=diff+.001, terms=[diff, 0., .001]))
    row = {"stop": {"release": 1}}
    data = jump.replay(z, row, ref)
    np.testing.assert_allclose(data["motion"], np.degrees([-.02, .01]))
    np.testing.assert_allclose(data["terms"][:2], np.degrees([0., diff]), atol=1.e-10)
    assert data["goal"] == pytest.approx(np.degrees(diff+.001))
    f[k, 15] = 15.
    with pytest.raises(ValueError, match="clock"):
        jump.replay(z, row, ref)
    f[k, 15] = 0.
    trace[1, 38] += .0001
    with pytest.raises(ValueError, match="unexplained"):
        jump.replay(z, row, ref)
