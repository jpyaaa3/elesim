"""Motor signs, timing and lasting contact in the paired 1231 readout."""
from copy import deepcopy

import numpy as np
import pytest

from workbench.tests.research.analysis.test_go2_gen2_deadline_receive_clock import (
    archive, refresh_motor, toe_z,
)


@pytest.fixture
def effect(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_receive_effect
    return go2_gen2_deadline_receive_effect


@pytest.mark.parametrize("leg", [2, 3])
def test_count_opposite_front_not_other_rear(effect, leg):
    load = np.zeros((24,4))
    load[:,5-leg] = 60.
    load[:5,leg] = 17.
    load[1:3,3-leg] = 22.
    load[5:,leg] = 5.
    ms,diag,last,share,state = effect.support(load,leg)
    assert (ms,diag,last,state) == (50,20,5.,"재이탈")
    assert share == pytest.approx(100.*(24*60+5*17+19*5)/load.sum())
    load[1:,leg] = 0.
    assert effect.support(load,leg)[-1] == "미확인"
    load[-2:,leg] = 8.
    assert effect.support(load,leg)[-1] == "유지"


@pytest.mark.parametrize("leg", [2, 3])
def test_receiver_terms_and_clock(effect, leg):
    z = archive(leg=leg)
    b = deepcopy(z)
    y = b["robust_targets"]
    b["cts_swing_base"] = y[:,26:38].copy()
    b["cts_swing_extra"] = np.zeros_like(b["cts_swing_base"])
    b["cts_swing_extra"][4:6,leg+8] = .009
    b["cts_swing_base"][6:8,leg+8] -= .004
    y[:,26:38] = b["cts_swing_base"] + b["cts_swing_extra"]
    y[6:8,14+leg+8] = .001
    x = b["rows"]
    x[6:,3] += .001
    x[6:,46:56:3] += .001
    x[7,28+leg] += .02
    x[7,46+3*leg] = x[7,3]+toe_z([0.,.75,-1.48],(-1)**leg)
    refresh_motor(b)
    u,h,_,_ = effect.response(z,b,4,leg)
    np.testing.assert_allclose(u[:,:-1].sum(1),u[:,-1],atol=1.e-10)
    assert u[0,0] > 0. and u[1,0] == pytest.approx(2*u[0,0])
    assert u[1,1] == 0. and u[2,1] < 0.
    assert u[2,2] == pytest.approx(-.25*u[2,1])
    assert u[2,3] == 0. and u[3,3] < 0.
    np.testing.assert_allclose(h[0],0.,atol=1.e-10)
    np.testing.assert_allclose(h[1],[1.,0.,0.],atol=1.e-10)
    assert h[2,2] < 0.
    b["cts_swing_base"][6,leg] += .005
    with pytest.raises(AssertionError):
        effect.response(z,b,4,leg)


def test_reject_partial_log_and_zero_reaction(effect):
    with pytest.raises(ValueError):
        effect.support(np.zeros((24,4)),2)
    with pytest.raises(ValueError):
        effect.components(archive(n=27),4,2,False)
