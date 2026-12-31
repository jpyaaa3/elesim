from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_release_window import adjust, release_window


@pytest.mark.parametrize("leg", [0, 1])
def test_short_toe_uses_one_ramp_for_turn_and_translation(leg):
    sample = SimpleNamespace(rpy=np.zeros((1, 3)), pos=np.zeros((1, 3)),
                             feet=np.zeros((1, 4, 3)), loads=np.array([[110., 65., 30., 40.]]))
    sample.feet[0, leg, 0] = .06
    sample.feet[0, leg ^ 1, 0] = .24
    brake = SimpleNamespace(swing_window=6, brake_lead=1, release_offset=0, power=4.5,
                            observe_release=lambda age, s: None)
    last = np.array([.8, 0., .8 * (1-2*leg)])
    assert release_window("departure", brake, sample, last) == leg
    outputs = []
    for age in range(25):
        brake.release_offset = min(6, age)
        outputs.append(adjust("departure", brake, sample, leg, age, last, np.zeros(3)))
    assert brake.departing == [leg, 3-leg]
    assert brake.brake_lead == 1
    assert np.allclose(outputs[:7], last)
    assert np.all(np.diff(np.array(outputs)[:, 0]) <= 0)
    assert np.allclose(outputs[-1], 0.)
    assert np.allclose(np.array(outputs)[:, 2], np.array(outputs)[:, 0]*(1-2*leg))
    sample.loads[0, 2] = 0.
    assert release_window("departure", brake, sample, last) is None


@pytest.mark.parametrize("reach,soft", [(.18, True), (.20, False)])
def test_arrival_only_evaluated_at_window_end(reach, soft):
    sample = SimpleNamespace(rpy=np.zeros((1, 3)), pos=np.zeros((1, 3)),
                             feet=np.zeros((1, 4, 3)), loads=np.array([[150., 0., 0., 60.]]))
    sample.feet[0, 1, 0] = reach
    brake = SimpleNamespace(swing_window=6, turn_pair=(0, -.8), soft_taper=True,
                            ref={"feet": np.full((4, 3), .193)}, ramp_factor=lambda age: 1.)
    last = np.array([.8, 0., -.8])
    assert release_window("arrival", brake, sample, last) == 1
    adjust("arrival", brake, sample, 1, 5, last, last)
    assert brake.soft_taper
    adjust("arrival", brake, sample, 1, 6, last, last)
    assert brake.soft_taper == soft


def test_release_overlay_does_not_shadow_roll_correction(monkeypatch):
    from workbench.research.support import go2_gen2_deadline_contact_probe as probe
    from workbench.research.support import go2_gen2_deadline_release_window as window
    import sys
    monkeypatch.setitem(sys.modules, "go2_gen2_deadline_release_window", window)
    monkeypatch.setattr(probe, "overlay", lambda *args: None)
    monkeypatch.setattr(window, "release_window", lambda *args: 1)
    monkeypatch.setattr(window, "adjust", lambda *args: np.ones(3))
    worker = b"""def run():
    roll_log=[]
    evidence = {}
    replay = False
    sensed = finish = entry = None
    last = actual = np.zeros(3)
    restart_mode = False
    for k in range(2):
            age = k
            if restart_mode:
                dispatch.append(k)
            adjust = np.zeros(12)
    if replay:
        evidence.update(replay.finish())
    return evidence
"""
    name = "go2_compound_trial.py"
    code = window.overlay({name: worker}, [], ("departure", {}))[name]
    scope = {"np": np}
    exec(code, scope)
    assert scope["run"]()["release_trace"].shape == (2, 9)
    with pytest.raises(ValueError, match="name conflict"):
        window.check_namespace("cts_release_probe = 0")
