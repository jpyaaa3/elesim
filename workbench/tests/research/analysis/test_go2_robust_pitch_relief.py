"""Offline signed shear geometry and temporal eligibility."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.analysis import go2_robust_pitch_relief as probe
from workbench.research.experiments import go2_robust_context as context
from workbench.research.experiments.go2_robust_pitch_relief import PitchRelief
from workbench.tests.research.experiments.test_go2_robust_control import sample


def run(folder, sign=1, yaw=-1, *, repeated=False, drop=False, pitch=.11, rate=.6):
    path = folder/f"p{sign}-{yaw}.npz"
    sha = context.save(path, np.zeros(context.SHAPE), np.zeros(context.SHAPE))
    spec = dict(mode="context", path=str(path), sha256=sha)
    s = sample()
    s.loads[0, 2:] = 0.
    s.rpy[0] = [.04*yaw, pitch, 2.98*yaw]
    s.rot = Rotation.from_euler("xyz", s.rpy).inv()
    s.omega[0,1] = rate
    worker = PitchRelief(spec, s.feet[0], intervention=None, sign=sign)
    for k, phase in enumerate(["walk", "walk", "decel", "decel", "transfer", "place_RR"]):
        command = np.array([.8, 0., .8*yaw]) if k < 2 else np.zeros(3)
        if drop and k == 3:
            s.loads[0, 1] = 12.
        worker.actor.observe(k, max(0, k-2+int(repeated and k == 2)), np.zeros(12), np.zeros(12))
        worker.target(k, s, command, np.zeros(12), k >= 4, phase)
    return worker.export()


def test_opposite_and_restored(tmp_path):
    x, y, z = [run(tmp_path, sign) for sign in (1, -1, 0)]
    assert probe.verify(x, 1)["ticks"] == probe.verify(y, -1)["ticks"] == [3]
    assert probe.verify(z, 0)["ticks"] == []
    np.testing.assert_array_equal(x["pitch_relief_log"], -y["pitch_relief_log"])
    assert not x["pitch_relief_log"][3, 12:].reshape(3, 4)[:, 2:].any()


def test_reflection(tmp_path):
    x, y = [run(tmp_path, yaw=yaw) for yaw in (-1, 1)]
    for z in x,y:
        assert probe.verify(z, 1)["ticks"] == [3]
    a,b = [z["pitch_relief_log"][3, 12:].reshape(3, 4) for z in (x,y)]
    np.testing.assert_allclose(a, b[:, [1,0,3,2]] * np.array([[-1],[1],[1]]), atol=1e-12)


@pytest.mark.parametrize("kw", [dict(repeated=True),dict(drop=True),dict(pitch=.04),dict(rate=.20)])
def test_veto(tmp_path,kw):
    assert not probe.verify(run(tmp_path, **kw), 1)["ticks"]


def test_wrong_direction_and_missing_input(tmp_path):
    x = run(tmp_path)
    with pytest.raises(AssertionError):
        probe.verify(x, -1)
    x["pitch_relief_log"][3,12:] = 0.
    with pytest.raises(AssertionError):
        probe.verify(x, 1)


def test_capture():
    r = np.zeros((100,59))
    r[:,3] = .30
    r[:,10:14] = 20.
    r[3:12,12:14] = 0.
    r[29:51,1] = .05
    z = probe.capture(dict(rows=r, landing_log=[]), 0)
    assert z["rear_unloaded32"] == 9 and z["peak_forward_mm"] == 50.
