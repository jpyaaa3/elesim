from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from workbench.research.support.go2_gen2_deadline_settle_gap import SettleGap, settle


def sample(tick, gap=.001):
    feet = np.zeros((1, 4, 3))
    feet[0, 2, 2] = gap
    # Each hind leg carries independently for two samples.
    rear = [22., 0.] if tick % 4 < 2 else [0., 22.]
    return SimpleNamespace(loads=np.array([[72., 90., *rear]]), feet=feet)


def test_gap_preserves_direction_and_limits_at_measured_height():
    layer = SettleGap()
    raw = np.zeros((4,3))
    raw[0] = [.03, 0., -.04]
    for tick in range(60):
        result, evidence = layer.apply(tick, sample(tick), raw)
        if tick < 23:
            assert result is raw and evidence is None
        else:
            wanted = max(.003, .05 - .002 * (tick-22))
            np.testing.assert_allclose(evidence, [tick+1, .001, .05, wanted, tick-22])
            np.testing.assert_allclose(result, raw*(wanted/.05))
    result, evidence = layer.apply(61, sample(61), raw)
    assert result is raw and evidence is None


@pytest.mark.parametrize("mode", ["missing", "single", "loaded", "uneven", "fore", "small"])
def test_gap_does_not_replace_contact_or_geometric_guards(mode):
    layer = SettleGap()
    raw = np.full((4,3), .001 if mode == "small" else .03)
    for k in range(48):
        s = sample(k, gap=.01 if mode == "uneven" else .001)
        if mode == "missing":
            s.loads[0, 2] = 5.
        elif mode == "single":
            s.loads[0, 2:] = [22., 0.] if k % 2 else [0., 22.]
        elif mode == "loaded" and k < 3:
            s.loads.fill(25.)
        elif mode == "fore":
            s.loads[0, 0] = 0.
        out, log = layer.apply(k, s, raw)
        assert out is raw and log is None


def test_gap_only_changes_settle_correction(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3]/"research/experiments"))
    from go2_floor_return import FloorReturn
    brake = SimpleNamespace(done=[3,0,2,1], leg=None, phase="settle", hold=False, floor_return=FloorReturn())
    raw = np.full((4,3), -.02)
    for tick in range(24):
        brake.age = tick
        out = settle(brake, sample(tick), raw)
    assert not np.array_equal(out, raw)
    assert not brake.hold and brake.phase == "settle" and not brake.floor_return.rebound
    for name, value in (("phase", "transfer"), ("hold", True), ("done", [3,0,2]), ("leg", 1),
                        ("floor_return", SimpleNamespace(rebound=False))):
        b = SimpleNamespace(**(vars(brake) | {name: value}))
        assert settle(b, sample(24), raw) is raw
    brake.floor_return.rebound = True
    assert settle(brake, sample(24), raw) is raw
