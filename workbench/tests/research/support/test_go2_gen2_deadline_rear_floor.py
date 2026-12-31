from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from workbench.research.support.go2_gen2_deadline_rear_floor import restore


def test_world_extension_before_swing_and_release():
    rot = Rotation.from_euler("xy", [.1, -.15])
    brake = SimpleNamespace(leg=2, step=4, swing_ticks=12, anchors=np.zeros((4,3)))
    sample = SimpleNamespace(rot=[rot], pos=np.zeros((1,3)), loads=np.zeros((1,4)))
    a = rot.apply(np.tile([.1,.05,.035], (4,1)))
    for i in range(10):
        now, nxt = a.copy(), a+.01
        restore(brake, sample, now, nxt)
        np.testing.assert_array_equal(now[:3], a[:3])
        np.testing.assert_allclose(rot.inv().apply(now[3]-a[3]), [0,0,-min(.003*(i+1),.02)], atol=1.e-12)
        np.testing.assert_allclose(nxt-now, .01)
    brake.step=12
    sample.loads[0,3] = 6.
    restore(brake, sample, a.copy(), a.copy())
    np.testing.assert_allclose(brake.rear_extension, [0,0,.003,.018])
    sample.pos[0,2] = -.034
    restore(brake, sample, a.copy(), a.copy())
    np.testing.assert_allclose(brake.rear_extension, [0,0,.001,.001])
    sample.pos[0,2] = -.04
    restore(brake, sample, a.copy(), a.copy())
    assert not brake.rear_extension.any()


def test_frozen_inherited_finish_is_explicitly_bound(monkeypatch):
    from pathlib import Path
    import pytest
    from workbench.research.support import go2_gen2_deadline_rear_floor as floor
    key = "go2_compound_trial.py"
    path = Path(floor.__file__).resolve().parents[1]/"experiments"/key
    # The frozen worker had a separate roll log before the current runner.
    raw = path.read_bytes()
    assert b"    roll_log=[]" not in raw
    files = {key:raw.replace(b"    replay = None", b"    roll_log=[]\n    replay = None")}
    rows = [{"scene":"flat"}]
    source = path.with_name("go2_compound_finish.py")
    config = {"flat"}, source
    with pytest.raises(ValueError, match="changed floor controller"):
        floor.overlay(files, rows, config)
    # Exercise the hook on the local interface without trusting it in the worker.
    monkeypatch.setattr(floor, "PHYSICAL_FINISH", floor.sha256(source.read_bytes()).hexdigest())
    result = floor.overlay(files, rows, config)
    assert b"restore(self, s, now, nxt)" in result["go2_compound_finish.py"]
    assert b"rear floor hook absent" in result[key]
    assert len(files) == 1
    with pytest.raises(ValueError):
        floor.overlay(result, rows, config)
    with pytest.raises(ValueError):
        floor.overlay(files, [dict(scene="flat",gen2_terrain=True)], config)
