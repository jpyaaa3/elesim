from pathlib import Path

import numpy as np
import pytest

from workbench.research.support import go2_gen2_deadline_phase_probe as probe


@pytest.mark.parametrize("mode", ["walk", "stop"])
def test_update_boundary(mode):
    key = "go2_robust_control.py"
    raw = (Path(probe.__file__).parent.parent/"experiments"/key).read_bytes()
    entries = [dict(scene=i, name=f"actor-{i}") for i in range(16)]
    config = mode, set(range(16))
    assert probe.overlay({key:raw}, entries, config)[key] != raw
    with pytest.raises(ValueError):
        probe.overlay({key:raw}, entries[:-1], config)
    z = dict(before_phase=np.ones((3,12)), robust_phase=np.array(["walk","decel","decel","hold","walk"]))
    z["robust_policy_raw"] = np.repeat((np.array([1,1,0,0,1]) == (mode=="walk"))[:,None],12,axis=1)
    probe.check_output(z, mode)
    z["robust_policy_raw"][1,0] ^= True
    with pytest.raises(ValueError):
        probe.check_output(z, mode)
