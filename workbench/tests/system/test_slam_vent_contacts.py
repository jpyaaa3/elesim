import numpy as np
import pytest

from workbench.tests.system.slam_vent_contacts import classify, probes


def test_fixed_grid_and_independent_height_origins():
    p = probes()
    assert len(np.unique(p, axis=0)) == 107
    assert sum(p[:, 2] == 0.) == 104
    xyz = np.tile(p + [0., 0., .05], (75, 1, 1))
    contacts = np.ones(xyz.shape[:2], dtype=bool)
    contacts[:, 2] = False
    xyz[20, 3, 2] = .024
    xyz[-1, 4, 2] = .066
    xyz[-1, -2, 2] = .05
    result = classify(xyz, contacts)
    assert [i for i,r in enumerate(result) if not r["supported"]] == [2,3,4,105]
    assert result[-1]["final_height_m"] == pytest.approx(.05)
    assert result[2]["contact_ticks"] == 0


def test_no_missing_samples():
    xyz = np.zeros((75, len(probes()), 3))
    mask = np.ones(xyz.shape[:2], bool)
    with pytest.raises(ValueError):
        classify(xyz[1:], mask[1:])
    with pytest.raises(ValueError):
        classify(xyz, mask.astype(int))
    xyz[0, -1, 0] = np.nan
    with pytest.raises(ValueError):
        classify(xyz, mask)
