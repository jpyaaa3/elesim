"""Checks for the public G-only path, independent of the D100 certificates."""
from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
import pytest

from workbench.research.experiments.go2_compound_domains import HOME
from workbench.research.experiments.go2_gen2_carry import commanded_path, common_plant, validate
from workbench.research.experiments.go2_gen2_grip_sweep import envelope, full_path
from workbench.research.support import go2_gen2_grip_sweep as grip_sweep
from workbench.research.support.go2_gen2_grip_sweep import COMMANDS, HALF, MASSES, STROKES, panels, sweep
from workbench.tests.research.support.go2_gen2_phase_fixture import CERTIFICATE, expected_live_certificate


@pytest.fixture(scope="module")
def data():
    # The G-only panels and phase790 used the same planning bundle. Check
    # today's certificate before replaying the original, fully pinned panels.
    assert grip_sweep.certify_arm() == expected_live_certificate()
    with patch.object(grip_sweep, "certify_arm", side_effect=lambda: deepcopy(CERTIFICATE)):
        return json.loads(json.dumps(panels(), allow_nan=False))


def test_foreign_arm_metadata_cannot_be_replayed(data):
    case = data[0][0]
    changed = dict(case["arm_certificate"], metadata_hash="f"*64)
    with pytest.raises(ValueError, match="unregistered public gripper sweep"):
        validate(dict(case, arm_certificate=changed))


def test_registered_out_and_back(data):
    assert len(data) == 2 and tuple(c["key"] for c in data[0]) == COMMANDS
    for light, heavy in zip(*data, strict=True):
        for k in ("key", "n", "gen2_surface", "gen2_probe"):
            assert light[k] == heavy[k]
        for c, kg in zip((light, heavy), MASSES, strict=True):
            assert c["gen2_carry"]["expected"]["payload"]["mass_kg"] == kg
            assert np.array_equal(validate(dict(c, boot=True)), HOME)
            path = commanded_path(c)
            assert len(path) == c["n"] + 481
            assert np.all(path[:181] == HOME) and np.all(path[181+2*HALF:] == HOME)
            assert np.array_equal(path[181:182+2*HALF], c["gen2_probe"]["q"])
            assert np.all(np.ptp(path, axis=0) > 0)
            assert c["gen2_probe"]["pilot_tickwise"]["accepted"] is True
            assert c["analysis_only"] and not c["promote"]


def test_reject_unregistered_path_or_actor(data):
    c = data[0][0]
    for changed in (dict(boot=False), dict(robust={}), dict(ablate="off"), dict(train_block=1),
                    dict(promote=True), dict(gen2_grip_sweep=False), dict(gen2_screen="base"),
                    dict(split="A"), dict(path="A"), dict(push={}), dict(n=c["n"]-1)):
        with pytest.raises(ValueError):
            validate(dict(c, **changed))
    d = deepcopy(c)
    d["gen2_probe"]["pilot_direct"]["reason"] = "unused critical corner or deadline"
    validate(d)
    d["gen2_probe"]["pilot_tickwise"]["accepted"] = False
    with pytest.raises(ValueError):
        validate(d)
    d = deepcopy(c)
    d["gen2_probe"]["pilot_direct"]["accepted"] = True
    with pytest.raises(ValueError):
        validate(d)
    d = deepcopy(c)
    d["gen2_carry"]["expected"]["mode"] = "H"
    with pytest.raises(ValueError):
        validate(d)
    d = deepcopy(c)
    d["gen2_probe"]["q"][11][2] += .01
    with pytest.raises(ValueError):
        commanded_path(d)
    with pytest.raises(ValueError):
        common_plant([c, data[1][0]])
    with pytest.raises(ValueError):
        common_plant([c, {}])


def test_disallow_incomplete_or_excessive_demand():
    for args in STROKES:
        q = sweep(HALF, *args)
        limits = envelope(q)
        assert np.all(np.asarray(limits["speed_fraction"]) <= .65)
        with pytest.raises(ValueError):
            full_path(q, len(q)-1)
    for args in ((210, 78, 76, 86, -86), (210, 0, 40, 45, -50),
                 (100, 48, 48, 40, -40), (310, 110, 75, 55, -55),
                 (210, 55, 60, -40, -40), (210, 78, 91, 40, -42)):
        with pytest.raises(ValueError):
            envelope(sweep(*args))
