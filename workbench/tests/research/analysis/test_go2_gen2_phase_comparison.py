from copy import deepcopy

import pytest

from workbench.research.analysis import go2_gen2_phase_comparison as comparison
from workbench.tests.research.analysis.test_go2_gen2_phase_screen import panel, sign
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs


@pytest.fixture(scope="module")
def inputs():
    public = list(registered_inputs())
    src = {(c["seed"], c["key"]): c for c in public}
    dr = panel(src, controls=True)
    ref = {}
    for k, v in dr.items():
        v["stop"]["release"] = src[v["seed"], v["motion"]["key"]]["n"]
        sign(v)
        for role in ("off", "prev"):
            name = role+k[2:]
            label = name.split("-")[0]
            weights = comparison.controls.WEIGHTS[comparison.controls.ACTORS[label]]
            ref[name] = sign(dict(deepcopy(v), name=name, actor=label, weight=weights,
                                  sha256=comparison.digest(name)))
    return public, dr, ref


def test_control_loss_blocks_one_otherwise_eligible_seed(inputs):
    public, dr, ref = deepcopy(inputs)
    assert comparison.compare(public, dr, ref)["gate"]["practical_pass"]
    actor = next(iter(dr.values()))
    actor["walking"]["success"] = False
    sign(actor)
    r = comparison.compare(public, dr, ref)
    assert not r["gate"]["practical_pass"]
    assert r["gate"]["seeds"]["226101"]["lost"]["off"]
    assert not r["gate"]["seeds"]["226102"]["reject"]


def test_incomplete_delivery_is_not_a_recovery(inputs):
    public, dr, ref = deepcopy(inputs)
    actor = next(iter(ref.values()))
    actor["motion"]["motion_verified"] = False
    sign(actor)
    r = comparison.compare(public, dr, ref)
    assert not r["gate"]["practical_pass"] and actor["name"] in r["held"]
    assert "recovered" not in r["gate"]["seeds"]["226101"]


@pytest.mark.parametrize("field", ["initial", "command_hash", "environment_hash"])
def test_substituted_case_is_not_a_matched_control(inputs, field):
    public, dr, ref = deepcopy(inputs)
    actor = next(iter(ref.values()))
    actor["walking"][field] = "e"*64
    sign(actor)
    with pytest.raises(ValueError, match="unpaired"):
        comparison.compare(public, dr, ref)
