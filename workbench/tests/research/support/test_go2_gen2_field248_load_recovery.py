"""Rebuild only the exposed static H batch, without the solver or A/B files."""
from hashlib import sha256

import pytest

from workbench.research.experiments import go2_gen2_hug
from workbench.research.experiments.go2_gen2_carry import common_plant
from workbench.research.support import go2_gen2_stage_two_development as dev
from workbench.research.support.go2_gen2_load_recovery import build
from workbench.tests.research.support.test_go2_gen2_load_recovery import _recorded_hold


def test_static_half_recreates_two_pinned_panels(monkeypatch):
    monkeypatch.setattr(go2_gen2_hug, "static_certificate", _recorded_hold)
    source = dev.materialize(dev.Batch("A", dev.SEEDS["A"], "load", 3))
    previous = dev._serialize(source)
    matched, adjacent = build(source, failed="A-load-WE-3")
    assert [sha256(dev._serialize(g)).hexdigest() for g in (matched, adjacent)] == [
        "50e06c66a5475d27acd2c71ee9b8bd239dceb256fd37e5980dfafdcdad0bb74c",
        "d19db59147d4c227c8400e11252bf98cef23125b471a073a9c2762ee71bfbc31",
    ]
    assert len(dev.inventory(matched + adjacent)) == 16
    assert (matched[1]["key"], matched[1]["n"], adjacent[1]["n"]) == ("WE", 474, 473)
    plant = common_plant(matched + adjacent)["expected"]
    assert plant["mode"] == "H" and plant["payload"]["mass_kg"] == .25
    assert previous == dev._serialize(source)
    for args in ({}, dict(failed="A-load-WQ-3"), dict(failed="A-load-WE-3", depth=2)):
        with pytest.raises(ValueError, match="field248"):
            build(source, **args)
    with pytest.raises(ValueError, match="previously exposed"):
        build(source, failed="A-load-WE-3", exposed={matched[0]["scene"]})
