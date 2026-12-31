"""Public rail comparison staging and frozen input checks. No physics."""
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def modules(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_rail_crossover as rail
    from workbench.research.support import go2_gen2_deadline_teacher_bench as bench
    return rail,bench


def test_rejects_unsigned_path_and_changed_model(modules,tmp_path):
    rail,bench=modules
    host=SimpleNamespace(ROOT=tmp_path/"teacher12361d2h")
    (host.ROOT/"plans").mkdir(parents=True)
    (host.ROOT/"plans/d2.json").write_text("[]")
    with pytest.raises(ValueError,match="different public rail"):
        bench._inputs(host,[])
    row=dict(key="WQ",gen2_carry=dict(expected=dict(model_sha256="one")))
    for donor in (row,dict(key="AQ",gen2_carry=dict(expected=dict(model_sha256="two")))):
        with pytest.raises(ValueError,match="different assembly"):
            rail.crossed(row,donor,"AE")


def test_pinned_public_crossover(modules):
    rail,bench=modules
    base=Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base/"v2-frozen1206/inputs.json").is_file():
        pytest.skip("requires archived public v10 inputs")
    staged=rail.prepare(base)
    assert set(staged)==set(bench.RAIL)
    for seed,unit in staged.items():
        assert rail.digest(unit["panel"])==bench.RAIL[seed]
        assert [r["key"] for r in unit["panel"]]==["WQ","WQ","AQ","AQ"]
        assert all(r["robust"]["sha256"]==bench.V10[seed] for r in unit["panel"])
