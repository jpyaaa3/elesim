from pathlib import Path

import pytest


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(root/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_teacher_preflight
    return go2_gen2_deadline_teacher_preflight


def test_refuse_unscoped_and_duplicate_source(module,tmp_path):
    for bad in ("../source.py","/opt/go2/worker"):
        with pytest.raises(ValueError, match="path"):
            module._write(tmp_path, bad, b"")
    module._write(tmp_path,"one.py",b"source")
    with pytest.raises(FileExistsError):
        module._write(tmp_path,"one.py",b"altered")
    assert (tmp_path/"one.py").read_bytes() == b"source"


def test_isolated_restoration(module):
    base = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base.parents[1]/module.source.ARCHIVE).is_file():
        pytest.skip("requires 1206 public archive")
    info = module.preflight(base)
    assert info["training_only"] and info["input_only"] and not info["full_separation_proven"]
    assert not any(info[k] for k in ("executed_physics","train","promote","sealed"))
    assert info["student"] == module.binding.BINDING and info["plan"] == module.inputs.PLAN
    first, second = info["workers"].values()
    assert first["extensions"] == second["extensions"] and len(first["extensions"]) == 4
    assert first["matches"] == second["matches"] == 1060
    assert first["source"] != second["source"] and len(first["checks"]) == 8
    for a,b in zip(first["checks"],second["checks"],strict=True):
        assert a["case"] != b["case"] and (a["seed"],b["seed"]) == (226101,226102)
        assert all(a[k] == b[k] for k in ("arm","model","command","scene"))
