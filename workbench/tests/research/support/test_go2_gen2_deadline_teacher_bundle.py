"""Check both 1234 input trees without invoking an engine or a solver."""
from hashlib import sha256
import json
from pathlib import Path

import pytest


PINS = {
    226101: "55d6499a6de3b393315d29f061bc964d1f66788c1541f8a5d17cedf0872b941e",
    226102: "fd78c509dc0bb3f218706bf2d540dde872427c2f65a0af959285942db1380db8",
}


@pytest.fixture
def bundle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_teacher_bundle
    return go2_gen2_deadline_teacher_bundle


def test_invalid_seed_and_untrusted_receipt_rejected_first(bundle, tmp_path):
    for bad in (226103, "226102", 226101., None):
        with pytest.raises(ValueError, match="unknown 1234"):
            bundle.prepare(tmp_path, bad)
    path = tmp_path/"v2-review1233/teacher-input.json"
    path.parent.mkdir()
    path.write_text("{}")
    with pytest.raises(ValueError, match="changed input"):
        bundle.prepare(tmp_path, 226101)
    assert [*tmp_path.iterdir()] == [path.parent]


@pytest.mark.parametrize("seed", PINS)
def test_public_1233_input_identity_and_1234_packaging(bundle, seed):
    b = bundle
    base = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base/"v2-review1233/teacher-input.json").is_file() or not (base.parents[1]/b.pre.source.ARCHIVE).is_file():
        pytest.skip("archived public teacher preflight unavailable")
    files, meta = b.prepare(base, seed)
    assert meta["sha256"] == PINS[seed] == b.digest({k:v for k,v in meta.items() if k != "sha256"})
    assert meta["seed"] == seed and meta["input_only"] and not meta["promote"]
    assert len(files) == 1077 and meta["files"] == {k:sha256(v).hexdigest() for k,v in files.items()}
    assert len([k for k in files if k.startswith("common/")]) == 1062
    assert {k for k in files if k.startswith("extra/")} == {"extra/"+k for k in b.pre.EXTRA}
    assert {k for k in files if k.startswith("d2/")} == {"d2/"+b.PHASE}
    assert {k for k in files if k.startswith("plans/")} == {
        *(f"plans/a{letter}{i}.json" for i in range(4) for letter in "gh"),
        "plans/d2g.json", "plans/d2h.json"}
    assert all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in files)
    assert meta["files"]["d2/"+b.PHASE] == meta["phase_sha256"]
    assert meta["files"]["common/"+b.pre.source.PHASE] != meta["phase_sha256"]
    assert meta["actor"] == sha256((base/meta["checkpoint"]).read_bytes()).hexdigest()
    assert str(b.pre.binding.MOUNT/meta["checkpoint"]) == meta["mount"]
    assert len(meta["scenes"]) == 8
    for scene, pair in meta["scenes"].items():
        plan = json.loads(files[pair["a_plan"]])
        batch = json.loads(files[pair["d2_plan"]])
        assert len(batch) == 4
        entry = batch[pair["index"]]
        assert set(plan) == {"seed", "row", "check", "manifest"}
        assert plan["seed"] == seed and plan["check"]["scene"] == entry["scene"] == scene
        assert plan["check"]["name"] == pair["a"] and entry["name"] == pair["d2"]
        assert entry["robust"]["path"] == meta["mount"] and "robust" not in plan["row"]
        assert all(plan["check"][k] == pair[k] for k in ("case", "arm", "command", "model"))
        assert plan["manifest"]["sha256"] == meta["plan"] == b.pre.inputs.PLAN
    for key in ("case", "command", "arm", "model", "scene", "name"):
        with pytest.raises(ValueError, match="different A/D2"):
            b._verify_pair(plan["row"], plan["manifest"], seed, entry,
                           plan["check"] | {key:"changed"})
    with pytest.raises(ValueError, match="different A/D2"):
        b._verify_pair(plan["row"], plan["manifest"], seed, entry | {"n":559}, plan["check"])
