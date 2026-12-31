import json
import pytest

from workbench.research.analysis import go2_gen2_stage_two_candidate as candidate
from workbench.research.analysis import go2_gen2_stage_two_admission as gate


def sample(name, passed=(16, 16), reserve=104):
    return dict(screen=name, eligible=True, promote=False,
                quality={str(s): dict(passed=n, minimum_hold=reserve, median_tracking=4.,
                                      median_unloaded=0, median_settle=139)
                         for s, n in zip(gate.SEEDS, passed, strict=True)})


def test_shortlist_is_seed_paired_and_lexicographic():
    good = sample("second")
    assert candidate.rank(good) < candidate.rank(sample("first", (15, 16), 152))
    assert candidate.rank(good) < candidate.rank(sample("first", reserve=103))
    good["quality"].pop("226102")
    with pytest.raises(ValueError):
        candidate.rank(good)
    with pytest.raises(ValueError):
        candidate.rank(dict(sample("blocked"), eligible=False))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_public_sequence_and_bundle(monkeypatch, tmp_path, count):
    checked = []
    monkeypatch.setattr(candidate, "checkpoints", lambda root: {})
    def packet(root, name, paths, identity):
        checked.append(name)
        return "bundle", name, {name: ("WQ", {})}
    monkeypatch.setattr(candidate, "_public", packet)
    monkeypatch.setattr(candidate, "_judge", lambda keys, rows: dict(stop=False, eligible_for_A=True))
    monkeypatch.setattr(candidate, "_quality", lambda rows: {})
    for keys in candidate.PANES:
        names = ["study"+key for key in keys]
        (tmp_path/(names[-1]+"-decision.json")).write_text(json.dumps(dict(
            inputs={name:name for name in names}, weights={}, stop=False, eligible_for_A=True)))
    result = candidate.evaluate(tmp_path, "study", gate.GPU, "0"*64, count=count)
    assert result["eligible"] == (count == 3)
    assert result["screen_bundle"] == "bundle"
    assert checked == ["study"+key for pane in candidate.PANES[:count] for key in pane]
    assert not result["promote"]
    monkeypatch.setattr(candidate, "_public",
                        lambda r,n,*args: (n, n, {n: ("WQ", {})}))
    with pytest.raises(ValueError, match="drift"):
        candidate.evaluate(tmp_path, "study", gate.GPU, "0"*64)


def test_early_rejection_blocks_unseen_screen(monkeypatch, tmp_path):
    monkeypatch.setattr(candidate, "checkpoints", lambda root: {})
    monkeypatch.setattr(candidate, "_public", lambda r,n,*args: ("bundle", n, {n: ("WQ", {})}))
    monkeypatch.setattr(candidate, "_judge", lambda keys, rows: dict(stop=True))
    path = tmp_path/"testlowh-decision.json"
    path.write_text(json.dumps(dict(inputs=dict(testlowg="testlowg", testlowh="testlowh"),
                                    weights={}, stop=True)))
    info = candidate.evaluate(tmp_path, "test", gate.GPU, "0"*64)
    assert not info["eligible"] and info["rejected"] == "testlowh"
    path.write_text("{}")
    with pytest.raises(ValueError, match="different recorded decision"):
        candidate.evaluate(tmp_path, "test", gate.GPU, "0"*64)


def test_screen_does_not_admit_static_or_partial_evidence(tmp_path):
    path = tmp_path / "somearm-decision.json"
    path.write_text(json.dumps(dict(promote=False, weights={}, inputs={"somegrip":"x"})))
    approval = dict(screen="somearm", promote=False, eligible=True, weights={},
                    screen_sha256=gate.fingerprint(path), screen_bundle="a"*64)
    with pytest.raises(ValueError, match="complete physical screen"):
        gate._screen(tmp_path, approval, set())
