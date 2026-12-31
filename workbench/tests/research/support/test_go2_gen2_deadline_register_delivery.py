import pytest

from workbench.research.support import go2_gen2_deadline_register_delivery as delivery


def review():
    result = {}
    for job, seed in delivery.fresh.pairs.JOBS.items():
        def row():
            return dict(vs_1175=dict(passed=[False, False], balance=[True, True], fault=["", ""]))
        records = {role: {k: row() for k in range(32)} for role in ("parent", "off")}
        records["parent"][0]["pending_position_ticks"] = [396]
        scores = {r: dict(pairs=32, new_faults=0, recovered=dict(passed=1),
                          lost=dict(passed=0, balance=0, stand=0, command=0)) for r in records}
        result[job] = dict(state="compared", seed=seed, name=job, study=delivery.fresh.pairs.STUDY,
                           promote=False, records=records, summary=scores, summary_1175=scores)
    return result


@pytest.mark.parametrize(("target", "ok"), [(None, False), (0, False), (1, True)])
def test_decisive_loss_must_be_on_independent_trial(target, ok):
    inputs = review()
    job = inputs[delivery.FIRST]
    if target is not None:
        job["records"]["parent"][target]["vs_1175"] = dict(
            passed=[True, False], balance=[True, False], fault=["", "body_envelope"])
    assert not delivery.independent_loss(inputs)
    job["summary_1175"]["parent"]["new_faults"] = 1
    assert delivery.independent_loss(inputs) is ok


def test_require_every_role_and_both_seeds():
    x = review()
    assert not delivery.independent_loss({delivery.FIRST: x[delivery.FIRST]})
    x[delivery.FIRST]["summary"]["parent"]["new_faults"] = 1
    x[delivery.FIRST]["records"]["off"].pop(5)
    with pytest.raises(ValueError, match="missing trial"):
        delivery.independent_loss(x)


@pytest.mark.parametrize("entry", ["v2-review1181/v2-control118110.json", "v2-control118620",
                                   "v2-deadline968/v2-control118210"])
def test_conflicting_admission_never_enqueues(tmp_path, entry, monkeypatch):
    (tmp_path / "v2-review1181").mkdir()
    path = tmp_path / "v2-review1181/v2-control118110.log"
    path.write_text("failed")
    monkeypatch.setattr(delivery, "ORIGINAL_ERROR", delivery.fit.pin(path))
    delivery.isolated(tmp_path)
    (tmp_path / entry).mkdir(parents=True)
    with pytest.raises(ValueError):
        delivery.isolated(tmp_path)


def test_recovered_audit_hold_does_not_trigger_ordinary_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(delivery, "confirmed_loss", lambda *_: False)
    monkeypatch.setattr(delivery.late, "rejection", lambda *_: pytest.fail("out-of-scope watcher"))
    assert delivery.late.follow(tmp_path / "stage", {}, tmp_path, delivery=True).startswith("hold:")
