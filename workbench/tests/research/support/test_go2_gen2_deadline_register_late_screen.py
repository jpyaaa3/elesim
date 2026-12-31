"""The never-run draw can start once, after both paired checks are complete."""
import pytest

from workbench.research.support import go2_gen2_deadline_register_late_screen as screen


def paired():
    return {job: dict(name=job, study=screen.late.STUDY, state="compared", promote=False, seed=seed,
                      summary={role: dict(pairs=32, new_faults=0, changed=1,
                                          lost=dict.fromkeys(("passed", "balance", "stand", "command"), 0),
                                          recovered={"passed": 1}) for role in ("parent", "off")})
            for job, seed in screen.late.JOBS.items()}


@pytest.mark.parametrize("job", screen.late.JOBS)
def test_gain_and_real_output_required_per_seed(job):
    data = paired()
    assert screen.eligible(data)
    assert not screen.eligible({job: data[job]})
    data[job]["summary"]["parent"]["changed"] = 0
    assert not screen.eligible(data)
    data = paired()
    data[job]["summary"]["parent"]["recovered"]["passed"] = 0
    assert not screen.eligible(data)


@pytest.mark.parametrize("kind", ["passed", "balance", "stand", "command", "fault"])
@pytest.mark.parametrize("role", ["parent", "off"])
def test_no_regression_can_be_offset_by_summed_gains(kind, role):
    data = paired()
    target = data["v2-control118620"]["summary"][role]
    if kind == "fault":
        target["new_faults"] = 1
    else:
        target["lost"][kind] = 1
    assert not screen.eligible(data)


@pytest.mark.parametrize("trace", ["base/v2-control118210", "base/v2-deadline968/v2-control118220",
                                   "go2-gen2-v2-field413/jobs-control118210b1",
                                   "go2-gen2-v2-field413/control118220b0"])
def test_never_use_an_exposed_draw(tmp_path, trace, monkeypatch):
    monkeypatch.setattr(screen.panels.fit, "checked", lambda *args: None)
    screen.no_prior_draw(tmp_path / "base")
    (tmp_path / trace).mkdir(parents=True)
    with pytest.raises(ValueError, match="exposed"):
        screen.no_prior_draw(tmp_path / "base")


@pytest.mark.parametrize(("verdict", "status", "n"), [
    ("stop", "pass", 0), ("hold", "pass", 0), ("pass", "reject", 1),
    ("pass", "hold", 1), ("pass", "pass", 2)])
def test_fail_fast_without_spending_the_second_seed(tmp_path, verdict, status, n, monkeypatch):
    monkeypatch.setattr(screen, "now", lambda: screen.fresh.LATEST)
    monkeypatch.setattr(screen, "gate", lambda *_: verdict)
    monkeypatch.setattr(screen.panels.fit, "checked", lambda *_: None)
    monkeypatch.setattr(screen.fresh, "wait_for", lambda *_: True)
    launched = []
    monkeypatch.setattr(screen.prior, "register", lambda q, path: launched.append(path.name))
    results = {seed: dict(first=status, rows=[None]*16, missing=[]) for seed, _ in screen.JOBS.values()}
    monkeypatch.setattr(screen.report, "collect", lambda *_, **kw: (None, None, results))
    monkeypatch.setattr(screen.report, "report", lambda *_, **kw: "report")
    plans = {k: (tmp_path / ("v2-control1189"+k),) for k in screen.JOBS}
    screen.follow(tmp_path/"stage", plans, tmp_path)
    assert launched == ["v2-control118910", "v2-control118920"][:n]


def test_limited_time_credit_and_frozen_code():
    assert screen.LIMIT.isoformat() == "2026-12-30T18:14:27+09:00"
    assert screen.panels.FRESH_CODES[screen.STUDY] == screen.report.LATE_CODE
