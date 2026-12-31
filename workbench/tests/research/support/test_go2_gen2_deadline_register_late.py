from datetime import timedelta

import pytest

from workbench.research.support import go2_gen2_deadline_register_late as late


@pytest.fixture
def ready(monkeypatch):
    monkeypatch.setattr(late, "now", lambda: late.fresh.LATEST - timedelta(minutes=4))
    monkeypatch.setattr(late.panels.fit, "checked", lambda *_: None)
    monkeypatch.setattr(late.fresh, "gate", lambda _: True)
    rows = {seed: dict(first="pass", rows=dict.fromkeys(range(16)), missing=[])
            for seed, _ in late.fresh.JOBS.values()}
    monkeypatch.setattr(late.report, "collect", lambda _: (None, None, rows))
    return rows


@pytest.mark.parametrize("message", ["hold: missing result or stopped", "reject: unknown",
                                     "hold: both candidate screens passed", "input checks passed"])
def test_no_fallback_from_incomplete_or_passed(message, tmp_path):
    assert not late.decision(tmp_path, message)


def test_verify_regression(tmp_path, ready, monkeypatch):
    with pytest.raises(ValueError, match="verdict"):
        late.decision(tmp_path, late.REGRESSION)
    monkeypatch.setattr(late.fresh, "gate", lambda _: False)
    assert late.decision(tmp_path, late.REGRESSION)
    with pytest.raises(ValueError, match="dispatched"):
        late.decision(tmp_path, late.REJECT + "10")


@pytest.mark.parametrize("suffix", ["10", "20"])
def test_need_both_verified_trajectory_and_failed_screen(tmp_path, ready, suffix):
    expected = late.REJECT + suffix
    row = ready[late.fresh.JOBS[suffix][0]]
    for status in ("pass", "hold"):
        row["first"] = status
        with pytest.raises(ValueError, match="unconfirmed"):
            late.decision(tmp_path, expected)
    row["first"] = "reject"
    assert late.decision(tmp_path, expected)
    row["rows"].pop(10)
    with pytest.raises(ValueError, match="partial"):
        late.decision(tmp_path, expected)


def test_second_rejection_requires_first_pass(tmp_path, ready):
    ready[226101]["first"] = "hold"
    ready[226102]["first"] = "reject"
    with pytest.raises(ValueError, match="ineligible"):
        late.decision(tmp_path, late.REJECT + "20")


@pytest.mark.parametrize("state", ["rejected", "expired", "stopped", "audit-error", "hold"])
def test_pair_on_single_gpu_no_retry(tmp_path, ready, state, monkeypatch):
    reg, proofs = [], []
    stage = tmp_path / "v2-frozen1186"
    log = tmp_path / "v2-review1182" / "follow.log"
    log.parent.mkdir()
    line = "hold: time or scheduler" if state == "hold" else late.REGRESSION
    log.write_text(late.now().isoformat() + " " + line + "\n")
    if state == "expired":
        monkeypatch.setattr(late, "now", lambda: late.fresh.LATEST)
    if state == "stopped":
        queue = tmp_path / "v2-deadline968"
        queue.mkdir()
        (queue / "STOP1").touch()
    monkeypatch.setattr(late.fresh, "gate", lambda _: False)
    plans = {suffix: (tmp_path / ("v2-control1186" + suffix),) for suffix in late.JOBS}
    monkeypatch.setattr(late.prior, "register", lambda queue, kit: reg.append(kit.name))

    def audit(base, name, output, limit):
        proofs.append(name)
        if state == "audit-error" and name.endswith("10"):
            raise ValueError(name)

    monkeypatch.setattr(late, "audit", audit)
    if state == "audit-error":
        with pytest.raises(ValueError, match="incomplete"):
            late.follow(stage, plans, tmp_path)
    else:
        late.follow(stage, plans, tmp_path)
    assert reg == proofs == (list(late.late.JOBS) if state in {"audit-error", "rejected"} else [])


def test_only_the_frozen_public_plan():
    assert late.INPUTS == late.late.FROZEN
    assert late.fresh.LATEST.isoformat() == "2026-12-30T16:40:39+09:00"
    assert late.panels.PANEL_SETS[late.late.STUDY] == ("m2impact-weak", "m2impact-new")
