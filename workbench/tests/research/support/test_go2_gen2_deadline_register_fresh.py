"""Public 1182 must not silently expand a failed candidate or open a private trial."""
from datetime import datetime, timedelta

import pytest

from workbench.research.support import go2_gen2_deadline_register_fresh as register
from workbench.research.analysis import go2_gen2_deadline_fresh_report as report


def good():
    def summary():
        return {role: dict(pairs=32, new_faults=0, recovered={"passed": 1},
                           lost=dict(passed=0, balance=0, stand=0, command=0)) for role in ("parent","off")}
    return {name: dict(name=name, seed=seed, study=register.pairs.STUDY, state="compared",
                       promote=False, summary=summary(), summary_1175=summary())
            for name, seed in register.pairs.JOBS.items()}


@pytest.mark.parametrize("baseline", ["summary", "summary_1175"])
@pytest.mark.parametrize("role", ["parent", "off"])
@pytest.mark.parametrize("flag", ["passed", "balance", "stand", "command", "new_faults", "pairs"])
def test_loss_blocks_expansion(baseline, role, flag):
    data = good()
    assert register.eligible(data)
    row = data["v2-control118120"][baseline][role]
    if flag in row:
        row[flag] = 1
    else:
        row["lost"][flag] = 1
    assert not register.eligible(data)


def test_require_both_recovered():
    data = good()
    data["v2-control118110"]["summary"]["parent"]["recovered"]["passed"] = 0
    assert not register.eligible(data)
    del data["v2-control118120"]
    assert not register.eligible(data)


def test_stop_or_insufficient_budget(tmp_path):
    path = tmp_path / "exists"
    path.touch()
    now = datetime.now(register.KST)
    assert not register.wait_for(tmp_path, path, now, [])
    (tmp_path / "STOP1").touch()
    assert not register.wait_for(tmp_path, path, now + timedelta(seconds=5), [])
    assert register.LATEST.isoformat() == "2026-12-30T16:40:39+09:00"


@pytest.mark.parametrize(("eligible", "first", "expected"), [
    (False, "pass", []), (True, "reject", ["10"]), (True, "hold", ["10"]),
    (True, "pass", ["10", "20"])])
def test_follow_uses_second_seed_only_after_verified_first(monkeypatch, tmp_path, eligible, first, expected):
    launched = []
    requests = {suffix: (tmp_path / ("v2-control1182" + suffix),) for suffix in ("10", "20")}
    monkeypatch.setattr(register, "LATEST", datetime.now(register.KST) + timedelta(hours=1))
    monkeypatch.setattr(register, "gate", lambda base: eligible)
    monkeypatch.setattr(register, "wait_for", lambda *args: True)
    monkeypatch.setattr(register.panels.fit, "checked", lambda *args: None)
    monkeypatch.setattr(register.prior, "register", lambda queue, kit: launched.append(kit.name[-2:]))
    monkeypatch.setattr(report, "collect", lambda _: (None, None, {226101: dict(first=first),
                                                            226102: dict(first="pass")}))
    monkeypatch.setattr(report, "report", lambda _: "checked")
    result = register.follow(tmp_path / "v2-frozen1182", requests, tmp_path)
    assert launched == expected
    assert "promote" not in result
