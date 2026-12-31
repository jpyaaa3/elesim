"""Prior-stage retention registration is independent of the incoming candidate."""
import pytest

from workbench.research.analysis import go2_gen2_stage_two_retention as keep


def success(error=1.):
    return dict(independent=True, solver_free=True, execution="finished", fault="",
                violations=[], release=420, ticks=640, passed=True, final_hold=130,
                stable_tick=91, confirmed_tick=95, roll=2., pitch=1., tracking_error=error,
                windows=[dict(command=[.8, 0., .8], mean_abs_yaw=.82, ratios=[100.+error])])


def stand():
    return dict(reserve_ticks=50, first_stand_error=None,
                worst_required=dict(slack=.7, tick=608))


def test_margin_uses_tightest_threshold_and_registered_profile():
    case = dict(n=420)
    score = success(9.)
    detail = stand()
    assert keep._margin(case, score, detail)["minimum"] == pytest.approx(.1)
    score["windows"][0].update(command=[.8, 0., 0.], mean_abs_yaw=.079)
    assert keep._margin(case, score, detail)["limiting"] == "yaw"
    score.update(final_hold=80, stable_tick=141, confirmed_tick=145)
    detail.update(reserve_ticks=0)
    assert keep._margin(case, score, detail)["limiting"] == "hold"
    case.update(dynamic=True)
    with pytest.raises(ValueError):
        keep._margin(case, score, detail)
    score.update(final_hold=180, ticks=720, stable_tick=121, confirmed_tick=125)
    detail.update(reserve_ticks=80, worst_required=dict(tick=707, slack=.001))
    assert keep._margin(case, score, detail)["limiting"] == "stand"


@pytest.mark.parametrize("problem", ["stand_error", "tracking", "no_window", "revoked", "hold"])
def test_invalid_prior_success(problem):
    score, detail = success(), stand()
    if problem == "stand_error":
        detail["first_stand_error"] = {"tick": 620}
    elif problem == "tracking":
        score["windows"][0]["ratios"] = [112.]
    elif problem == "no_window":
        score["windows"] = []
    elif problem == "revoked":
        score["violations"] = [[598, "stand_revoked"]]
    else:
        detail["reserve_ticks"] = 51
    with pytest.raises(ValueError):
        keep._margin(dict(n=420), score, detail)


def prior():
    rows, audit = [], {"splits": {}}

    def add(trial, name, direction, **extra):
        scores = {role: success() for role in keep.ROLES}
        detail = {str(s): stand() for s in keep.SEEDS}
        rows.append(keep.Previous(trial, dict(name=name, key=direction, n=420, **extra),
                                  scores, detail))
        return scores

    for d in keep.COMMANDS:
        for i in range(4):
            add("support16", f"d2-{d}-{i}", d)
    for name in keep.EXPOSED.values():
        add("history16", name, name.split("-")[1])
    add("arm16", "turn-AQ", "AQ")
    for split in "AB":
        panel = audit["splits"][split] = {}
        for seed in map(str, keep.SEEDS):
            recovered = ["B-WE-7"] if split == "B" else []
            panel[seed] = dict(total=64, passed=64, off=dict(lost=[], recovered=recovered),
                               base=dict(lost=[], recovered=recovered))
        for d in keep.COMMANDS:
            for i in range(8):
                name = f"{split}-{d}-{i}"
                scores = add("dev16"+split.lower()+str(i%4), name, d, split=split,
                             stratum="axis" if i < 4 else "switch")
                if i in (1, 2):
                    scores["dr226101"] = success(9.)
                if i in (2, 3):
                    scores["dr226102"] = success(8.)
                if name == "B-WE-7":
                    for role in ("base", "off226101", "off226102"):
                        scores[role]["passed"] = False
    return rows, audit


def test_union_preserves_both_seeds_and_recovers_outside_lowest_two():
    rows, audit = prior()
    selected = keep._select(rows, audit)
    assert selected == keep._select(list(reversed(rows)), audit)
    assert len(selected["cases"]) == len(selected["by_name"]) == 32 + 6 + 48 + 1
    assert len(selected["by_name"]["B-WE-7"]["reasons"]) == 4
    assert "turn-AQ" in selected["by_name"]
    for split in "AB":
        for d in keep.COMMANDS:
            for seed, picks in (("226101", [1, 2]), ("226102", [2, 3])):
                assert set(selected["directional"][split][seed][d]) == {
                    f"{split}-{d}-{i}" for i in picks}


@pytest.mark.parametrize("issue", ["base", "recovery", "control", "duplicate", "split", "history"])
def test_incomplete_history_cannot_select(issue):
    rows, audit = prior()
    if issue == "base":
        rows.pop(0)
    elif issue == "recovery":
        audit["splits"]["B"]["226101"]["base"]["recovered"] = []
    elif issue == "control":
        rows[-1].scores["dr226102"]["passed"] = False
        audit["splits"]["B"]["226102"]["passed"] = 63
    elif issue == "duplicate":
        rows.append(rows[0])
    elif issue == "split":
        rows.pop()
    else:
        rows.pop(32)
    with pytest.raises(ValueError):
        keep._select(rows, audit)


def test_role_receipt_and_plan_are_bound_to_prior_case():
    trial, key = "arm16", "turn-AQ"
    case = dict(name=key, key="AQ", n=420)
    weights = {t: keep.digest(t) for t in keep.ACTORS}
    files, roles, plans = {}, {}, []
    for role in keep.ROLES:
        name = role+"-"+key
        files[name+".npz"] = keep.digest(name)
        spec = dict(case, name=name, gen2_screen=role, gen2_terminal="angular135", tail=220)
        if role != "base":
            actor = "dr"+role[3:] if role.startswith("off") else role
            spec["robust"] = dict(mode="gen2", path="previous.npz", sha256=weights[actor])
            if role.startswith("off"):
                spec["ablate"] = "off"
        plans.append(spec)
        roles[role] = {key: dict(sha256=keep.digest(name), criteria_version=2, profile="flat",
                                 passed=True, reached=True, status="PASS", command_hash="command",
                                 environment_hash="environment", initial_hash="initial")}
    source = {"arm16/plans/public.json": [case], "arm16/plans/d2.json": plans,
              "arm16-credit-v2.json": dict(trial=trial, analysis_only=True, weights=weights,
                                          records={"turn": roles}),
              "jobs-arm16/optimized/work/trials/receipt.json": dict(files=files)}
    assert len(list(keep._load(source.__getitem__, trial, weights))) == 1
    roles["base"][key]["sha256"] = keep.digest("wrong")
    with pytest.raises(ValueError, match="receipt"):
        list(keep._load(source.__getitem__, trial, weights))
    roles["base"][key]["sha256"] = files["base-"+key+".npz"]
    plans[0]["tail"] = 300
    with pytest.raises(ValueError, match="plan"):
        list(keep._load(source.__getitem__, trial, weights))


def test_archive_pin_covers_margin_even_if_raw_receipts_unchanged(tmp_path, monkeypatch):
    recorded = {}

    def fingerprint(path):
        return recorded.setdefault(path, keep.digest(path.name))

    monkeypatch.setattr(keep, "fingerprint", fingerprint)
    with pytest.raises(ValueError, match="archive"):
        keep._inventory(tmp_path)
    assert len(recorded) == 53
    pins = {path.relative_to(tmp_path).as_posix(): pin for path, pin in recorded.items()}
    monkeypatch.setattr(keep, "ARCHIVE", keep.digest(pins))
    assert keep._inventory(tmp_path) == pins
    recorded[tmp_path/"dev16b3-stand-margin.json"] = keep.digest("different margin")
    with pytest.raises(ValueError, match="archive"):
        keep._inventory(tmp_path)
