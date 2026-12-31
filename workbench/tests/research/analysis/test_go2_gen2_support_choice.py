import pytest

from workbench.research.analysis.go2_gen2_support_choice import choose


def panel():
    tags = ("basis238", "gap257", "reach259f", "toe259f", "level259f")
    records = {}
    for i in range(4):
        for key in "WQ WE SQ SE AQ AE DQ DE".split():
            name = f"{i}-{key}"
            records[name] = dict(scene=name, runs={
                t: dict(passed=key != "WE", delivered=True, fault="", final_hold=100)
                for t in tags})
    return dict(mode="both", analysis_only=True, training=False, promote=False,
                studies={t: dict(gpu="same") for t in tags}, records=records)


def test_rank_and_tie():
    data = panel()
    assert choose(data, "first248")["candidate"] == "reach259f"
    for tag in ("toe259f", "level259f"):
        data["records"]["1-WE"]["runs"][tag]["passed"] = True
    result = choose(data, "first248")
    assert result["candidate"] == "toe259f"
    assert result["metrics"]["toe259f"]["recovered"] == ["1-WE"]
    assert result["training"] is result["promote"] is False


@pytest.mark.parametrize("flag,value", [("fault", "body_envelope"), ("delivered", False)])
def test_recovery_cannot_hide_new_failures(flag, value):
    data = panel()
    data["records"]["1-WE"]["runs"]["level259f"]["passed"] = True
    data["records"]["2-WE"]["runs"]["level259f"][flag] = value
    assert choose(data, "first248")["candidate"] == "reach259f"


def test_no_candidate_if_all_lose_old_success():
    data = panel()
    data["records"]["1-WE"]["runs"]["basis238"]["passed"] = True
    assert choose(data, "first248")["candidate"] is None


@pytest.mark.parametrize("wrong", ["device", "missing", "hold", "training"])
def test_reject_incomplete_selection(wrong):
    data = panel()
    if wrong == "device":
        data["studies"]["toe259f"]["gpu"] = "changed"
    elif wrong == "missing":
        del data["records"]["1-WE"]
    elif wrong == "hold":
        data["records"]["0-WQ"]["runs"]["level259f"]["final_hold"] = 99
    else:
        data["training"] = True
    with pytest.raises(ValueError):
        choose(data, "first248")
