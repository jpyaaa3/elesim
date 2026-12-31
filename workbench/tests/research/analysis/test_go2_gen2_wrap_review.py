"""A next group requires paired, delivered physical inputs and a safe first group."""
import pytest

from workbench.research.analysis import go2_gen2_wrap_review as review
from workbench.tests.research.analysis.test_go2_gen2_brake_comparison import trial


@pytest.fixture
def halves(monkeypatch):
    public = []
    parts = []
    for group, names in review.roles.BATCHES.items():
        part = dict(batch=group, records={}, motions={}, public="p", profile={}, screen_bundle="b", gpu_uuid="g")
        for name in names:
            c = dict(name=name, key=name.rsplit("-", 1)[1], n=432, tail=300, dynamic=True,
                     scene=review.digest(name))
            public.append(c)
            monkeypatch.setitem(review.roles.ROWS, name, review.roles._digest(c))
            for actor in review.roles.WEIGHTS:
                k = actor+"-"+name
                part["motions"][k], part["records"][k] = trial(c, k)
        parts.append(part)
    return public, *parts


def test_wrap_has_no_promotion_without_controls(halves):
    public, a, b = halves
    assert review.assess(public, a)["next_step"] == "second_half"
    report = review.assess(public, a, b)
    assert report["next_step"] == "controls" and report["checked"] == 32
    assert not report["practical_pass"] and not report["promote"]


@pytest.mark.parametrize("field", ["screen_bundle", "profile", "gpu_uuid", "public", "batch"])
def test_mismatched_halves_are_rejected(halves, field):
    public, a, b = halves
    b[field] = "changed"
    with pytest.raises(ValueError):
        review.assess(public, a, b)


@pytest.mark.parametrize("fault,expected", [("", "HOLD"), ("unloaded_stand", "FAIL")])
def test_observed_protection_is_distinct_from_unconfirmed_exposure(halves, fault, expected):
    public, a, _ = halves
    k = "dr226101-"+public[0]["name"]
    a["motions"][k], a["records"][k] = trial(public[0], k, bounded=False, fault=fault)
    result = review.assess(public, a)
    assert result["status"] == expected and result["next_step"] != "second_half"


@pytest.mark.parametrize("change,expected", [("equal", "PASS"), ("lost", "FAIL"), ("missing", "HOLD")])
def test_no_credit_for_missing_controls_or_lost_success(halves, change, expected):
    from workbench.research.experiments.go2_gen2_wrap_controls import ACTORS

    public, a, b = halves
    refs = []
    for part in (a, b):
        group = dict(part, screen_bundle="with-v9", records={}, motions={})
        for c in public:
            if c["name"] in review.roles.BATCHES[group["batch"]]:
                for actor in ACTORS:
                    k = actor+"-"+c["name"]
                    group["motions"][k], group["records"][k] = trial(c, k)
        refs.append(group)
    if change == "lost":
        k = "dr226101-"+public[0]["name"]
        a["motions"][k], a["records"][k] = trial(public[0], k, tracking=True)
    if change == "missing":
        k = "off226102-"+public[0]["name"]
        refs[0]["motions"][k], refs[0]["records"][k] = trial(public[0], k, bounded=False)
    result = review.assess(public, a, b, references=refs)
    assert result["status"] == expected and result["checked"] == 96
    assert result["practical_pass"] is (expected == "PASS")
    if change == "missing":
        assert all("recovered" not in s for s in result["seeds"].values())
    with pytest.raises(ValueError):
        review.assess(public, a, b, references=refs[:1])
