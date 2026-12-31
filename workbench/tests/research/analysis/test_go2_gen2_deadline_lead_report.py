"""The same-clock displacement must not inherit the second controller's touchdown delay."""
import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_lead_report as report


def test_contact_clock_and_projection(monkeypatch):
    rows = np.zeros((40,59))
    rows[:,6] = 90.
    rows[8,2] = 1.
    rows[12,48] = 1.03
    rows[13,48] = 1.08
    rows[11:,11] = 20.
    events = [(30,"FR",(2.,100.,0.,20.,0.,-2.,-2.))]
    monkeypatch.setattr(report.moment,"episode", lambda *_:(events,(1.,-5.)))
    value = report.sample({"rows":rows},8,10,1,12)
    assert value["at_ref_mm"] == pytest.approx(30.)
    assert value["first"][0] == 30
    assert value["margin_mm"] == -5.
    assert report.sample({"rows":rows},8,10,1,None)["at_ref_mm"] is None
    events.clear()
    with pytest.raises(ValueError, match="misaligned"):
        report.sample({"rows":rows},8,10,1,12)


def test_no_contacts_stays_unobserved(monkeypatch):
    monkeypatch.setattr(report.moment,"episode",lambda *_:([],(np.nan,np.nan)))
    r = report.sample({"rows":np.zeros((35,59))},5,6,0,None)
    assert r["first"] is r["at_ref_mm"] is None
    assert not np.isfinite(r["margin_mm"])


def record(degrees):
    return dict(first_violation={"reason":"tilt", "excess_deg":degrees},passed=False)


def test_original_tilt_misses_remain_in_the_denominator():
    rows = [dict(original=record(.4),pulse=dict(passed=True,first_violation=None)),
            dict(original=record(.2),pulse=record(.25)),
            dict(original=dict(passed=True,first_violation=None),pulse=record(.9))]
    assert report.excess(rows,"pulse") == "0.12500"
    assert "|1/16|1|1|0|0|" in report.summarize(
        [dict(original=dict(fault="",balance=True,stand=True,command=True,**r["original"]),
              pulse=dict(fault="",balance=True,stand=True,command=True,**r["pulse"])) for r in rows],
        226101,"pulse","앞")
    rows[0]["pulse"] = dict(passed=False,first_violation={"reason":"tracking"})
    assert report.excess(rows,"pulse") == "비교 불가"
