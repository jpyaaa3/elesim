"""The public 96-row digest must keep missing trials separate from failures."""
import pytest

from workbench.research.analysis import go2_teacher96_table as report


def test_duplicate_rank_cannot_replace_an_entry():
    with pytest.raises(ValueError, match="duplicate"):
        report._index([{"rank": "4"}, {"rank": 4}], [4])


def test_trajectory_name_is_insufficient():
    source = dict(tick="47", event="restart", sha256="a" * 64)
    other = dict(tick=47, event="restart", source_sha256="b" * 64)
    with pytest.raises(ValueError, match="different original"):
        report._check_origin(other, source, "tick")


def test_not_run_has_no_inferred_result():
    assert set(report._branch(None).values()) == {None}
    branch = dict(status="compared", prefix_equal=True, replay_equal=True,
                  local_result="unresolved", passed=False, stand=True, recovery_ticks=0,
                  tracking=dict(max_error_pp=16.), roll_deg=1., pitch_deg=2.,
                  stops=[None], motor=dict(first=46))
    result = report._branch(branch)
    assert result.keys() == report._branch(None).keys()
    assert result["passed"] is False and result["stop_peak_mm"] is None
    with pytest.raises(ValueError, match="replay"):
        report._branch(dict(branch, replay_equal=False))


@pytest.mark.parametrize("live", [None, dict(begin=48, end_exclusive=62, tick=47,
    source_sha256="a" * 64, event="restart", status="compared", P={"passed": False})])
def test_missing_or_retimed_pilot_cannot_be_published(live):
    source = dict(rank="24", tick="47", local_begin="22", local_end_exclusive="95",
                  sha256="a" * 64, event="restart")
    record = dict(event_tick=47, source_sha256=source["sha256"], event=source["event"])
    baseline = dict(record, tick=47, archive=dict(passed=False))
    with pytest.raises(ValueError, match="assignment|preselected"):
        report._row(source, dict(record, collected="True"), dict(record, coverage="full", pilot="True"),
                    baseline, live)
