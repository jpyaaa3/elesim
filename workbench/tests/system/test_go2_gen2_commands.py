"""Public Gen2 Pilot/Sim comparison using both role source roots."""
import pytest

from workbench.research.analysis import go2_gen2_commands as commands


@pytest.fixture(scope="module")
def traces():
    result = {}
    for row in commands.records():
        assert row["scope"] == "host_mailbox_only"
        result.setdefault(row["scenario"], []).append(row)
    return result


def test_release_and_expiry_are_distinct(traces):
    assert [r["gait"] for r in traces["release"]] == ["forward", "forward", "brake", "brake", None]
    for key in ("W", "WQ"):
        start, slider, before, expired = traces["expiry-" + key]
        assert slider["payload"]["source"] == "slider"
        assert start["velocity"] == before["velocity"] != expired["velocity"]
        assert (before["clock_ms"], expired["clock_ms"]) == (499, 500)
        assert expired["velocity"] == [0, 0, 0] and expired["gait"] is None
        assert expired["payload"] is None


def test_compound_transition_preserves_velocity_during_brake_request(traces):
    direct = traces["expiry-WQ"][0]
    after_forward = traces["rapid"][1]
    assert direct["payload"] == after_forward["payload"]
    assert direct["gait"] is None
    assert after_forward["segment"] == "teleop-brake"
    assert after_forward["velocity"] == [.8, 0., .8]
    assert traces["rapid"][-1]["gait"] == "right"


def test_arm_updates_do_not_change_go2_commands(traces):
    for arm, fixed in zip(traces["wasd-slider"][1::2], traces["wasd"], strict=True):
        assert arm["payload"]["source"] == "slider"
        for key in ("gait_sequence", "gait", "segment", "velocity"):
            assert arm[key] == fixed[key]


def test_pivot_shift_and_automatic_are_disjoint(traces):
    assert [r["gait"] for r in traces["pivot"]] == ["ccw", "cw"]
    for key in "WASD":
        start, expired = traces["Ctrl+" + key]
        assert start["payload"]["source"].startswith("teleop-shift_")
        assert start["velocity"] == expired["velocity"] == [0, 0, 0]
        assert start["segment"] and expired["segment"] is None
    assert all(r["payload"]["source"] == "target" for r in traces["automatic"])


def test_missing_delivery_is_rejected(monkeypatch):
    monkeypatch.setattr(commands.ControlClient, "send_go2_velocity", lambda *a, **kw: None)
    with pytest.raises(ValueError, match="release"):
        list(commands.records())
