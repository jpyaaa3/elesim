"""Synthetic streams, independent of the public and development registrations."""
import pytest

from workbench.research.support.go2_gen2_surface_commands import STRATA, case_for
from workbench.research.support.go2_gen2_surface_development import drive
from workbench.research.support.go2_gen2_surface_plan import surface_for
from workbench.research.support.go2_gen2_surface_unloaded import COMMANDS, _record


def test_short_lateral_dwell_reaches_plane_before_reversal():
    args = dict(seed=42, split="dry", stratum="friction_reverse", index=1, key="AE")
    old = case_for(**args)
    assert old["switch"][0][0] == 80
    with pytest.raises(ValueError, match="misses"):
        _record(dict(old, name="dry", scene="dry", path="D2", arm_diagnostics=True))
    row = drive(**args)
    assert row["switch"] == [[128, old["switch"][0][1]]]
    assert row["n"] == old["n"]+48
    assert row["gen2_surface"] == surface_for(**args, first_ticks=128)
    assert row["gen2_surface"]["normal"] != old["gen2_surface"]["normal"]
    for side in ("before", "after"):
        assert row["gen2_surface"][side] == old["gen2_surface"][side]


@pytest.mark.parametrize("seed", [0, 1, 42, 68])
def test_nominal_schedule_preserves_assignment_and_phases(seed):
    for stratum in STRATA:
        for index in range(4):
            for key in COMMANDS:
                args = dict(seed=seed, split="dry", stratum=stratum, index=index, key=key)
                previous = case_for(**args)
                current = drive(**args)
                assert current["n"] % 48 == previous["n"] % 48
                if current != previous:
                    assert key[0] in "AD" and previous["switch"][0][0] == 80
                    assert previous["gen2_surface"]["before"] != previous["gen2_surface"]["after"]
                    assert current["n"]-current["switch"][0][0] == previous["n"]-80
