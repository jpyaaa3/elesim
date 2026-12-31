import pytest

from workbench.research.analysis.go2_gen2_brake_screen import COMMANDS, SEEDS, digest, screen, verdict
from workbench.tests.research.analysis.test_go2_gen2_brake_probe import pair


def rows(halves=2, controls=False):
    panel = [dict(name=str(i), key=key, scene=digest(i), n=398+i)
             for i, key in enumerate(list(COMMANDS)*2)]
    out = {}
    for c in panel[:8*halves]:
        for seed in SEEDS:
            for role in (("dr", "prev", "off") if controls else ("dr",)):
                name = f"{role}{seed}-{c['name']}"
                out[name] = dict(stable=True, stopped=True, precise=False, success=True,
                                 sha256=digest(name), public_sha256=digest(c),
                                 identity=["start", "command", "physics", c["n"]])
    return panel, out


@pytest.mark.parametrize("issue,stable", [("tilt", False), ("writer", False), ("tracking", True),
                                           ("yaw_leak", True), ("support_loss", False)])
def test_only_tracking_can_consume_one_miss(issue, stable):
    raw, stop = pair()
    raw["violations"].append((101, issue))
    stop["functional"]["margin"] = 3
    result = verdict(raw, stop, True)
    assert result["stable"] == stable and result["stopped"] and not result["success"]
    assert not verdict(raw, stop, False)["stable"]


def test_shortlist_needs_paired_controls_and_never_promotes():
    for n, controls, next_step in ((1, False, "second_half"), (2, False, "controls"),
                                    (2, True, "compare_candidates")):
        panel, trials = rows(n, controls)
        result = screen(panel, trials, halves=n, controls=controls)
        assert result["next_step"] == next_step and not result["promote"]
        assert result["practical_pass"] == controls
        assert result["unexecuted_per_seed"] == 16-n*8


@pytest.mark.parametrize("failure", ["stable", "stopped", "two"])
def test_stop_as_soon_as_candidate_has_no_chance(failure):
    panel, trials = rows(1)
    trials["dr226101-1"]["success"] = False
    assert screen(panel, trials, halves=1)["next_step"] == "second_half"
    if failure == "two":
        trials["dr226101-4"]["success"] = False
    else:
        trials["dr226101-1"][failure] = False
    assert screen(panel, trials, halves=1)["next_step"] == "stop"


def test_loss_against_either_control_rejects_exactly_one_missing_case():
    panel, trials = rows(2, True)
    for tag in ("dr", "off", "prev"):
        trials[tag+"226102-5"]["success"] = False
    assert screen(panel, trials, halves=2, controls=True)["practical_pass"]
    trials["prev226102-5"]["success"] = True
    summary = screen(panel, trials, halves=2, controls=True)
    assert not summary["practical_pass"] and summary["seeds"]["226102"]["lost"]["prev"] == ["5"]


@pytest.mark.parametrize("bad", ["sha256", "public_sha256", "identity", "missing"])
def test_unpaired_inputs_never_count(bad):
    panel, trials = rows(2)
    if bad == "missing":
        del trials["dr226102-1"]
    else:
        trials["dr226102-1"][bad] = trials["dr226101-0"][bad]
    with pytest.raises(ValueError):
        screen(panel, trials, halves=2)
