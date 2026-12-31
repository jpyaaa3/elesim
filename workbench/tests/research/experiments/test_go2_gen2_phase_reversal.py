from copy import deepcopy

import pytest

from workbench.research.experiments import go2_gen2_phase_reversal as flip
from workbench.research.experiments import go2_gen2_lateral_reversal as lateral
from workbench.research.experiments import go2_gen2_reversal_controls as controls
from workbench.tests.research.experiments.test_go2_gen2_phase_controls import public, paths
from workbench.tests.research.experiments.test_go2_gen2_phase_roles import inputs


def test_paired_reversals(inputs):
    rows, weights = inputs
    axes = {}
    for row in rows:
        row["gen2_probe"]["half_ticks"] = 212
        if "gen2_brake_sweep" in row:
            row["gen2_brake_sweep"]["last"] = row["n"] + 100
        flip.phase.ROWS[row["seed"], row["key"]] = flip.phase._digest(row)
    for batch in flip.BATCHES:
        panel = flip.expand(rows, weights, batch=batch)
        flip.check_panel(panel, batch=batch)
        subset = lateral.expand(rows, weights, batch=batch)
        lateral.check_panel(subset, batch=batch)
        assert subset == [r for r in panel if r["cmd"][1] * r["switch"][0][1][1] < 0]
        with pytest.raises(ValueError):
            lateral.check_panel(subset[::-1])
        with pytest.raises(ValueError):
            flip.check_panel(subset)
        for row in panel:
            tick, final = row["switch"][0]
            assert tick % 2 == 0 and tick < row["n"]
            changed = [i for i, v in enumerate(final) if v != row["cmd"][i]]
            assert len(changed) == 1 and row["cmd"][changed[0]] == -final[changed[0]]
            axes.setdefault(row["key"], set()).add(changed[0])
            assert "switch" not in flip.check_role(row, row["gen2_screen"])
        bad = deepcopy(panel)
        bad[0]["switch"][0][0] += 2
        with pytest.raises(ValueError):
            flip.check_panel(bad)
    assert len(axes) == 8 and all(2 in a and len(a) == 2 for a in axes.values())


@pytest.mark.parametrize("side", [-.35, .35])
def test_frame_persists_through_reversal_and_resets(side):
    state = None
    for y in (side, -side, -side, side):
        frame, state = lateral.continuous_frame(state, (0, y, .8), y < 0)
        assert frame == (side < 0)
    assert lateral.continuous_frame(state, (.8, 0, 0), False) == (False, None)


@pytest.mark.parametrize("batch", ["overlap", "control"])
def test_controls_share_registered_commands(public, paths, batch):
    panel = controls.expand(public, paths, batch=batch)
    controls.check_panel(panel, batch=batch)
    for row in panel:
        source = controls.check_role(row, row["gen2_screen"])
        assert flip.commands(source) == {k: row[k] for k in ("cmd", "switch")}
    panel[1]["cmd"][2] *= -1
    with pytest.raises(ValueError):
        controls.check_panel(panel)
