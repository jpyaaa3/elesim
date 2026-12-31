import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_tutor_report as report


def test_interventions_count_overlaps_only_once():
    ticks = np.zeros((8, len(report.TICK_COLUMNS)), dtype=int)
    ticks[:,report.TICK_COLUMNS.index("recovery")] = [4,5,1,0,2,0,7,3]
    assert report.interventions(ticks) == dict(walking=[[1,3],[6,8]],stand=[[4,5],[6,8]],
                                              brake_step=[[0,2],[6,7]],any=[[0,3],[4,5],[6,8]])
    ticks[0,report.TICK_COLUMNS.index("recovery")] = 8
    with pytest.raises(ValueError):
        report.interventions(ticks)


def test_stop_measurement_and_censoring():
    rows = np.zeros((861,59))
    rows[:,0] = np.arange(len(rows))
    rows[:,10:14] = 20.
    rows[371,14] = .021
    rows[:,1] = np.minimum(rows[:,0],181.)*.008
    mid,last = report.releases(rows)
    assert mid["terminal_hold"] == 29 and last["terminal_hold"] == 300
    assert mid["velocity_before"] == pytest.approx([.8,0.,0.])
    assert mid["max_excursion_mm"] == pytest.approx(8.)
    partial,absent = report.releases(rows[:187])
    assert absent is None and partial["observed"] == 6
    assert partial["terminal_hold"] is partial["velocity_after"] is None
