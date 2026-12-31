import numpy as np
import pytest

from workbench.research.analysis.go2_gen2_placement_trace import front_reach, placements


def test_request_is_not_a_force_edge():
    rows = np.zeros((9, 59))
    rows[:, 0] = np.arange(9)
    rows[:, 10:14] = 20.
    stages = np.array(["cts", "zero", "place_RR", "place_RR", "transfer", "place_RL",
                       "place_RL", "place_FR", "place_FL"])
    rows[2, 12] = 7.
    rows[3:6, 12:14] = 5.
    a, b, c = placements(rows, stages, 1)
    assert (a["foot"], a["opposite"], a["opposite_N"]) == ("RR", "RL", 7.)
    assert a["request_ms"] == a["first_weak_ms"] == 10
    assert a["rear_gap"] == {"longest_ms": 30, "total_ms": 30}
    assert b["first_weak_ms"] == 0 and b["rear_gap"]["total_ms"] == 0
    assert c["first_weak_ms"] is None and c["observed_ms"] == 10
    stages[2] = "place_XX"
    with pytest.raises(ValueError, match="unknown placement"):
        placements(rows, stages, 1)


def test_touchdown_requires_reload_and_never_counts_the_next_step():
    rows = np.zeros((12, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 10:14] = 20.
    rows[2:4, 13] = 0.
    rows[3:5, 55] = [.028, .021]
    rows[4:7, 13] = [130., 5., 31.]
    rows[7, 13] = 300.
    stages = np.array(["cts", "zero"]+["place_RR"]*4+["place_FL"]*6)
    rr, fl = placements(rows, stages, 1)
    assert rr["touchdown"] == dict(ms=20, peak_N=130., samples=3, lost_again=True,
                                    approach_mps=pytest.approx(-.7))
    assert fl["touchdown"] is None
    rows[4, 55] = np.nan
    with pytest.raises(ValueError):
        placements(rows, stages, 1)


@pytest.mark.parametrize("leg", [0, 1])
def test_front_reach_rotates_with_body_and_tracks_the_initial_toe(leg):
    rows = np.zeros((30, 59))
    rows[:, 0] = np.arange(len(rows))
    rows[:, 1:3] = [2., 3.]
    rows[:, 10:12] = 10.
    rows[6:9, 10+leg] = 5.
    rows[:, 44:46] = rows[:, 47:49] = [2.2, 3.]
    rows[5, 44+leg*3] = 2.04
    rows[9:, 6] = 90.
    rows[9:, 45+leg*3] = 3.14
    rows[29, 45+leg*3] = 3.08
    result = front_reach(rows, 5)
    assert result == dict(foot=("FL", "FR")[leg], release_mm=pytest.approx(40.),
                          first_ms=40, first_reach_mm=pytest.approx(140.),
                          reach240_mm=pytest.approx(80.))
    short = front_reach(rows[:9], 5)
    assert short["first_ms"] is short["first_reach_mm"] is short["reach240_mm"] is None
    rows[6, 0] += 1
    with pytest.raises(ValueError, match="missing front"):
        front_reach(rows, 5)
