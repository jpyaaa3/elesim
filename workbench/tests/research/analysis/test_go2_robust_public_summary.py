from workbench.research.analysis.go2_robust_public_summary import summarize


def test_pairing_compares_the_same_conditions_and_uses_shared_successes_only():
    rows = []
    for i in range(20):
        scores = {key: dict(passed=i != exclude, tracking_error=i, stable_tick=100+i)
                  for key, exclude in (("off", 1), ("nominal", 1), ("dr", 2))}
        rows.append(dict(name=str(i), scores=scores))
    result = summarize(rows)
    assert result["dr"]["lost"] == ["2"]
    assert result["dr"]["recovered"] == ["1"]
    assert result["dr"]["both_pass"] == 18
    assert result["dr"]["median_shared_stable_delta"] == 0
    assert result["nominal"]["both_fail"] == 1
