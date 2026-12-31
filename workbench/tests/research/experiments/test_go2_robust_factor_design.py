import pytest
from workbench.research.experiments.go2_robust_factor_design import design, verify


def test_balanced_design():
    for seed in range(32):
        rows = design(seed)
        verify(rows)
        assert rows == design(seed)
    assert design(1) != design(2)


def test_reject_duplicated_context():
    rows = design(4)
    rows[1] = rows[0]
    with pytest.raises(ValueError):
        verify(rows)


def test_carrying_is_balanced_for_each_start_command():
    rows = design(42)
    for command in {row["start"] for row in rows}:
        group = [row for row in rows if row["start"] == command]
        assert sum(r["carried_object"] for r in group) == 24
        assert all("mass_split" not in r for r in group)


def test_reject_impossible_load_or_attachment():
    for mount, field, value in [("hug_center", "hug_pose", False), ("hug_center", "mass_kg", 3.01),
                                ("tip_only", "mass_kg", 1.01), ("none", "mass_kg", .1)]:
        rows = design(17)
        next(r for r in rows if r["mount"] == mount)[field] = value
        with pytest.raises(ValueError):
            verify(rows)
