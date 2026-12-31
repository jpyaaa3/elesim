"""The contact diagnostic must never consume a learned or unseen case."""
import pytest

from workbench.research.support import go2_gen2_deadline_contact_probe as probe


def controls():
    donors = {i:dict(name=f"case{i}",scene=i) for i in range(8)}
    data = [dict(row, name="actor-"+row["name"],
                 robust=dict(sha256=probe.judge.V10[226102])) for row in donors.values()]
    return donors,data


@pytest.mark.parametrize("error",["wrong_role","repeated","missing","foreign","modified","v16"])
def test_staging_rejects_inexact_match(error):
    donors, rows = controls()
    if error == "wrong_role":
        rows[0]["name"] = "off-case0"
    elif error == "repeated":
        rows[-1] = rows[0].copy()
    elif error == "missing":
        rows.pop()
    elif error == "foreign":
        rows[0]["scene"] = 9
    elif error == "modified":
        rows[0]["n"] = 250
    elif error == "v16":
        rows[0]["robust"]["sha256"] = "f"*64
    with pytest.raises(ValueError,match="restart subset|unmatched control"):
        probe.overlay({},rows,donors)


def test_single_overlay_and_hash_lock(monkeypatch):
    donors, rows = controls()
    original = {"go2_compound_trial.py": b"trial", "score.py": b"unchanged"}
    monkeypatch.setattr(probe.contact,"overlay",lambda raw: raw+b" extended")
    staged = probe.overlay(original,rows,donors)
    assert staged["go2_compound_trial.py"] == b"trial extended"
    assert staged["score.py"] == original["score.py"]
    assert original["go2_compound_trial.py"] == b"trial"
    with pytest.raises(ValueError, match="changed contact"):
        probe.overlay(staged,rows,donors)
    monkeypatch.setattr(probe,"CONTROL","0"*64)
    with pytest.raises(ValueError,match="changed contact"):
        probe.overlay(original,rows,donors)
