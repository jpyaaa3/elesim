from __future__ import annotations

from pathlib import Path

import pytest

from workbench.tools.quality.mutation import CASES, MutationError, apply_mutation, validate_cases


def test_every_critical_mutation_has_a_unique_live_anchor() -> None:
    validate_cases()
    with pytest.raises(MutationError, match="duplicate mutation name"):
        validate_cases([CASES[0], CASES[0]])


def test_apply_mutation_changes_exactly_one_anchor(tmp_path: Path) -> None:
    source = tmp_path / "sample.py"
    source.write_text("enabled = True\n", encoding="utf-8")

    apply_mutation(source, "True", "False")

    assert source.read_text(encoding="utf-8") == "enabled = False\n"


@pytest.mark.parametrize("content", ("value = 1\n", "value = True or True\n"))
def test_apply_mutation_rejects_missing_or_ambiguous_anchor(
    tmp_path: Path,
    content: str,
) -> None:
    source = tmp_path / "sample.py"
    source.write_text(content, encoding="utf-8")

    with pytest.raises(MutationError, match="exactly once"):
        apply_mutation(source, "True", "False")

@pytest.mark.parametrize("check, expected", [
    ("assert False", "baseline failed"),
    ("assert sample.enabled", "mutant test error"),
    ("assert sample.enabled is not None", "mutation survived"),
    ("assert sample.enabled", None),
])
def test_only_a_new_failure_detects_a_mutation(tmp_path, monkeypatch, capsys, check, expected):
    from workbench.tools.quality import mutation
    monkeypatch.setattr(mutation, "ROOT", tmp_path)
    source = tmp_path / "src/sample.py"
    source.parent.mkdir()
    source.write_text("enabled = True")
    test = tmp_path / "test_sample.py"
    test.write_text(f"import sample\ndef test_enabled():\n    {check}\n")
    if expected == "mutant test error":
        (tmp_path / "conftest.py").write_text(
            "import pytest, sample\n@pytest.fixture(autouse=True)\ndef setup():\n    assert sample.enabled\n"
        )
    case = mutation.MutationCase("switch", "src", "sample.py", "True", "False", (test.name,))
    if expected:
        with pytest.raises(MutationError, match=expected):
            mutation.run_case(case)
    else:
        mutation.run_case(case)
        assert "test_enabled" in capsys.readouterr().out
    assert source.read_text() == "enabled = True"
