"""Verify the isolated novel-pair worker against the unchanged full registry."""
import importlib.util
from pathlib import Path

import pytest

from workbench.research.experiments import go2_gen2_wrap_focus as focus
from workbench.research.experiments import go2_gen2_wrap_follow as follow
from workbench.research.experiments import go2_gen2_wrap_worker as worker
from workbench.tests.research.experiments.test_go2_gen2_wrap_roles import inputs


def test_default_wq_is_exactly_the_second_public_groups_first_pair(inputs):
    pair = follow.expand(*inputs)
    assert follow.WEIGHTS is focus.WEIGHTS
    assert [c["name"] for c in pair] == [
        f"dr{seed}-surface3-carry-3-2703892-WQ" for seed in (226101, 226102)]
    assert pair == follow.wrap.expand(*inputs, batch="novel")[:2]
    with pytest.raises(ValueError):
        follow.wrap.check_panel(pair)
    with pytest.raises(ValueError):
        focus.check_panel(pair)


@pytest.mark.parametrize("key", ["WQ", "WE", "SQ", "SE", "AQ", "AE", "DQ", "DE"])
def test_worker_recovers_both_unchanged_novel_inputs(inputs, key, monkeypatch):
    public, weights = inputs
    panel = follow.wrap.expand(*inputs, batch="novel")
    pair = follow.expand(public, dict(reversed(list(weights.items()))), batch=key)
    assert pair == [row for row in panel if row["key"] == key]
    original = next(row for row in public[8:] if row["key"] == key)
    monkeypatch.setattr(worker, "roles", follow)
    for rows in (pair, [dict(c, boot=True) for c in pair]):
        follow.check_panel(rows, batch=key)
        assert worker._panel(rows) == [original, original]


def test_no_partial_public_input_or_actor_substitution(inputs):
    rows, weights = inputs
    for bad in (rows[8:], rows[:8], rows[::-1], [dict(rows[0], n=499), *rows[1:]],
                [*rows[:-1], dict(rows[-1], n=501)]):
        with pytest.raises(ValueError):
            follow.expand(bad, weights)
    for batch in ("novel", "base", "wq", None, 1):
        with pytest.raises(ValueError):
            follow.expand(*inputs, batch=batch)
    pair = follow.expand(*inputs)
    weights["dr226102"].write_bytes(b"replaced")
    with pytest.raises(ValueError):
        follow.check_panel(pair)
    with pytest.raises(ValueError):
        follow.expand(*inputs)


def test_reject_base_mixed_reordered_or_retagged_pair(inputs):
    a, b = follow.expand(*inputs)
    base = focus.expand(*inputs, batch="WQ")
    other = follow.expand(*inputs, batch="WE")
    with pytest.raises(ValueError):
        follow.check_role(base[0], "dr226101")
    for bad in ([], [a], [a, a], [b, a], [None, b], base, [a, base[1]], [a, other[1]],
                [a, dict(b, boot=True)], [dict(a, train_block=1), b], [dict(a, n=499), b],
                [dict(a, robust=b["robust"]), b], follow.wrap.expand(*inputs, batch="novel")):
        with pytest.raises(ValueError):
            follow.check_panel(bad)
    for batch in ("WQ", "novel", "base", 1):
        with pytest.raises(ValueError):
            follow.check_panel(other, batch=batch)


def test_flat_worker_import(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(follow.__file__).parent))
    spec = importlib.util.spec_from_file_location("go2_gen2_wrap_follow", follow.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.wrap, "ROWS", follow.wrap.ROWS)
    monkeypatch.setattr(module.wrap, "WEIGHTS", follow.WEIGHTS)
    assert module.expand(*inputs) == follow.expand(*inputs)
