"""Exercise the isolated pair selector without changing full-panel admission."""
import importlib.util
from pathlib import Path

import pytest

from workbench.research.experiments import go2_gen2_wrap_focus as focus
from workbench.research.experiments import go2_gen2_wrap_worker as worker
from workbench.tests.research.experiments.test_go2_gen2_wrap_roles import inputs


def test_default_we_is_unchanged_from_base(inputs):
    assert tuple(focus.WEIGHTS) == ("dr226101", "dr226102")
    pair = focus.expand(*inputs)
    assert pair == focus.wrap.expand(*inputs, batch="base")[2:4]
    assert all(c["key"] == "WE" for c in pair)
    with pytest.raises(ValueError):
        focus.wrap.check_panel(pair)


@pytest.mark.parametrize("key", tuple(focus.BATCHES))
def test_exact_source_and_actor_order(inputs, monkeypatch, key):
    public, paths = inputs
    pair = focus.expand(public, dict(reversed(list(paths.items()))), batch=key)
    assert [c["gen2_screen"] for c in pair] == list(focus.WEIGHTS)
    monkeypatch.setattr(worker, "roles", focus)
    index = list(focus.BATCHES).index(key)
    for rows in (pair, [dict(c, boot=True) for c in pair]):
        focus.check_panel(rows, batch=key)
        assert worker._panel(rows) == [public[index], public[index]]


def test_no_alias_to_full_panel_or_novel_group(inputs):
    public, weights = inputs
    a, b = focus.expand(*inputs)
    novel = focus.wrap.expand(*inputs, batch="novel")[2:4]
    other = focus.expand(*inputs, batch="WQ")
    for invalid in ([], [a], [a, a], [b, a], [a, other[1]], [a, dict(b, boot=True)],
                    [dict(a, train_block=1), b], [a, dict(b, ablate="off")],
                    [dict(a, robust=b["robust"]), b], [None, b], novel, focus.wrap.expand(*inputs)):
        with pytest.raises(ValueError):
            focus.check_panel(invalid)
    with pytest.raises(ValueError):
        focus.check_role(novel[0], "dr226101")
    with pytest.raises(ValueError):
        focus.check_panel(other, batch="WE")
    for label in ("base", "novel", "we", None, 1):
        with pytest.raises(ValueError):
            focus.expand(public, weights, batch=label)
    for rows in (public[:8], public[::-1], [*public[:-1], dict(public[-1], n=501)]):
        with pytest.raises(ValueError):
            focus.expand(rows, weights)
    weights["dr226101"].write_bytes(b"replaced")
    with pytest.raises(ValueError):
        focus.check_panel([a, b])


def test_flat_worker_import(inputs, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(focus.__file__).parent))
    spec = importlib.util.spec_from_file_location("go2_gen2_wrap_focus", focus.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.wrap, "ROWS", focus.wrap.ROWS)
    monkeypatch.setattr(module.wrap, "WEIGHTS", focus.WEIGHTS)
    assert module.expand(*inputs) == focus.expand(*inputs)
