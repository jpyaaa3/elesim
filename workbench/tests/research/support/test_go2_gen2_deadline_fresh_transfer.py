"""Verify the continuous brake patch and the disjoint fresh worker binding."""
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_deadline_fresh_transfer as adapter
from workbench.research.support import go2_gen2_deadline_panels as panels
from workbench.research.support import go2_gen2_deadline_fresh_m2 as fresh


def _rows():
    return [dict(scene=str(i), name=f"row-{i}", n=i+10) for i in range(16)]


def _bound(rows):
    spec = dict(mode="gen2", deadline=adapter.MASK, sha256=adapter.V10[226101])
    return [dict(row, name="actor-"+row["name"], robust=spec) for row in rows]


@pytest.fixture
def draw(tmp_path, monkeypatch):
    rows = _rows()
    folder = tmp_path/"v2-draw1182"
    folder.mkdir()

    def inputs(root, path, pin):
        assert (root, path, pin) == (folder, folder/"v2-qualification1182", panels.FRESH_M2)
        return {"m2-weak": rows[:8], "m2-new": rows[8:]}

    monkeypatch.setattr(fresh, "panels", inputs)
    old = [dict(scene="original"+str(i)) for i in range(32)]
    real = panels.inputs
    monkeypatch.setattr(panels, "inputs", lambda base, study: {"old": old}
                        if study == "m2impact" else real(base, study))
    return adapter.config(tmp_path), _bound(rows)


def test_exact_continuous_patch_keeps_new_worker(draw):
    cfg, rows = draw
    sources = {"go2_compound_trial.py": b"def run():\n    roll_log=[]\n    if replay:\n        evidence.update(replay.finish())",
               "go2_robust_control.py": b"def step():\n        offset = self.delta[LEG_ORDER] if position else self.delta",
               "go2_gen2_phase_worker.py": b"FROZEN = 'fresh'"}
    patched = adapter.overlay(sources, rows, cfg)
    original = adapter.transfer.overlay(sources, cfg.original,
                                        (adapter.transfer.EVERY, {r["scene"] for r in cfg.original}))
    assert patched == original
    assert b"Transfer(0)" in patched["go2_compound_trial.py"]
    assert patched["go2_gen2_phase_worker.py"] == sources["go2_gen2_phase_worker.py"]


@pytest.mark.parametrize("changes", [dict(scene="original0"), dict(ablate="off"), dict(n=55),
                                     dict(robust={}), dict(name="off-row-0"), dict(boot=True)])
def test_reject_different_launch(draw, changes):
    cfg, rows = draw
    rows[0].update(changes)
    with pytest.raises(ValueError):
        adapter.overlay({}, rows, cfg)


def test_score_uses_only_new_scenes_and_all_stops(draw, monkeypatch):
    cfg, rows = draw
    monkeypatch.setattr(adapter.transfer, "score", lambda case, z, binding, stand: binding)
    case = dict(rows[0], boot=True)
    assert adapter.score(case, {}, cfg, None) == (adapter.transfer.EVERY, {r["scene"] for r in rows})
    with pytest.raises(ValueError):
        adapter.score(dict(case, scene="original0"), {}, cfg, None)


def test_changed_worker_binding(draw):
    cfg, rows = draw
    pins = dict(roles={"actor": {}}, split="screen", rows=[])
    with pytest.raises(ValueError, match="binding"):
        adapter.worker_sources(None, pins, rows, cfg)


ROOT = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"


@pytest.mark.skipif(not (ROOT/"v2-dev994").is_dir(), reason="public worker archive absent")
def test_frozen_worker_source_bytes(tmp_path):
    for name in ("v2-friction1016", "v2-public-halfload", "v2-input975-split",
                 "map977habrupt", "v2-qualification1001"):
        (tmp_path/name).symlink_to(ROOT/name, target_is_directory=True)
    assert fresh.register(tmp_path, tmp_path/"v2-qualification1182") == panels.FRESH_M2
    cfg = adapter.config(tmp_path)
    batches = panels.inputs(tmp_path, "screen1182")
    rows = _bound([r for batch in batches.values() for r in batch])
    binding = dict(actor=adapter.V10[226101], seed=226101, legacy=False)
    pins = dict(roles={"actor": binding}, split="screen", rows=[adapter.digest(r) for r in rows],
                panels=[adapter.digest(rows[:8]), adapter.digest(rows[8:])])
    template = ROOT/"v2-dev994/dr226101/worker"
    files = adapter.worker_sources(template, pins, rows, cfg)
    baseline = adapter.registry._frozen_sources(template, pins)
    old = (adapter.transfer.EVERY, {r["scene"] for r in cfg.original})
    assert files == adapter.transfer.overlay(baseline, cfg.original, old)
    assert f"FROZEN = {pins!r}".encode() in files["go2_gen2_phase_worker.py"]
