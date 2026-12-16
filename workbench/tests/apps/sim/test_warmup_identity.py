"""Compatibility must follow installed code, including post-wheel patches."""

from types import SimpleNamespace

from elesim_sim import warmup_identity


def test_engine_and_solver_bytes_but_not_media_affect_fingerprint(tmp_path, monkeypatch):
    def write(name, text):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    monkeypatch.setattr(warmup_identity.metadata, "distribution",
                        lambda name: SimpleNamespace(locate_file=lambda package: tmp_path / package))
    monkeypatch.setattr(warmup_identity.metadata, "distributions", lambda: [])
    files = ["quadrants/core.so", "genesis/solver.py", "elesim_sim/robot/go2/solver.py"]
    for file in files:
        write(file, "original")
    baseline = warmup_identity._packages()
    write("elesim_sim/media/worker.py", "media change")
    write("genesis/__pycache__/solver.pyc", "timestamp")
    assert baseline == warmup_identity._packages()
    for file in files:
        write(file, "patched")
        updated = warmup_identity._packages()
        assert {key for key in baseline if baseline[key] != updated[key]} == {str(tmp_path / file)}
        write(file, "original")


def test_numba_identity_tracks_geometry_source_stamp_and_floor_code(tmp_path, monkeypatch):
    import os

    root = tmp_path / "genesis/utils"
    root.mkdir(parents=True)
    geom = root / "geom.py"
    geom.write_text("geometry")
    (tmp_path / "quadrants").mkdir()
    sim = tmp_path / "elesim_sim"
    sim.mkdir()
    floor = sim / "floor_numba.py"
    floor.write_text("first")
    monkeypatch.setattr(warmup_identity.metadata, "distribution",
                        lambda name: SimpleNamespace(locate_file=lambda file: tmp_path / file))
    monkeypatch.setattr(warmup_identity.metadata, "distributions", lambda: [])
    original = warmup_identity._hash_file
    monkeypatch.setattr(warmup_identity, "_hash_file",
                        lambda path: "locked" if path.name == "requirements.lock" else original(path))
    baseline = warmup_identity.numba_identity()
    (sim / "runtime.py").write_text("camera")
    assert warmup_identity.numba_identity() == baseline
    floor.write_text("new signature")
    assert warmup_identity.numba_identity() != baseline
    floor.write_text("first")
    assert warmup_identity.numba_identity() == baseline
    os.utime(geom, (1000, 1000))
    assert warmup_identity.numba_identity() != baseline
