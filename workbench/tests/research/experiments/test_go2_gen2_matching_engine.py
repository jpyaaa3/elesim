"""Host-only matching engine tests with synthetic package files and no native imports."""
from hashlib import sha256
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from workbench.research.experiments import go2_gen2_matching_engine as engine


def test_historical_bytes_and_release_inputs(tmp_path):
    raw = json.dumps(engine.ENGINE, indent=2).encode()
    assert sha256(raw).hexdigest() == engine.ENGINE_SHA256 == (
        "5ab8fcd196b83ff89b84fdc62349d4d656442f8ea986aa57858658e2c1b0d03e")
    assert len(engine.ENGINE) == 17 and len(engine.STATIONARY) == 3
    assert not engine.ENGINE.keys() & engine.STATIONARY.keys()
    patch_dir = Path(__file__).resolve().parents[4] / "payload/runtime/docker/sim/app/elesim_sim/simulation/genesis"
    # The December reproduction accepts only its original release. Verify
    # both the new CPU release and reconstruction of every historical byte.
    release = dict(engine.PATCHES,
                   frozen_import="97c2532862ccde143008bfefce8c8734950e5f0ec90bb84be696bad653e2fb1f",
                   rigid_substeps="9ce5babefef3843d76028cadaf55ba3bb2610213144ca2d51edf78578b30c22b")
    for name, pin in release.items():
        src = patch_dir/(name+".patch")
        assert engine.digest(src) == pin
        shutil.copyfile(src, tmp_path/src.name)
    delta = Path(engine.__file__).with_name("go2_gen2_dec22_engine.patch")
    subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p0"],
                   input=delta.read_bytes(), cwd=tmp_path, check=True)
    for name, pin in engine.PATCHES.items():
        assert engine.digest(tmp_path/(name+".patch")) == pin


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def setup(tmp_path, monkeypatch):
    site, inputs, output = (tmp_path/name for name in ("site", "inputs", "output"))
    output.mkdir()
    for pkg in ("quadrants", "genesis", "elesim_sim"):
        save(site/pkg/"__init__.py", b"")
    patches = site/"elesim_sim/simulation/genesis"
    for name in engine.OLD:
        monkeypatch.setitem(engine.OLD, name, save(inputs/(name+".patch"), name.encode()))
    for name, path in zip(engine.PATCHES, ("genesis/constants.py", "genesis/engine/simulator.py",
                                          "quadrants/lang/kernel.py"), strict=True):
        patch = f"--- {path}\n+++ {path}\n@@ -1 +1 @@\n-before\n+after\n".encode()
        monkeypatch.setitem(engine.PATCHES, name, save(patches/(name+".patch"), patch))
    for group in (engine.ENGINE, engine.STATIONARY):
        for path in group:
            monkeypatch.setitem(group, path, save(site/path, b"after\n"))
    native = save(inputs/Path(engine.EXTENSION).name, b"reference extension")
    monkeypatch.setitem(engine.ENGINE, engine.EXTENSION, native)
    monkeypatch.setattr(engine, "NATIVE", native)
    monkeypatch.setattr(engine, "ENGINE_SHA256", sha256(json.dumps(engine.ENGINE, indent=2).encode()).hexdigest())
    runtime = SimpleNamespace(modules={}, path=[])
    monkeypatch.setattr(engine, "sys", runtime)
    monkeypatch.setattr(engine, "metadata", SimpleNamespace(version=engine.VERSIONS.__getitem__))
    monkeypatch.setattr(engine, "sysconfig", SimpleNamespace(
        get_config_var=lambda key: Path(engine.EXTENSION).name.removeprefix("quadrants_python")))
    monkeypatch.setattr(engine, "util", SimpleNamespace(
        find_spec=lambda key: SimpleNamespace(origin=site/key/"__init__.py")))

    def load(name):
        root = Path(runtime.path[0])
        runtime.modules["quadrants_python"] = SimpleNamespace(__file__=root/engine.EXTENSION)
        return SimpleNamespace(__file__=root/name/"__init__.py")
    monkeypatch.setattr(engine, "import_module", load)
    return site, inputs, output


def test_activate_reference_binary_without_modifying_installation(setup):
    site, inputs, output = setup
    owner = engine.activate(inputs, output)
    try:
        assert (output/"engine.json").read_bytes() == json.dumps(engine.ENGINE, indent=2).encode()
        audit = json.loads((output/"engine-audit.json").read_bytes())
        assert audit["stationary"] == engine.STATIONARY
        assert audit["reverse_dry_run"] == list(engine.PATCHES)
        assert audit["installed_native"] != audit["loaded_native"] == engine.NATIVE
        assert (site/engine.EXTENSION).read_bytes() == b"after\n"
        assert engine.digest(Path(owner.name)/engine.EXTENSION) == engine.NATIVE
        assert (Path(owner.name)/"genesis/constants.py").read_bytes() == b"after\n"
    finally:
        owner.cleanup()
    assert not Path(owner.name).exists()


@pytest.mark.parametrize("key", ["genesis/engine/simulator.py", "quadrants/lang/kernel.py",
                                 *engine.STATIONARY, "elesim_sim/simulation/genesis/rigid_substeps.patch",
                                 "rigid_substeps.patch", "frozen_import.patch", Path(engine.EXTENSION).name])
def test_reject_changed_input(setup, key):
    site, inputs, output = setup
    ((site if "/" in key else inputs)/key).write_bytes(b"unexpected")
    with pytest.raises(ValueError):
        engine.activate(inputs, output)
    assert not list(output.iterdir())


def test_reverse_check_rejects_unapplied_patch(setup, monkeypatch):
    site, inputs, output = setup
    key = "genesis/constants.py"
    monkeypatch.setitem(engine.STATIONARY, key, save(site/key, b"before\n"))
    with pytest.raises(engine.subprocess.CalledProcessError):
        engine.activate(inputs, output)
    assert not list(output.iterdir())


@pytest.mark.parametrize("problem", ["wrong_native", "prior_import", "wrong_version", "wrong_path"])
def test_reject_wrong_runtime(setup, monkeypatch, problem):
    site, inputs, output = setup
    if problem == "wrong_native":
        engine.sys.modules["other"] = SimpleNamespace(__file__=site/engine.EXTENSION)
    if problem == "prior_import":
        engine.sys.modules["genesis.engine"] = object()
    if problem == "wrong_version":
        monkeypatch.setattr(engine.metadata, "version", lambda key: "1.0")
    if problem == "wrong_path":
        monkeypatch.setattr(engine, "import_module", lambda key: SimpleNamespace(__file__=site/key/"__init__.py"))
    with pytest.raises(RuntimeError):
        engine.activate(inputs, output)
    assert not list(output.iterdir()) and not engine.sys.path
