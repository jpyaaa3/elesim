"""Pair the measured arm clock with the signed, inference-only actuator input."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_phase_worker as worker
from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.support.go2_gen2_phase_bundle import _hooks, SOURCES
from workbench.tests.research.support.go2_gen2_phase_fixture import registered_inputs


@pytest.fixture(scope="module")
def panels():
    return registered_inputs()


@pytest.mark.parametrize("field", ["metadata", "direct_reason", "tickwise"])
def test_foreign_metadata_cannot_be_admitted_as_the_registered_capture(field):
    row = registered_inputs()[0]
    if field == "metadata":
        row["arm_certificate"]["metadata_hash"] = "f"*64
    elif field == "direct_reason":
        row["gen2_probe"]["pilot_direct"]["reason"] = (
            "manual arm path blocked: clearance could not be certified within budget")
    else:
        row["gen2_probe"]["pilot_tickwise"]["accepted"] = False
    with pytest.raises(ValueError, match="changed phase790 physical input"):
        worker.roles._source(row)


@pytest.fixture
def expand(panels, tmp_path, monkeypatch):
    paths = {}
    for i, tag in enumerate(worker.roles.WEIGHTS):
        p = paths[tag] = tmp_path / (tag+"-v10.npz")
        pin = save(p, np.full(SHAPE, float(i)), np.zeros(SHAPE), 10)
        monkeypatch.setitem(worker.roles.WEIGHTS, tag, pin)
    return lambda name: worker.roles.expand(panels, paths, batch=name)


@pytest.mark.parametrize("batch", ["control", "overlap"])
def test_launch_to_end_has_no_hidden_extension_or_early_stop(expand, batch):
    rows = expand(batch)
    assert len(rows) == 16
    assert worker.common_plant(rows)["expected"]["payload"]["mass_kg"] == .5
    for row in rows:
        case = dict(row, boot=True)
        q = worker.arm_targets(case)
        n = row["n"]
        assert (len(q)-1 > n) is (batch == "overlap")
        if batch == "overlap":
            assert (abs(np.diff(q[n-1:n+24], axis=0)) > 0.).all()
        np.testing.assert_array_equal(worker.validate(case), q[0])
        np.testing.assert_array_equal(q[0], q[-1])
        full = np.tile(q[0], (181+n+300, 1))
        full[181:181+len(q)] = q
        assert sha256(full.tobytes()).hexdigest() == row["gen2_carry"]["certificate"]["path_sha256"]


def test_assembly_is_restored_on_failure(expand, tmp_path):
    rows = expand("overlap")
    model = tmp_path/"input"
    model.mkdir()
    (model/MODEL.name).write_bytes(MODEL.read_bytes())
    pin = sha256(MODEL.read_bytes()).hexdigest()
    ab = SimpleNamespace(MODEL=model, URDF_HASH=pin)
    with pytest.raises(RuntimeError, match="restart"):
        with worker.assembly(ab, rows, tmp_path):
            tmp = ab.MODEL
            assert tmp != model and ab.URDF_HASH != pin
            assert sha256((tmp/MODEL.name).read_bytes()).hexdigest() == ab.URDF_HASH
            worker.HeldTrace(ab, None, [], dict(rows[0], boot=True))
            raise RuntimeError("restart")
    assert not tmp.exists() and ab.MODEL == model and ab.URDF_HASH == pin
    assert (model/MODEL.name).read_bytes() == MODEL.read_bytes()


def test_no_unregistered_clock_or_training(expand):
    rows = expand("overlap")
    for change in (dict(n=0), dict(train_block=1), dict(boot=False),
                   dict(gen2_brake_sweep={}), dict(gen2_screen="nom226101")):
        with pytest.raises(ValueError):
            worker.arm_targets(dict(rows[0], **change))
    with pytest.raises(ValueError):
        worker.common_plant(rows[::-1])


def test_checked_sources_and_ambiguous_hooks():
    root = Path(worker.__file__).parent
    for name, digest in SOURCES.items():
        assert sha256((root/name).read_bytes()).hexdigest() == digest
    line = b"from go2_gen2_carry import assembly\n"
    assert b"from go2_gen2_phase_worker" in _hooks("go2_gen2_run.py", line)
    for source in (line+line, b"pass\n"):
        with pytest.raises(ValueError, match="ambiguous"):
            _hooks("go2_gen2_run.py", source)
