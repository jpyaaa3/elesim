"""Late public trials may read only the four replayed actors and two v9 parents."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.experiments.go2_gen2_actor import SHAPE, save
from workbench.research.support import go2_gen2_surface_public as panel


def inventory(pitch=False):
    ref = {group: {"input": {"sha256": "a"*64}} for group in panel.PATHS}
    ref["research"][panel.TRIAL] = {"sha256": "b"*64}
    active = deepcopy(ref)
    active["research"].update({panel.TRIAL: {"sha256": panel.PUBLIC[pitch]},
                               panel.RECORD: {"sha256": "c"*64}})
    return ref, active


@pytest.mark.parametrize("pitch", (False, True))
def test_version_guard_and_record_only(pitch):
    ref, active = inventory(pitch)
    panel.check_public(ref, active, pitch, "c"*64)
    for q, pin in ((not pitch, "c"*64), (pitch, "d"*64), (int(pitch), "c"*64)):
        with pytest.raises(ValueError):
            panel.check_public(ref, active, q, pin)


@pytest.mark.parametrize("key", [*panel.PATHS, "extra", "missing", "record", "unchanged"])
def test_reject_inventory_drift(key):
    ref, active = inventory()
    if key == "extra":
        active["research"]["extra.py"] = {}
    elif key == "missing":
        del active["research"]["input"]
    elif key == "record":
        ref["research"][panel.RECORD] = active["research"][panel.RECORD]
    elif key == "unchanged":
        ref["research"][panel.TRIAL] = active["research"][panel.TRIAL]
    else:
        active[key]["input"]["sha256"] = "d"*64
    with pytest.raises(ValueError):
        panel.check_public(ref, active, False, "c"*64)


@pytest.fixture(params=[("reach259f", "first248", "v2-cert271", "v2-chain270", "CERTIFICATE"),
                        ("toe413", "joint413", "v2-cert426", "v2-chain425", "JOINT_CERTIFICATE"),
                        ("toe370", "buffer370", "v2-cert385", "v2-chain384", "BUFFER_CERTIFICATE")])
def evidence(tmp_path, monkeypatch, request):
    root = tmp_path
    tag, field, cert_name, chain_name, pin_name = request.param
    cert = root/cert_name
    chain = root/chain_name
    first = root/"first"
    for p in (first, cert, chain):
        p.mkdir()
        (p/"run.rc").write_text("0")

    def emit(path, value):
        path.write_text(json.dumps(value))
        return panel.fingerprint(path)

    def stamp(where, name, files):
        target = where/name
        target.write_text("".join(f"{panel.fingerprint(where/p)}  {p}\n" for p in files))
        return panel.fingerprint(target)

    def output(folder, key, v, n):
        p = root/f"jobs-{folder}-{key}/optimized/work/trials/results/{key}-v{v}.npz"
        p.parent.mkdir(parents=True)
        return save(p, np.full(SHAPE, float(n)), np.zeros(SHAPE), v)

    parents = {k: output("upper112-edge", k, 9, i) for i, k in enumerate(panel.PARENTS)}
    monkeypatch.setattr(panel, "PARENTS", parents)
    outputs = {k: output(f"surface-{field}-edge", k, 15, i+10) for i, k in enumerate(panel.V9)}
    record = dict(version=15, parents=parents, weights=outputs)
    pin = emit(cert/panel.RECORD, record)
    proof = dict(tag=tag, pitch_feedback=False)
    stored = emit(chain/"support.json", proof)
    early = emit(first/"updates.ok", {"early": True})
    monkeypatch.setattr(panel, "early", lambda root, field: first)
    monkeypatch.setattr(panel, "support", lambda root, field: proof)
    for seed in (226101, 226102):
        name = f"{seed}-edge"
        emit(chain/(name+".json"), dict(seed=seed, update=5, training_only=True, promote=False,
             branches={k: dict(output=v) for k, v in outputs.items() if k.endswith(str(seed))}))
        stamp(chain, name+".ok", [name+".json"])
    later = stamp(chain, "updates.ok", ["226101-edge.ok", "226102-edge.ok"])
    emit(chain/"activation.json", dict(selected=field, tag=tag, training_only=True, promote=False,
                                      loads=stored, initial=early, approval="a"*64))
    stamp(chain, "activated.ok", ["activation.json", "support.json"])
    audit = dict(actors=pin, candidate=tag, brake=field, early=early, later=later,
                 support=stored, admission="a"*64, physical_ticks=307200, paired_updates=12,
                 public_comparisons_only=True, promote=False, final_accepted=False)
    emit(cert/"scope", {"public": True})
    monkeypatch.setattr(panel, pin_name, stamp(cert, "preflight.ok", ["scope"]))

    def review():
        emit(cert/"audit.json", audit)
        stamp(cert, "review.ok", ["audit.json", panel.RECORD, "preflight.ok",
                                  f"../{chain_name}/activated.ok", f"../{chain_name}/updates.ok"])
    review()
    return root, tag, audit, review


def test_replay_bindings(evidence):
    root, tag, _, _ = evidence
    values = panel.actors(root, tag)
    assert set(values) == set(panel.V9) | {"prev226101", "prev226102"}
    for key in panel.PARENTS:
        assert Path(values["prev"+key[2:]]).name == key+"-v9.npz"
    for key in panel.V9:
        assert Path(values[key]).name == key+"-v15.npz"
    with pytest.raises(ValueError):
        panel.actors(root, "toe259f")
    Path(values["nom226101"]).write_bytes(b"mutated")
    with pytest.raises(ValueError):
        panel.actors(root, tag)


@pytest.mark.parametrize(("key","wrong"), [
    ("public_comparisons_only", False), ("final_accepted", True), ("promote", True),
    ("physical_ticks", 307199), ("paired_updates", 11), ("candidate", "level259f"),
    ("brake", "smooth248"), ("actors", "f"*64), ("early", "f"*64), ("later", "f"*64)])
def test_signed_but_different_replay(evidence, key, wrong):
    root, tag, audit, review = evidence
    audit[key] = wrong
    review()
    with pytest.raises(ValueError, match="replay scope"):
        panel.actors(root, tag)


@pytest.mark.parametrize("name", ["v2-cert271/run.rc", "v2-chain270/run.rc", "v2-cert271/scope",
                                  "v2-chain270/support.json", "v2-chain270/226102-edge.json",
                                  "v2-cert271/"+panel.RECORD])
def test_immutable_source(evidence, name):
    root, tag, _, _ = evidence
    cert, chain, _ = panel._study(root, tag)
    name = name.replace("v2-cert271", cert.name).replace("v2-chain270", chain.name)
    (root/name).write_text("1")
    with pytest.raises(ValueError):
        panel.actors(root, tag)
