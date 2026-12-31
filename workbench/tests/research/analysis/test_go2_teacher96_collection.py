"""Local-only checks for partial mirrors, receipt chains and immutable aggregation."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_teacher96_collection as collect


def spec(data):
    return dict(bytes=len(data), sha256=collect.catalog.digest(data))


def test_handoff_comparison_cannot_mix_rules_or_sources():
    spec1 = dict(hashes={"handoff":"a"}, loaded_restart=False)
    a = dict(status="collected", handoff=spec1)
    assert collect._same_version([a, a, dict(status="missing")]) == spec1
    for different in (dict(spec1, loaded_restart=True), dict(spec1, hashes={"handoff":"b"}), None):
        with pytest.raises(ValueError, match="cannot pool"):
            collect._same_version([a, dict(a, handoff=different)])


def test_csv_preserves_source_digest_alongside_source_writer(tmp_path):
    path=tmp_path/"panels.csv"
    collect._csv(path,[dict(ranks=[24],source="a"*64,differences={})])
    with path.open() as f:
        reader=csv.DictReader(f)
        assert len(set(reader.fieldnames))==len(reader.fieldnames)
        row,=reader
    assert row["source"]=="a"*64 and row["field_source"]=="same"


def test_publishing_is_atomic_and_only_copies_on_link_failure(tmp_path, monkeypatch):
    folder = tmp_path/"source"
    folder.mkdir()
    a = folder/"P.npz"
    a.write_bytes(b"fixture")
    specs = {a.name:spec(a.read_bytes())}
    collect._publish(folder, tmp_path/"first", specs)
    assert a.samefile(tmp_path/"first"/a.name)
    with pytest.raises(ValueError, match="duplicate"):
        collect._publish(folder, tmp_path/"first", specs)

    def unavailable(*args, **kwargs):
        raise OSError("different filesystem")

    monkeypatch.setattr(collect.os, "link", unavailable)
    collect._publish(folder, tmp_path/"copy", specs)
    assert (tmp_path/"copy"/a.name).read_bytes() == a.read_bytes()
    assert not a.samefile(tmp_path/"copy"/a.name)
    specs["low.json"] = spec(b"missing")
    with pytest.raises(FileNotFoundError):
        collect._publish(folder, tmp_path/"broken", specs)
    assert not (tmp_path/"broken").exists()


@pytest.mark.parametrize("link_parent", [True, False])
def test_indirect_rank_rejected_before_publication(tmp_path, link_parent):
    source = tmp_path/"source"
    source.mkdir()
    (source/"P.npz").write_bytes(b"data")
    link = tmp_path/"other"
    if link_parent:
        link.symlink_to(source)
    else:
        link.mkdir()
        (link/"P.npz").symlink_to(source/"P.npz")
    with pytest.raises(ValueError, match="indirect"):
        collect._publish(link, tmp_path/"out", {"P.npz":spec(b"data")})
    assert not (tmp_path/"out").exists()


def test_inventory_partial_mirror_always_has_one_row_per_original(tmp_path, monkeypatch):
    groups = collect.catalog._inventory()
    loader = dict(sha256=collect.bench.LOADER)
    originals = {p:dict(inputs=dict(research={"go2_gen2_engine.py":loader})) for p in groups}
    monkeypatch.setattr(collect.catalog, "_manifests", lambda *a: originals)
    partial = tmp_path/"panels"/"control120620b0"
    partial.mkdir(parents=True)
    failed = tmp_path/"panels"/"control120610b0"
    failed.mkdir()
    (failed/"try-9-error.json").write_text('{"error":"simulation stopped"}')
    report = collect.collect(tmp_path, tmp_path/"panels", [], tmp_path/"out")
    assert report["summary"]["originals"] == {"missing":36, "partial":2, "failed":2}
    with (tmp_path/"out"/"panels.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 and len({r["source"] for r in rows}) == 40
    assert sorted(int(i) for r in rows for i in r["ranks"].split(",")) == list(range(1, 97))
    assert not report["training"] and not report["promote"]
    assert report["summary"]["live"] == {"missing":12}
    with pytest.raises(ValueError, match="already exists"):
        collect.collect(tmp_path, tmp_path/"panels", [], tmp_path/"out")


def test_remote_difference_is_a_measurement_not_a_collection_failure():
    diff = {"rows":dict(first=20, shape=[[24,59], [24,59]])}
    assert collect._fields(dict(different=diff, same=False)) == diff
    with pytest.raises(ValueError, match="inconsistent"):
        collect._fields(dict(different=diff, same=True))
    with pytest.raises(ValueError, match="inconsistent"):
        collect._fields(dict(different={"fake":diff["rows"]}, same=False))


def _fixture(root, monkeypatch, lane):
    bench = collect.bench
    name = "control120620b0"
    key = dict(panel=name, live="live-pilot-"+name, refine="refine-action")[lane]
    job = root/key
    attempt = job/"try-7"
    work = attempt/"work/trials"
    work.mkdir(parents=True)
    engine = b"test-engine"
    monkeypatch.setattr(bench, "ENGINE", spec(engine)["sha256"])
    (work/"engine.json").write_bytes(engine)
    original = dict(inputs={}, executor=dict(gpu_uuid="gpu-parent",
                    roles=dict(sim=dict(image_id="sim-parent"))), artifacts={})
    original_rows = {"case.npz":[dict(rank="24", sha256="a"*64)]}
    files = {}
    inputs = {}
    module = "workbench.research.experiments.go2_teacher96_"+lane
    solver = "workbench/research/experiments/go2_teacher96_solver.py"
    command = ["--module", module]
    if lane == "panel":
        command = ["--module", bench.MODULE]
        for i in range(16):
            filename = "case.npz" if i == 0 else f"other-{i}.npz"
            key = "work/trials/results/"+filename
            original["artifacts"][key] = dict(sha256="a"*64)
            files[filename] = "b"*64
        receipt = dict(accepted=True, scope="collection only, no motion verdict", files=files)
        check = dict(source="a"*64, copy="b"*64, same=True, different={}, ranks=[24])
        evidence = dict(engine=bench.ENGINE, training=False, promote=False, original_gpu="gpu-parent",
                        original_sim="sim-parent", checks=[check])
    else:
        inputs.update(tapes={}, catalog={".":dict(sha256=collect.catalog.INVENTORY)})
        rank = work/"024"
        rank.mkdir()
        receipt = dict(accepted=True, training=False, promote=False)
        evidence = receipt
        names = collect.LIVE if lane == "live" else collect.REFINE
        for filename in names:
            if filename.endswith(".npz"):
                np.savez(rank/filename, rows=[], write=[], **{k:[] for k in collect.compare.TEACHER})
        if lane == "live":
            command += ["--ranks","24"]
            inputs["solver_source"] = {"elesim_sim/robot/go2/pympc_solver.py":dict(sha256="backend")}
            proof = {"P":{}}
            for mode in ("high", "low"):
                (rank/(mode+".json")).write_text("[]")
                proof[mode] = dict(queries=0, changes=0, pre={}, replay={})
            (rank/"proof.json").write_text(json.dumps(proof))
            receipt.update(scope="diagnostic collection only", records={"24":proof},
                           oracle=dict(ready=True, solver="solver", backend="backend"))
        else:
            command += ["--mode","action"]
            inputs["packet"] = {".":dict(sha256=collect.PACKET)}
            receipt.update(scope="one action-space query", refinement=dict(mode="action", begin=448,
                           samples=99, physical_replays=True, matched=True))
            (rank/"search.jsonl").write_text("".join(json.dumps(dict(generation=i//33, i=i%33))+"\n"
                                                     for i in range(99)))
    (work/"receipt.json").write_text(json.dumps(receipt))
    artifacts = {f.relative_to(attempt).as_posix():spec(f.read_bytes()) for f in work.rglob("*") if f.is_file()}
    artifacts.update({"work/trials/results/"+k:dict(sha256=v) for k, v in files.items()})
    sim = dict(image_id=bench.IMAGE, service=bench.SERVICE)
    executor = dict(gpu_uuid=bench.GPU, install_uuid=bench.INSTALL, roles=dict(sim=sim))
    manifest = dict(schema_version=1, benchmark="teacher96", family="walking", complete=True, accepted=True,
                    scope=dict(task=name, training=False, promote=False), executor=executor, inputs=inputs,
                    stages=[dict(command=command, exit_code=0)], artifacts=artifacts,
                    decision=dict(accepted=True, complete=True, result=receipt),
                    source=dict(code_sha256={solver:"solver"}))
    raw = json.dumps(manifest).encode()
    (attempt/"manifest.json").write_bytes(raw)
    result = dict(attempt=attempt.name, job=name, gpu=bench.GPU, ranks=None if lane == "panel" else "24",
                  evidence=evidence, manifest=collect.catalog.digest(raw))
    (job/"result.json").write_text(json.dumps(result))
    return job, work, {name:(original_rows, original)}


def test_linked_source_mirror_rejects_edited_source_or_attempt(tmp_path, monkeypatch):
    job, work, panels = _fixture(tmp_path, monkeypatch, "panel")

    def get():
        row, = collect._panel_rows(tmp_path, tmp_path, panels, {})
        return row

    assert get()["status"] == "matched" and not get()["local_recheck"]
    result = json.loads((job/"result.json").read_text())
    result["evidence"]["checks"][0]["copy"] = "d"*64
    (job/"result.json").write_text(json.dumps(result))
    assert get()["status"] == "invalid"
    (job/"try-7/manifest.json").write_text("{}")
    assert "manifest link" in get()["error"]


@pytest.mark.parametrize("bad", ["high.json", "low-replay.npz", "proof.json", "P.npz"])
def test_only_link_complete_live_rank_and_never_overwrite(tmp_path, monkeypatch, bad):
    root = tmp_path/"results"
    job, work, panels = _fixture(root, monkeypatch, "live")

    def get(name):
        combined = tmp_path/name
        combined.mkdir()
        _, rows = collect._live([root], panels, {}, combined)
        rank, = [r for r in rows if r["rank"] == 24]
        return rank, combined/"024"

    row, link = get("good")
    assert row["status"] == "collected"
    assert {p.name for p in link.iterdir()} == set(collect.LIVE)
    # Replace rather than edit the source inode shared by verified links.
    path = work/"024"/bad
    path.rename(work/"original")
    path.write_bytes(b"tampered")
    invalid, absent = get("bad")
    assert invalid["status"] == "invalid" and not absent.exists()
    assert (link/bad).read_bytes() != b"tampered"


def test_refine_returns_only_complete_verified_trial_root(tmp_path, monkeypatch):
    job, work, panels = _fixture(tmp_path, monkeypatch, "refine")
    result = collect._refine([tmp_path], panels, {})
    assert result["action"]["trials"] == str(work)
    assert result["high"]["status"] == result["low"]["status"] == "missing"
    (work/"024/search.jsonl").rename(work/"ongoing")
    bad = collect._refine([tmp_path], panels, {})["action"]
    assert bad["status"] == "partial" and "trials" not in bad
