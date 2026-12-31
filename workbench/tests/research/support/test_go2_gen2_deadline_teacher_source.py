"""Compare source bytes with all four public manifests. No simulation or imports from them."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile

import pytest


@pytest.fixture
def source(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.support import go2_gen2_deadline_teacher_source
    return go2_gen2_deadline_teacher_source


def test_only_canonical_seeds_are_available(source, tmp_path):
    for seed in (226103, 226101., "226102"):
        with pytest.raises(ValueError, match="unknown 1206"):
            source.prepare(tmp_path, seed)


def test_wrong_archive_digest_fails_before_reading_members(source, tmp_path):
    (tmp_path/source.ARCHIVE).write_bytes(b"changed source archive")
    with pytest.raises(ValueError, match="changed input"):
        source._archive(tmp_path, {})


@pytest.mark.parametrize("error", ["link","duplicate"])
def test_ambiguous_tar_member_is_rejected(source, tmp_path, monkeypatch, error):
    path = tmp_path/source.ARCHIVE
    with tarfile.open(path, "w:gz") as out:
        info = tarfile.TarInfo("supportempty03/example.py")
        if error == "link":
            info.type = tarfile.SYMTYPE
            info.linkname = "other.py"
        else:
            out.addfile(info, BytesIO(b""))
        out.addfile(info, BytesIO(b""))
    monkeypatch.setattr(source, "ARCHIVE_SHA", sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="duplicate or indirect"):
        source._archive(tmp_path, {"example.py": sha256(b"").hexdigest()})
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("change", ["missing", "extra", "different"])
def test_source_mismatch_is_fatal(source, change):
    expected = {"a.py": sha256(b"signed").hexdigest()}
    files = {k:b"" for k in source.ARCHIVE_ONLY}
    files["a.py"] = b"signed"
    source._verify(files, expected)
    if change == "missing":
        del files["a.py"]
    elif change == "extra":
        files["teacher.py"] = b"unexpected"
    else:
        files["a.py"] = b"changed"
    with pytest.raises(ValueError):
        source._verify(files, expected)


def test_both_original_studies_reproduced_without_extra_controllers(source):
    s = source
    base = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (base.parents[1]/s.ARCHIVE).is_file() or not (base/"v2-frozen1206/inputs.json").is_file():
        pytest.skip("public 1206 archive unavailable")
    prior = s.read(base/"v2-frozen1206/inputs.json", s.PARENT)
    results = []
    for seed in (226101, 226102):
        files, info = s.prepare(base, seed)
        assert info["sha256"] == s.SOURCE_PIN[seed]
        assert info["matched"] == 1060 and info["files"] == len(files) == 1062
        assert info["bytes"] == 21407507 and info["bench_modules"] == 8
        assert not info["execute"] and not info["promote"]
        assert len(info["archive_different"]) == 14 and len(info["archive_missing"]) == 67
        assert s.EXPERIMENTS+"go2_compound_trial.py" in info["archive_different"]
        assert s.EXPERIMENTS+"go2_gen2_brake_v10.json" in info["archive_missing"]
        assert all(not Path(k).is_absolute() and ".." not in Path(k).parts for k in files)
        assert not any(k.endswith("go2_gen2_deadline_teacher_source.py") for k in files)
        assert all(s.EXPERIMENTS+name+".py" not in files for name in info["optional_imports_absent"])
        hashes = {k:sha256(v).hexdigest() for k,v in files.items()}
        assert hashes[s.EXPERIMENTS+"go2_flat_ab.py"] == (
            "583c1e4cd293aed2d48092b56a7ad2c80f36e8da04cf2492aef772c487cb2a56")
        assert hashes[s.PHASE] == info["phase_sha256"]
        job = prior["jobs"][info["job"]]
        assert len(job["modules"]) == 37
        assert {k:hashes[s.EXPERIMENTS+k] for k in job["modules"]} == job["modules"]
        for suffix in ("b0", "b1"):
            trial = info["job"]+suffix
            meta = s.read(base/f"v2-raw1206/jobs-control{trial}/optimized/manifest.json",
                          s.MANIFESTS[trial])
            for group, count in s.SCOPE.items():
                assert len(meta["inputs"][group]) == count
                for path, record in meta["inputs"][group].items():
                    name = str(Path(s.PATHS[group])/path)
                    assert hashes[name] == record["sha256"] and len(files[name]) == record["bytes"]
            signed = meta["source"]["code_sha256"]
            assert len(signed) == 773 and all(hashes[k] == v for k,v in signed.items())
        results.append(hashes)
    left, right = results
    assert left.keys() == right.keys() and {k for k in left if left[k] != right[k]} == {s.PHASE}
