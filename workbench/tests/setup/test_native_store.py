from __future__ import annotations

import concurrent.futures
import io
import json
import os

import pytest

from elesim_setup import native_store as store


PILOT, SIM = "b" * 64, "e" * 64
WHEEL, LIB = "curobo.whl", "quadrants.so"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    root = tmp_path / "local"
    monkeypatch.setenv("ELESIM_NATIVE_CACHE_DIR", str(root))
    monkeypatch.delenv("ELESIM_NATIVE_INDEX", raising=False)
    monkeypatch.setattr(store, "__file__", str(tmp_path / "native_store.py"))
    return root


def build(root, key=PILOT, name=WHEEL, data=b"wheel bytes"):
    source = root / name
    source.write_bytes(data)
    store.remember(key, name, source)


def test_per_user_default_survives_source_removal(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ELESIM_NATIVE_CACHE_DIR")
    build(tmp_path)
    (tmp_path / WHEEL).unlink()
    assert (tmp_path / ".cache/elesim/native-v1").stat().st_mode & 0o777 == 0o700
    dst = tmp_path / "other-install" / "input.whl"
    assert not store.fetch(SIM, WHEEL, dst)
    assert store.fetch(PILOT, WHEEL, dst)
    assert dst.read_bytes() == b"wheel bytes"
    assert dst.stat().st_mode & 0o777 == 0o600
    dst.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        store.fetch(PILOT, WHEEL, dst)
    assert dst.read_bytes() == b"existing"


def test_bundle_is_relocatable_and_reusable_offline(tmp_path, monkeypatch):
    build(tmp_path)
    build(tmp_path, SIM, LIB, b"library")
    index = store.export_bundle([SIM, PILOT], tmp_path / "bundle")
    records = json.loads(index.read_bytes())["artifacts"]
    assert list(records) == [PILOT, SIM]
    assert records[SIM]["size"] == 7
    second = tmp_path / "second"
    monkeypatch.setenv("ELESIM_NATIVE_CACHE_DIR", str(second))
    index.parent.rename(tmp_path / "moved")
    monkeypatch.setenv("ELESIM_NATIVE_INDEX", str(tmp_path / "moved" / index.name))
    for key, name in ((PILOT, WHEEL), (SIM, LIB)):
        dst = tmp_path / "install" / name
        assert store.fetch(key, name, dst)
        assert dst.read_bytes() == (tmp_path / name).read_bytes()
        (tmp_path / "moved" / key / name).unlink()
        assert store.fetch(key, name, tmp_path / "another" / name)


@pytest.mark.parametrize("key, name", [("../outside", WHEEL), (PILOT, "../outside"), (SIM, "unknown.so")])
def test_rejects_path_components(tmp_path, key, name):
    with pytest.raises(ValueError):
        store.fetch(key, name, tmp_path / "unused")
    with pytest.raises(ValueError):
        store.remember(key, name, tmp_path / "unused")


@pytest.mark.parametrize("damage", ["corrupt", "truncated", "symlink", "hardlink", "writable", "fifo"])
def test_corrupt_local_cache_is_not_staged_or_exported(tmp_path, cache, damage, capsys):
    build(tmp_path)
    binary = cache / PILOT / WHEEL
    if damage == "corrupt":
        binary.write_bytes(b"x" * binary.stat().st_size)
    elif damage == "truncated":
        binary.write_bytes(b"wheel")
    elif damage == "writable":
        binary.chmod(0o666)
    else:
        binary.unlink()
        if damage == "symlink":
            binary.symlink_to(tmp_path / WHEEL)
        elif damage == "hardlink":
            os.link(tmp_path / WHEEL, binary)
        else:
            os.mkfifo(binary)
    dst = tmp_path / "install" / "input.whl"
    assert not store.fetch(PILOT, WHEEL, dst)
    assert "invalid" in capsys.readouterr().err
    assert not dst.exists()
    with pytest.raises((ValueError, OSError)):
        store.export_bundle([PILOT], tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()


def test_refuses_linked_directories_and_index(tmp_path, cache, monkeypatch):
    build(tmp_path)
    actual = cache.rename(tmp_path / "elsewhere")
    cache.symlink_to(actual, target_is_directory=True)
    assert not store.fetch(PILOT, WHEEL, tmp_path / "input")
    with pytest.raises(ValueError):
        store.remember(PILOT, WHEEL, tmp_path / WHEEL)
    monkeypatch.setenv("ELESIM_NATIVE_CACHE_DIR", str(actual))
    link = tmp_path / "output"
    link.symlink_to(tmp_path, target_is_directory=True)
    assert not store.fetch(PILOT, WHEEL, link / "outside")
    assert not (tmp_path / "outside").exists()
    index = store.export_bundle([PILOT], tmp_path / "bundle")
    (tmp_path / "native_index.json").symlink_to(index)
    assert not store.fetch(PILOT, WHEEL, tmp_path / "new")


def test_published_pin_wins_over_alternate_local_build(tmp_path, monkeypatch):
    build(tmp_path)
    index = store.export_bundle([PILOT], tmp_path / "bundle")
    build(tmp_path, data=b"alternate")
    monkeypatch.setenv("ELESIM_NATIVE_INDEX", str(index))
    dst = tmp_path / "input.whl"
    assert store.fetch(PILOT, WHEEL, dst)
    assert dst.read_bytes() == b"wheel bytes"
    monkeypatch.delenv("ELESIM_NATIVE_INDEX")
    assert store.fetch(PILOT, WHEEL, tmp_path / "next")
    assert (tmp_path / "next").read_bytes() == b"wheel bytes"


@pytest.mark.parametrize("url", ["http://example.org", "https://user:pass@example.org", "https://host/?token=1"])
def test_rejects_unsafe_publication_urls(tmp_path, url):
    with pytest.raises(ValueError):
        store.export_bundle([PILOT], tmp_path / "bundle", url)


@pytest.mark.parametrize("data", [b"", b"short", b"wrong bytes", b"too large for the declared size", None])
def test_fake_download_integrity_and_private_errors(tmp_path, monkeypatch, capsys, data):
    build(tmp_path)
    index = store.export_bundle([PILOT], tmp_path / "bundle", "https://assets.example/releases/")
    monkeypatch.setenv("ELESIM_NATIVE_CACHE_DIR", str(tmp_path / "second"))
    monkeypatch.setenv("ELESIM_NATIVE_INDEX", str(index))

    class Client:
        def open(self, url, timeout):
            assert url == f"https://assets.example/releases/{PILOT}/{WHEEL}"
            assert 0 < timeout <= 60
            if data is None:
                raise OSError("https://user:secret@assets.example")
            return io.BytesIO(data)

    monkeypatch.setattr(store, "build_opener", lambda handler: Client())
    assert not store.fetch(PILOT, WHEEL, tmp_path / "input")
    assert not (tmp_path / "input").exists()
    errors = capsys.readouterr().err
    assert "invalid" in errors and "assets.example" not in errors and "secret" not in errors


def test_invalid_index_never_uses_stale_data(tmp_path, monkeypatch):
    build(tmp_path)
    index = tmp_path / "native_index.json"
    index.write_text('{"schema_version":1,"artifacts":{},"artifacts":{}}')
    assert not store.fetch(PILOT, WHEEL, tmp_path / "dest")
    index.unlink()
    monkeypatch.setattr(store, "MAX_BYTES", 3)
    assert not store.fetch(PILOT, WHEEL, tmp_path / "dest")
    with pytest.raises(ValueError):
        store.remember(PILOT, WHEEL, tmp_path / WHEEL)


def test_failed_bundle_does_not_replace_or_publish_output(tmp_path):
    build(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.export_bundle([PILOT, SIM], tmp_path / "bundle")
    assert not (tmp_path / "bundle").exists()
    index = store.export_bundle([PILOT], tmp_path / "bundle")
    with pytest.raises(FileExistsError):
        store.export_bundle([PILOT], index.parent)
    assert json.loads(index.read_text())["artifacts"][PILOT]["filename"] == WHEEL


def test_https_success_and_downgrade_refusal(tmp_path, monkeypatch):
    build(tmp_path)
    index = store.export_bundle([PILOT], tmp_path / "bundle", "https://assets.example")
    monkeypatch.setenv("ELESIM_NATIVE_CACHE_DIR", str(tmp_path / "second"))
    monkeypatch.setenv("ELESIM_NATIVE_INDEX", str(index))

    class Client:
        def open(self, url, timeout):
            return io.BytesIO(b"wheel bytes")

    def opener(handler):
        with pytest.raises(ValueError):
            handler.redirect_request(None, None, 302, "", {}, "http://outside.example")
        return Client()

    monkeypatch.setattr(store, "build_opener", opener)
    assert store.fetch(PILOT, WHEEL, tmp_path / "input")
    monkeypatch.setattr(store, "build_opener", lambda *_: pytest.fail("download on cache hit"))
    assert store.fetch(PILOT, WHEEL, tmp_path / "again")
    assert (tmp_path / "again").read_bytes() == b"wheel bytes"


def test_concurrent_builds_publish_consistent_data(tmp_path):
    sources = []
    for i in range(4):
        src = tmp_path / f"in{i}"
        src.write_bytes(bytes([i]) * 30000)
        sources.append(src)

    def publish(i):
        store.remember(PILOT, WHEEL, sources[i % len(sources)])
        dst = tmp_path / f"out{i}"
        assert store.fetch(PILOT, WHEEL, dst)
        assert dst.read_bytes() in [s.read_bytes() for s in sources]

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(publish, range(12)))
