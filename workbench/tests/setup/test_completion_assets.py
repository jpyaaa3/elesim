import hashlib
import io
import pytest
from elesim_setup import completion_assets as a


def test_download_verify_cache_and_publish(tmp_path,monkeypatch):
    data=b'fixed-model';sha=hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(a,'ASSETS',{'model.pth':('https://example.test/model',sha)})
    calls=[]
    def open_(url,timeout):calls.append(url);return io.BytesIO(data)
    a.supply(tmp_path/'one',cache=tmp_path/'cache',opener=open_)
    a.supply(tmp_path/'two',cache=tmp_path/'cache',opener=open_)
    assert len(calls)==1
    assert (tmp_path/'two/model.pth').read_bytes()==data


def test_bad_download_never_published(tmp_path,monkeypatch):
    monkeypatch.setattr(a,'ASSETS',{'model.pth':('https://example.test/model','0'*64)})
    with pytest.raises(ValueError,match='checksum'):
        a.supply(tmp_path/'out',cache=tmp_path/'cache',opener=lambda *a,**k:io.BytesIO(b'bad'))
    assert not (tmp_path/'out/model.pth').exists()
    assert not list((tmp_path/'cache').iterdir())


def test_retry_from_pinned_url_after_dns_gateway_and_partial_body(tmp_path, monkeypatch, capsys):
    import socket
    from unittest.mock import Mock

    url = "https://example.test/model"
    sha = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setattr(a, "ASSETS", {"model.pth": (url, sha)})
    delays, logs = [], []
    monkeypatch.setattr(a.time, "sleep", delays.append)
    body = io.BytesIO()
    partial = io.BytesIO(b"bad")
    partial.length = 1
    opener = Mock(side_effect=[
        a.URLError(socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")),
        a.HTTPError("https://cdn.test/file?token=secret", 502, "Bad Gateway", {}, body),
        partial, io.BytesIO(b"good"),
    ])
    a.supply(tmp_path/"out", cache=tmp_path/"cache", opener=opener, log=logs.append)
    assert delays == [2, 4, 8] and len(logs) == 3
    assert body.closed and partial.closed
    assert [call.args[0] for call in opener.call_args_list] == [url] * 4
    assert (tmp_path/"out/model.pth").read_bytes() == b"good"
    assert len(list((tmp_path/"cache").iterdir())) == 1
    output = capsys.readouterr().out
    assert "cdn.test" in output and "502" in output and "secret" not in output


@pytest.mark.parametrize("code, attempts", [(502, 4), (404, 1), (403, 1)])
def test_failed_download_is_bounded_and_clean(tmp_path, monkeypatch, code, attempts):
    from unittest.mock import Mock

    url = "https://example.test/model"
    monkeypatch.setattr(a, "ASSETS", {"model.pth": (url, "0"*64)})
    monkeypatch.setattr(a.time, "sleep", lambda _: None)
    opener = Mock(side_effect=[
        a.HTTPError(url, code, "error", {}, io.BytesIO()) for _ in range(attempts)
    ])
    with pytest.raises(RuntimeError, match=rf"model.pth.*attempt {attempts}/4.*{code}"):
        a.supply(tmp_path/"out", cache=tmp_path/"cache", opener=opener)
    assert opener.call_count == attempts
    assert not list((tmp_path/"cache").iterdir())
    assert not list((tmp_path/"out").iterdir())


def test_reinstall_reuses_first_verified_asset_after_second_fails(tmp_path, monkeypatch):
    from unittest.mock import Mock
    assets = {name: ("https://example.test/"+name, hashlib.sha256(name.encode()).hexdigest())
              for name in ("first","second")}
    monkeypatch.setattr(a, "ASSETS", assets)
    monkeypatch.setattr(a.time, "sleep", lambda _: None)
    opener = Mock(side_effect=[io.BytesIO(b"first")] + [
        a.HTTPError("https://example.test/second?token=secret", 502, "error", {}, io.BytesIO())
        for _ in range(4)] + [io.BytesIO(b"second")])
    logs = []
    with pytest.raises(RuntimeError):
        a.supply(tmp_path/"out", cache=tmp_path/"cache", opener=opener, log=logs.append)
    assert "host=" in logs[-1] and "role=pilot stage=model-download" in logs[-1]
    report = next(tmp_path.glob("elesim-model-failed-*.log"))
    assert "attempt 4/4" in report.read_text() and "secret" not in report.read_text()
    a.supply(tmp_path/"new", cache=tmp_path/"cache", opener=opener)
    assert opener.call_count == 6 and opener.call_args.args[0].endswith("second")
    assert (tmp_path/"new/first").read_bytes() == b"first"
