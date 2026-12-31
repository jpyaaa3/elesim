import pytest

from workbench.research.support import go2_gen2_deadline_release as close


@pytest.mark.parametrize("offset", [-1, 1800])
def test_outside_window(tmp_path, monkeypatch, offset):
    monkeypatch.setattr(close.time, "time", lambda: close.supervisor.LIMIT[2]+offset)
    with pytest.raises(ValueError, match="outside"):
        close.inspect(tmp_path, release=True)
    assert not (tmp_path/"STOP2").exists()


@pytest.mark.parametrize("release", [False, True])
def test_scope(tmp_path, monkeypatch, release):
    lane = close.supervisor
    monkeypatch.setattr(close.time, "time", lambda: lane.LIMIT[2]+2)
    monkeypatch.setattr(lane, "verify_gpu", lambda gpu: None)
    calls = []

    def check(root, job, *, stop):
        calls.append((root, job["kit"], stop))
        return ["owned"]

    monkeypatch.setattr(lane, "resources", check)
    for gpu, kit in [(1, "v2-other"), (2, "v2-live"), (2, "v2-stale")]:
        folder = tmp_path/kit
        folder.mkdir()
        job = dict(gpu=gpu, uuid=lane.GPU[gpu], kit=kit, trials=["physical"])
        lane.save(folder/"job.json", job)
        pin = "changed" if kit == "v2-stale" else lane.pin(folder/"job.json")
        lane.save(folder/"intent.json", dict(request=pin))
    data = close.inspect(tmp_path, release=release)
    assert calls == [(tmp_path, "v2-live", release)]
    assert list(data["errors"]) == ["v2-stale"]
    assert data["active"] == {"v2-live": ["owned"]}
    assert (tmp_path/"STOP2").exists() == release
    assert not (tmp_path/"STOP1").exists()
