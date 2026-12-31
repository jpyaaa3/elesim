import hashlib
import zipfile

import pytest

from workbench.research.support.go2_study_reclaim import replicas


def make(folder):
    (folder/'logs').mkdir(parents=True)
    (folder/'results').mkdir()
    (folder/'logs/queue').write_text('START ab01 clock\nEND ab01 0 clock\n')
    lines=[]
    for name,fields in [('a',('rows','write','case')),('a.credit',('reward','empty')),
                        ('dr-v2',('actor','critic')),('stand',('feet',))]:
        file=folder/'results'/(name+'.npz')
        with zipfile.ZipFile(file,'w') as archive:
            for field in fields:
                archive.writestr(field+'.npy',b'123')
        lines.append(hashlib.sha256(file.read_bytes()).hexdigest()+'  results/'+file.name+'\n')
    (folder/'logs/ab01.outputs').write_text(''.join(lines))


def test_only_archived_trajectories(tmp_path):
    folder=tmp_path/'ab01'
    make(folder)
    assert set(replicas(folder)['files'])=={'results/a.npz','results/a.credit.npz'}
    (folder/'logs/queue').write_text('START ab01 clock\n')
    assert replicas(folder) is None


def test_wrong_checkpoint_or_symlink_prevents_release(tmp_path):
    folder=tmp_path/'ab01'
    make(folder)
    src=folder/'results/dr-v2.npz'
    target=tmp_path/'saved'
    src.rename(target)
    src.symlink_to(target)
    with pytest.raises(ValueError):
        replicas(folder)
    src.unlink()
    src.write_bytes(b'bad')
    with pytest.raises(ValueError):
        replicas(folder)


def test_remote_replica_cleanup_in_temporary_home(tmp_path,monkeypatch,capsys):
    import json
    from pathlib import Path
    from workbench.research.support.go2_study_reclaim import REMOTE

    monkeypatch.setenv("HOME",str(tmp_path))
    folder=tmp_path/"ws/newsim/diagnostics/go2-repair-robust-1216g1/ab01"
    make(folder)
    record=replicas(folder)
    assert Path.home()==tmp_path

    def run(apply=True):
        exec(REMOTE,{"jobs":{"ab01":record},"apply":apply})
        return json.loads(capsys.readouterr().out)

    trajectory=folder/"results/a.npz"
    credit=folder/"results/a.credit.npz"
    assert run(False)["files"]==2
    assert trajectory.exists() and credit.exists()
    saved=trajectory.read_bytes()
    trajectory.write_bytes(b'changed')
    assert run()["bad"]==["results/a.npz"]
    assert credit.exists()
    trajectory.write_bytes(saved)
    extra=folder/"results/foreign.npz"
    extra.write_bytes(saved)
    assert run()["files"]==2
    assert not credit.exists() and not trajectory.exists()
    assert run()["files"]==0
    assert {p.name for p in (folder/"results").iterdir()}=={"stand.npz","dr-v2.npz","foreign.npz"}
