"""Reject missing, forged or misdirected acquisition files after relocation."""
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def reader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.analysis import go2_gen2_deadline_rail_crossover
    return go2_gen2_deadline_rail_crossover


@pytest.mark.parametrize("damage", ["missing","duplicate","outside","modified"])
def test_rail_relocation(tmp_path,reader,damage):
    remote=reader.rail.binding.MOUNT
    kit=tmp_path/"v2-rail12361"
    top=tmp_path/"v2-raw1234"
    job="teacher12361d2h"
    rows=[]
    for root,source,paths in [
        (kit,remote.with_name("go2-gen2-v2")/kit.name,["files.sha256","collection.json"]),
        (top/("jobs-"+job),remote/("jobs-"+job),["state.json","optimized/manifest.json",
           *["optimized/work/trials/"+p for p in ("receipt.json","engine.json","engine-audit.json","results/a.npz")]])
    ]:
        for name in paths:
            path=root/name
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes(name.encode())
            rows.append(f"{sha256(name.encode()).hexdigest()}  {source/name}")
    review=kit/"review.ok"
    review.write_text("\n".join(rows))
    reader.archived_files(kit,top,job,{"a.npz"})
    if damage=="missing":
        rows.pop()
    elif damage=="duplicate":
        rows.append(rows[0])
    elif damage=="outside":
        rows[0]=rows[0].replace("/files.sha256","/../files.sha256")
    else:
        (kit/"collection.json").write_text("changed")
    review.write_text("\n".join(rows))
    with pytest.raises(ValueError):
        reader.archived_files(kit,top,job,{"a.npz"})
