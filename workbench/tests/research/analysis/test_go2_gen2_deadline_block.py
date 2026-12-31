"""First-block provenance and accounting. No Sim or changes to archived captures."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from workbench.research.analysis import go2_gen2_deadline_block as study


def test_exact_kit_inventory_and_fixed_total_cost():
    kits = [study._kit_name(seed,i) for seed in study.SEEDS for i in range(6)]
    assert len(set(kits))==12
    assert kits[0]=="v2-fit9961u0" and kits[5]=="v2-fit9971u5"
    assert kits[-1]=="v2-fit9972u5"
    assert sum(x.budget for x in study.UPDATES)*4==307200


def test_server_paths_only_relocate_under_archive(tmp_path):
    root = tmp_path.resolve()
    for name in ("go2-gen2-v2","go2-gen2-v2-field413"):
        assert study._local(root,study.SERVER/name/"kit/test")==root/"kit/test"
    for bad in ("/tmp/kit","/x/go2-gen2-v2/a","../x",study.SERVER/"go2-gen2-v2/../escape"):
        with pytest.raises(ValueError):
            study._local(root,bad,root)
    (root/"data").symlink_to(root/"other")
    with pytest.raises(ValueError):
        study._local(root,"data",root)


def test_relative_manifest_and_corrupt_signed_file(tmp_path):
    path = tmp_path/"job.json"
    path.write_bytes(b"{}")
    signature = sha256(path.read_bytes()).hexdigest()
    marks = tmp_path/"review.ok"
    marks.write_text(f"{signature}  ./job.json\n")
    assert study._marks(tmp_path,marks)=={path:signature}
    path.write_text("changed")
    with pytest.raises(ValueError,match="changed digest"):
        study._marks(tmp_path,marks)


def test_partial_skips_missing_prefix_but_not_invalid_signature(tmp_path):
    with pytest.raises(FileNotFoundError):
        study.report(tmp_path)
    partial = study.report(tmp_path,partial=True)
    assert not partial["complete"] and partial["updates"]==partial["ticks"]==0
    assert len(partial["missing"])==2
    task = tmp_path/"v2-deadline968/v2-fit9961u0"
    task.mkdir(parents=True)
    (task/"job.json").write_bytes(b"{}")
    (task/"result.json").write_text(json.dumps(dict(code=0,state="verified",request="f"*64)))
    with pytest.raises(ValueError,match="changed digest"):
        study.report(tmp_path,partial=True)


def test_unpaired_kit_never_enters_report(tmp_path,monkeypatch):
    def fake_context(root,seed,u):
        return {}

    def fake_branch(root,ctx,seed,u,tag,previous):
        if tag.startswith("nom"):
            raise FileNotFoundError(2,"missing",str(root/"raw.npz"))
        return {"branch":tag},None

    monkeypatch.setattr(study,"_context",fake_context)
    monkeypatch.setattr(study,"_branch",fake_branch)
    partial = study.report(tmp_path,partial=True)
    assert partial["results"]==[] and partial["ticks"]==0 and not partial["complete"]
    output = tmp_path/"evidence"
    study.publish(output,partial)
    study.publish(output,partial)
    assert "부분 검산" in (output/"block.md").read_text()
    with pytest.raises(ValueError,match="existing different"):
        study.publish(output,dict(partial,ticks=123))
    assert json.loads((output/"block.json").read_text())["ticks"]==0


def _budget():
    stats = np.zeros((7,4))
    stats[1] = [3,0,0,.001]
    stats[2] = [6,0,0,.002]
    item = dict(steps=10,horizon=10,channels=[1,2],early=0,primary=True,budget_cut=False,
                roll_deg=3.,pitch_deg=4.,reward=5.,fault="")
    return [item,dict(item,steps=6,fault="body_envelope"),
            dict(item,primary=False,steps=4,budget_cut=True,early=1)],stats


def test_reserve_only_restores_spent_ticks_and_counts_reversal_options():
    rows,stats = _budget()
    result = study._statistics(rows,stats,20)
    assert result["steps"]==20 and result["reserve_ticks"]==4 and result["cuts"]==1
    assert result["early_runs"]==result["early"]==1
    assert result["channels"]==[3,6] and result["faults"]=={"body_envelope":1}


@pytest.mark.parametrize("field",["truncated","frozen","count","kl","budget","reserve"])
def test_no_silent_budget_or_update_relaxation(field):
    rows,stats = _budget()
    if field=="truncated":
        rows[-1]["budget_cut"] = False
    elif field=="frozen":
        stats[4,1] = 1.
    elif field=="count":
        stats[1,0] = 2
    elif field=="kl":
        stats[2,3] = .0243
    elif field=="budget":
        rows[0]["steps"] = 9
    else:
        rows[-1]["primary"] = True
    with pytest.raises(ValueError):
        study._statistics(rows,stats,20)


def test_replay_one_of_each_public_format_if_attached():
    root = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    if not (root/"v2-fit9961u0/paired.json").is_file():
        pytest.skip("optional 996 archive unavailable")
    ctx = study._context(root,226101,0)
    parent = root/"jobs-brake780-dr226101/optimized/work/trials/results/dr226101-v10.npz"
    dr,nom = [study._branch(root,ctx,226101,0,tag,(parent,study.V10[226101]))[0]
              for tag in ("dr226101","nom226101")]
    assert dr["split"] and not nom["split"]
    assert dr["steps"]==nom["steps"]==10880
    assert dr["runs"]==nom["runs"]==16 and nom["trials"]==[study.REUSED]
    assert dr["child"]!=nom["child"] and dr["parent"]==nom["parent"]
