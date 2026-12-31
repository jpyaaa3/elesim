"""Physical accounting before a new field registration, using synthetic inputs."""
from copy import deepcopy
import json

import pytest

from workbench.research.analysis import go2_gen2_surface_exclusions as ledger
from workbench.research.analysis.go2_robust_acceptance_registry import fingerprint
from workbench.research.support.go2_gen2_stage_two_development import scene_id


def _records(branch):
    cases = [dict(key="WQ", n=350+i, gen2_surface=dict(normal=[1, 0], before=.65, after=.65, offset_m=0))
             for i in range(8)]
    rows = []
    for i, c in enumerate(cases+cases[:4]):
        source = ledger._nominal(c) if branch.startswith("nom") else c
        for sign in (1, -1):
            rows.append(dict(source, name=str(i)+"-"+str(sign), scene=scene_id(source),
                             branch=branch, pair_index=i, robust=dict(sign=sign, noise=str(i))))
    return rows, cases


@pytest.mark.parametrize("branch", ["nom226101", "dr226102"])
def test_count_primary_only_but_verify_every_replacement(branch):
    rows, cases = _records(branch)
    assert ledger._series(rows, cases, branch) == [x["scene"] for x in rows[:16:2]]
    with pytest.raises(ValueError, match="missing"):
        ledger._series(rows[:-1], cases, branch)
    for mutation in ({"branch": "other"}, {"pair_index": 0}, {"key": "SQ"},
                     {"robust": dict(sign=1, noise="11")}, {"robust": dict(sign=-1, noise="bad")}):
        changed = deepcopy(rows)
        changed[-1].update(mutation)
        with pytest.raises(ValueError):
            ledger._series(changed, cases, branch)


def test_nominal_inventory_rejects_unchanged_domain():
    rows, cases = _records("dr226101")
    for r in rows:
        r.update(branch="nom226101")
    with pytest.raises(ValueError, match="physical"):
        ledger._series(rows, cases, "nom226101")


def test_disclosed_batches_cannot_reenter_after_replacement():
    old = {str(i): list(range(i*8, i*8+8)) for i in range(5)}
    replaced = {k: dict(old_sha256=k, new_sha256=k+"new") for k in old}
    data = dict(history=dict(regression=old), exposed=list(range(40)),
                splits={"A": {k: k+"new" for k in old}}, reseal=dict(replaced=replaced))
    ledger._check_replaced(data, [41])
    with pytest.raises(ValueError, match="disclosed"):
        ledger._check_replaced(data, [39])
    data["exposed"].pop()
    with pytest.raises(ValueError, match="disclosed"):
        ledger._check_replaced(data, [41])
    replaced["0"]["new_sha256"] = "unrelated"
    with pytest.raises(ValueError, match="replacement evidence"):
        ledger._check_replaced(data, [41])


@pytest.mark.parametrize("study,screen_name,cert_name,constant", [
    ("first248", "v2-screen284", "v2-cert271", "SCREEN"),
    ("joint413", "v2-screen429", "v2-cert426", "JOINT_SCREEN"),
    ("buffer370", "v2-screen389", "v2-cert385", "BUFFER_SCREEN"),
])
@pytest.mark.parametrize("rejected", [
    {"observed_both_seeds": False}, {"screen_passed": False}, {"physical_runs": 863},
    {"executed": 95}, {"missing": 1}, {"public_only": False}, {"promote": True},
    {"scenes": ["same"]*96}
])
def test_incomplete_screen_does_not_read_field(tmp_path, monkeypatch, rejected, study,
                                             screen_name, cert_name, constant):
    screen = tmp_path/screen_name
    screen.mkdir()
    (screen/"run.rc").write_text("0")
    def receipt(p, names):
        p.write_text("".join(f"{fingerprint(screen/n)}  {n}\n" for n in names))
        return fingerprint(p)
    cert = tmp_path/cert_name
    cert.mkdir()
    (cert/"review.ok").write_text("cpu")
    pin = receipt(screen/"preflight.ok", ["run.rc"])
    monkeypatch.setattr(ledger, constant, pin)
    report = dict(observed_both_seeds=True, screen_passed=True, physical_runs=864, executed=96,
                  scenes=[str(i) for i in range(96)], replay=fingerprint(cert/"review.ok"), missing=0,
                  public_only=True, promote=False)
    report.update(rejected)
    (screen/"screen.json").write_text(json.dumps(report))
    pin = receipt(screen/"review.ok", ["screen.json", f"../{cert_name}/review.ok"])
    with pytest.raises(ValueError, match="complete public screen"):
        ledger.exclusions(tmp_path, keep_pin="0"*64, screen_pin=pin, brake=study)
