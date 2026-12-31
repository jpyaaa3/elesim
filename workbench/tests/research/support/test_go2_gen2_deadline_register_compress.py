"""Only allow registered follow-up studies and their reproduced 1206 controls."""
from copy import deepcopy
from pathlib import Path

import pytest

from workbench.research.support import go2_gen2_deadline_migration as migration
from workbench.research.support import go2_gen2_deadline_panels as panels
from workbench.research.support import go2_gen2_deadline_register_compress as compress
from workbench.research.support import go2_gen2_deadline_register_retention as retention
from workbench.research.support import go2_gen2_deadline_register_onset as onset
from workbench.research.support import go2_gen2_deadline_register_receive as receive
from workbench.research.support import go2_gen2_deadline_register_pick as pick
from workbench.research.support import go2_gen2_deadline_register_moment as moment

fit = panels.fit


def write_request(kit, spec):
    kit.mkdir()
    fit.store(kit/"request.json", spec)
    fit.marks(kit/"files.sha256", [kit/"request.json"])
    return kit


@pytest.mark.parametrize("series,study,registry,parent,suffix", [
    *((series,study+sign,registry,parent,seed+code)
      for series,study,registry,parent in (("1218","compress",compress,migration.compress_reference),
                                           ("1225","retention",retention,migration.retention_reference))
      for seed in ("1","2") for code,sign in (("1","-plus"),("2","-minus"))),
    *(("1227","onset-flat",onset,migration.onset_reference,suffix) for suffix in ("11","21")),
    *(("1231","receive-"+direction,receive,migration.receive_reference,seed+code)
      for seed in ("1","2") for code,direction in (("1","down"),("2","up"))),
    *(("1232","lateral-pick",pick,migration.pick_reference,suffix) for suffix in ("11","21")),
    *(("1233","moment-"+direction,moment,migration.moment_reference,seed+code)
      for seed in ("1","2") for code,direction in (("1","damp"),("2","reverse"))),
])
def test_signed_probe_reuses_only_the_matching_parent(tmp_path, monkeypatch, suffix,
                                                     series, study, registry, parent):
    number = series+suffix
    assert number in registry.ORDER
    monkeypatch.setenv("GO2_BOARD", "1")
    spec = migration.spec(number)
    assert spec == dict(seed=226100+int(number[4]), board=1, roles="reference",
                        study=study,
                        groups={f"control{number}b0":"m2-weak",f"control{number}b1":"m2-new"})
    kit = write_request(tmp_path/("v2-control"+number),spec)
    assert panels.request(kit) == spec
    assert all(migration.bench.TRIAL.fullmatch(name) for name in spec["groups"])
    assert panels.selection.rehosted(kit,{}) and panels.selection.rehosted(tmp_path,spec)
    monkeypatch.setattr(migration,"span_reference",lambda base,n: migration.SPAN_PARENTS[n][0])
    assert parent(tmp_path,number)=="v2-control1206"+number[4]+"0"
    with pytest.raises(ValueError):
        migration.lead_reference(tmp_path,number)
    launcher = tmp_path/"v2-pitch1035g1"
    queue = tmp_path/"v2-deadline968"/launcher.name
    queue.mkdir(parents=True)
    launcher.mkdir()
    (launcher/"run.sh").write_text("set -eu\njobs=(prior)\nids=()\n")
    pin = fit.marks(launcher/"files.sha256", [launcher/"run.sh"])
    fit.store(queue/"job.json", dict(gpu=1,uuid=migration.bench.GPU,trials=["prior"],pin=pin))
    script = registry.launcher(tmp_path, "1"*64, "2"*64, dict(spec=spec))
    assert "jobs=("+" ".join(spec["groups"])+")" in script
    assert "v2-frozen"+series in script and "GO2_REHOST_INPUTS="+"2"*64 in script


@pytest.mark.parametrize("number", ["121810","121800","121820","121831","121813","121811b0","121711",
                                    "122510","122500","122520","122531","122513","122511b0","122411",
                                    "122710","122720","122712","122722","122731","122711b0",
                                    "123110","123100","123120","123131","123113","123111b0","123011",
                                    "123210","123220","123212","123222","123231","123211b0",
                                    "123310","123300","123320","123331","123313","123311b0"])
def test_no_extra_jobs(number):
    with pytest.raises(ValueError):
        migration.spec(number)
    assert not migration.bench.TRIAL.fullmatch("control"+number+"b0")


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="compress-minus"),
    dict(study="swing-plus"),dict(study="lead-plus"),dict(groups=migration.spec("121611")["groups"]),
    dict(groups={"control121811b0":"m2-new","control121811b1":"m2-weak"}),
])
def test_change_to_any_admission_dimension_fails(tmp_path,monkeypatch,change):
    monkeypatch.setenv("GO2_BOARD",str(change.get("board",1)))
    current = migration.spec("121811") | change
    kit = write_request(tmp_path/"v2-control121811",current)
    with pytest.raises(ValueError):
        panels.request(kit)


@pytest.mark.parametrize("number,registry,extra", [
    *((n,compress,"go2_gen2_deadline_compress.py") for n in compress.ORDER),
    *((n,retention,"go2_gen2_deadline_hind_retention.py") for n in retention.ORDER),
    *((n,onset,"go2_gen2_deadline_onset.py") for n in onset.ORDER),
    *((n,receive,"go2_gen2_deadline_hind_receive.py") for n in receive.ORDER),
    *((n,pick,"go2_gen2_deadline_lateral_pick.py") for n in pick.ORDER),
    *((n,moment,"go2_gen2_deadline_support_moment.py") for n in moment.ORDER),
])
def test_signed_worker_bytes_on_exposed_v10_panels(tmp_path, number, registry, extra, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]/"payload/runtime/docker/sim/app"))
    from workbench.research.support.go2_gen2_deadline_training_selection import V10
    root = Path(__file__).resolve().parents[3]/"evidence/generated/go2-gen2-1222g1/inc235/bound320"
    spec = migration.spec(number)
    seed = spec["seed"]
    tag = f"dr{seed}"
    old = "1206"+number[4:]
    template = root/"v2-dev994"/tag/"worker"
    actor = root/f"jobs-brake780-{tag}/optimized/work/trials/results/{tag}-v10.npz"
    frozen = root/"v2-frozen1206/inputs.json"
    auth = root/f"v2-control{old}/control{old}b0.auth.json"
    source = root/"v2-qualification1182"
    if not all(path.exists() for path in (template, actor, frozen, auth, source)):
        pytest.skip("archived public v10 trial and input bindings unavailable")
    assert fit.pin(frozen) == registry.PARENT
    signed = fit.read(frozen)["jobs"][old]
    remote = fit.read(auth)["parents"][tag+"_v10"]
    actors = [dict(checkpoint=actor, pin=V10[seed], remote=remote, variant="actor")]
    rows = {name:fit.read(source/(name+".json")) for name in registry.PANELS}
    def inputs(base, study):
        assert base == root and study == panels.PUBLIC_REGRESSION
        return rows
    public = panels.inputs
    monkeypatch.setattr(panels, "inputs", inputs)
    assert public(root,spec["study"]) == rows
    custom = panels.carrier(root,spec["study"])
    panels.stage(template,tmp_path,rows,actors,custom)
    role = fit.read(tmp_path/"role.json")
    code = panels.compare_code(tmp_path,role,template,custom)
    job = dict(code=code, modules=role["modules"], spec=spec, reference=signed["reference"],
               plans=role["pins"]["panels"], inputs=role["inputs"])
    registry.compare(job,signed)
    keys = ["go2_gen2_phase_worker.py","go2_gen2_deadline_swing_pulse.py","go2_robust_control.py",extra]
    if registry is onset:
        ramp = root/"v2-frozen1200/inputs.json"
        assert fit.pin(ramp) == onset.RAMP_INPUTS
        prior = fit.read(ramp)["jobs"]["1200"+number[4]+"0"]
        assert "go2_gen2_deadline_swing_pulse.py" not in role["modules"]
        onset.compare_ramp(job,prior)
        keys.append("go2_gen2_deadline_load_ramp.py")
    if registry is receive:
        keys.append("go2_gen2_deadline_hind_retention.py")
        assert "go2_gen2_deadline_hind_retention.py" not in role["modules"]
    if registry is moment:
        assert set(role["modules"]) == set(signed["modules"]) | {extra}
        keys.extend(["go2_gen2_deadline_hind_receive.py","go2_gen2_deadline_moment.py"])
    if registry is pick:
        controls = fit.read(frozen)["jobs"]
        control = controls["1206"+number[4]+"0"]
        pick.compare_control(job,control)
        with pytest.raises(ValueError):
            pick.compare_control(job,controls["120620" if number[4]=="1" else "120610"])
        assert set(role["modules"]) == set(control["modules"]) | {extra}
        keys.extend(["go2_gen2_deadline_hind_receive.py","go2_gen2_deadline_load_ramp.py"])
    for key in keys:
        changed = deepcopy(job)
        changed["modules"][key] = "other"
        with pytest.raises(ValueError):
            registry.compare(changed,signed)
        if registry is onset:
            with pytest.raises(ValueError):
                onset.compare_ramp(changed,prior)
        if registry is pick and key != pick.PHASE:
            with pytest.raises(ValueError):
                pick.compare_control(changed,control)
    other = "1206"+number[4]+("2" if number[5]=="1" else "1")
    with pytest.raises(ValueError):
        registry.compare(job,fit.read(frozen)["jobs"][other])


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="retention-minus"),
    dict(study="retain"), dict(study="compress-plus"), dict(groups=migration.spec("121811")["groups"]),
    dict(groups={"control122511b0":"m2-new","control122511b1":"m2-weak"}),
])
def test_hind_retention_is_not_m1_or_compression(tmp_path,monkeypatch,change):
    monkeypatch.setenv("GO2_BOARD",str(change.get("board",1)))
    current = migration.spec("122511") | change
    kit = write_request(tmp_path/"v2-control122511",current)
    with pytest.raises(ValueError):
        panels.request(kit)


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="load-ramp"),
    dict(study="retention-plus"), dict(groups=migration.spec("120611")["groups"]),
    dict(groups={"control122711b0":"m2-new","control122711b1":"m2-weak"}),
])
def test_onset_is_one_probe_per_seed(tmp_path,monkeypatch,change):
    assert onset.ORDER == ("122711","122721")
    monkeypatch.setenv("GO2_BOARD",str(change.get("board",1)))
    kit = write_request(tmp_path/"v2-control122711",migration.spec("122711") | change)
    with pytest.raises(ValueError):
        panels.request(kit)


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="receive-up"),
    dict(study="retention-plus"), dict(study="onset-flat"), dict(groups=migration.spec("122511")["groups"]),
    dict(groups={"control123111b0":"m2-new","control123111b1":"m2-weak"}),
])
def test_receiving_leg_is_separate_from_retention(tmp_path,monkeypatch,change):
    assert receive.ORDER == ("123111","123112","123121","123122")
    monkeypatch.setenv("GO2_BOARD",str(change.get("board",1)))
    kit = write_request(tmp_path/"v2-control123111",migration.spec("123111") | change)
    with pytest.raises(ValueError):
        panels.request(kit)
    with pytest.raises(ValueError):
        migration.receive_reference(tmp_path,"122511")
    with pytest.raises(ValueError):
        migration.retention_reference(tmp_path,"123111")


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="receive-down"),
    dict(study="onset-flat"), dict(groups=migration.spec("123111")["groups"]),
    dict(groups={"control123211b0":"m2-new","control123211b1":"m2-weak"}),
])
def test_lateral_pick_is_one_reference_per_seed(tmp_path,monkeypatch,change):
    assert pick.ORDER == ("123211","123221")
    monkeypatch.setenv("GO2_BOARD",str(change.get("board",1)))
    kit = write_request(tmp_path/"v2-control123211",migration.spec("123211") | change)
    with pytest.raises(ValueError):
        panels.request(kit)
    with pytest.raises(ValueError):
        migration.pick_reference(tmp_path,"123111")
    with pytest.raises(ValueError):
        migration.receive_reference(tmp_path,"123211")


@pytest.mark.parametrize("change", [
    dict(board=2), dict(roles="controls"), dict(seed=226102), dict(study="moment-reverse"),
    dict(study="moment"), dict(study="receive-down"), dict(groups=migration.spec("123111")["groups"]),
    dict(groups={"control123311b0":"m2-new","control123311b1":"m2-weak"}),
])
def test_signed_support_moment_separate_from_moment_controls(tmp_path,monkeypatch,change):
    assert moment.ORDER == ("123311","123312","123321","123322")
    monkeypatch.setenv("GO2_BOARD",str(change.get("board",1)))
    kit = write_request(tmp_path/"v2-control123311",migration.spec("123311") | change)
    with pytest.raises(ValueError):
        panels.request(kit)
    with pytest.raises(ValueError):
        migration.moment_reference(tmp_path,"123111")
    with pytest.raises(ValueError):
        migration.receive_reference(tmp_path,"123311")
