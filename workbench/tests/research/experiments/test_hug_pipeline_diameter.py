"""CPU contracts for calibrated diameter studies. No physics success is inferred."""
import json
from pathlib import Path
from types import SimpleNamespace
import shutil

import numpy as np
import pytest

from workbench.research.experiments.hug_c import fixture, prepare
from workbench.research.experiments.hug_c.configure import DEFAULTS, load_mechanism
from workbench.research.experiments.hug_c.control import action_rates, command_bounds
from workbench.research.experiments.hug_pipeline import contracts, planning, verified_stop
from workbench.research.experiments.hug_pipeline.__main__ import main
from workbench.research.experiments.hug_reverse_ga import motion_budget, search
from workbench.tests.research.experiments.hug_c_fixtures import synthetic_mapper


def test_d100_profile_uses_active_jaws_and_current_bend_rate():
    settings = fixture.settings_for_replay(42)
    profile = fixture.profile(settings)
    assert settings["mass_kg"] == .3 and settings["height_m"] == 1.1
    assert profile["upper_mass_kg"] == pytest.approx(4.5, abs=1e-8)
    assert profile["model_sha256"] == contracts.sha(fixture.URDF)
    assert profile["body_mode"] == "fixed" and profile["claw_target_m"] == 0.
    assert profile["friction"] == dict(arm=.5, feet=.8, floor=.01)
    assert (profile["stand_kp"], profile["stand_kv"]) == (90., 6.)
    assert profile["substeps"] == 4 and profile["dt_s"] == .01
    assert action_rates(settings) / settings["action_ticks"] == pytest.approx(
        [.0005, .01, .0028776988706882512, .0028776988706882512])
    assert "fixture" not in contracts.shared(DEFAULTS)
    with pytest.raises(ValueError, match="fixture"):
        fixture.profile(DEFAULTS)


def test_restore_reapplies_open_claws_and_legs_without_teleport():
    from workbench.research.experiments.hug_reverse_ga.physics import restore_leg_hold
    calls = []
    target = SimpleNamespace(expand=lambda n, width: SimpleNamespace(contiguous=lambda: n))
    robot = SimpleNamespace(control_dofs_position=lambda pose, **kw: calls.append((pose,kw)))
    scene = SimpleNamespace(fixture={}, support_target=target, n_envs=6,
                            support_dofs=tuple(range(14)), robot=robot)
    restore_leg_hold(SimpleNamespace(scene=scene), [1, 4])
    assert calls == [(2, dict(dofs_idx_local=scene.support_dofs, envs_idx=[1, 4]))]


@pytest.mark.skipif(shutil.which("node") is None, reason="Mapper requires Node")
def test_prescribed_non_grid_branch_is_screened_and_preserved(tmp_path):
    mapper = tmp_path / "mapper.html"
    extra = "{x:q3-20,y:200-q4,mu:.35,kind:'side',branch:1},"
    mapper.write_text(synthetic_mapper().replace("candidates:[{x:", "candidates:["+extra+"{x:"))
    vertices = tmp_path / "vertices.json"
    prescribed = [dict(q_deg=[-12.875,-20.5], xy_mm=[-32.875,220.5],
                       feature="side", root=1), [-6.,-18.], [-6.,-9.]]
    contracts.save(vertices, prescribed)
    root = tmp_path / "plan"
    assert main(["plan","--mapper",str(mapper),"--diameter","150","--output",str(root),
                 "--d100-physics","--compact","--guided-ga","--vertices",str(vertices),
                 "--verified-stop","--validation","2","--test","3"]) == 0
    plan = contracts.load_study(root)
    assert plan["budgets"]["max_reselections"] == 1 and plan["verified_stop"]
    catalog = json.loads((root / "catalog.json").read_text())
    assert len(catalog["rows"]) == 3 and catalog["rows"][0]["root"] == 1
    report = tmp_path / "mock-screen.json"
    rows = [dict(r, static_ready=True, home_passed=True, wrap_admitted=True) for r in catalog["rows"]]
    record = dict(schema="elesim-c-hug-catalog-preflight",schema_version=4,source=catalog["source"],
                  diameter_mm=150.,step_deg=1.,mu_max=.4,simulation_context=plan["shared_context"],results=rows)
    contracts.save(report, record)
    pilot,cases = planning.choose(root, plan, [], report)
    assert pilot["selection"]["coverage_denominator"] is None
    assert [c["split"] for c in cases] == ["train"]*3+["validation"]*2+["test"]*3
    assert cases[0]["object_xyz_m"] == pytest.approx([.2115+.2205,.032875,.55])
    reverse = planning.reverse_plan(plan,cases[0],tmp_path / "reverse",root / "mapper.html")
    assert reverse["compact"] and reverse["guided_ga"]
    assert reverse["solutions"][0]["mu_min"] == .35  # Preserve the specified non-minimum root.
    assert reverse["cases"][0]["root"] == 1
    assert reverse["cases"][0]["goal_command"][2:] == pytest.approx(
        np.deg2rad(prescribed[0]["q_deg"])/5)
    for change in (dict(root=-1), dict(home_passed=False), dict(wrap_admitted=False), dict(static_ready=False)):
        altered = [dict(rows[0],**change),*rows[1:]]
        contracts.save(report, dict(record,results=altered))
        with pytest.raises(ValueError, match="physical Home or Wrap"):
            planning.choose(root,plan,[],report)
    with pytest.raises(ValueError, match="reselection"):
        planning.choose(root,plan,[cases[0]["q_deg"]],report)
    contracts.save(root / "catalog.json", {})
    with pytest.raises(ValueError, match="mismatch"):
        contracts.load_study(root)


@pytest.mark.parametrize("damage",["wrong_xy","wrong_diameter","degenerate","missing_root"])
def test_prescribed_vertices_fail_closed(monkeypatch,damage):
    row = dict(q_deg=[-30.,-140.],xy_mm=[-120.,240.],root=-1,feature="side",diameter_mm=150)
    points = [row.copy(),[-20.,-130.],[-20.,-150.]]
    if damage == "wrong_xy":
        points[0]["xy_mm"] = [-120.1,240.]
    elif damage == "wrong_diameter":
        points[0]["diameter_mm"] = 100
    elif damage == "degenerate":
        points[1] = points[2]
    else:
        points[0].pop("root")
    monkeypatch.setattr(prepare,"evaluate",lambda *a,**kw: [row]*3)
    with pytest.raises(ValueError):
        prepare.prescribed_rows("",150,.4,points)


def test_guided_ga_limits_and_batched_decode_match_scalar_recurrence():
    settings = fixture.settings_for_replay(42)
    lower,upper = command_bounds(settings)
    rates = action_rates(settings)/settings["action_ticks"]
    start = np.r_[0.,-np.pi/2,np.deg2rad([-33.875,-145.])/5]
    home = np.array(load_mechanism().presets["home"])
    rng = np.random.default_rng(42)
    genomes = search.seed_population(16,6,start,home,lower,upper,rng)
    initial = genomes.copy()
    search.seed_release_schedules(genomes,start,home,lower,upper,rng)
    np.testing.assert_array_equal(initial[[0,13,14,15]],genomes[[0,13,14,15]])
    paths = search.decode(genomes,start,home,lower,upper,rates,2000)
    guided = paths[1:13]
    assert np.all(np.diff(guided[:,:,1],axis=1) >= -1e-12)
    assert np.all(abs(np.diff(guided,axis=1)) <= rates+1e-12)
    assert np.allclose(guided[:,-1],home)
    travel = motion_budget.increment(guided[:,1:],guided[:,:-1]).sum(1)
    assert not motion_budget.exceeded(travel).any()
    # Independent scalar recurrence, including the slew limit at a knot.
    for lane in [1, 15]:
        genome = genomes[lane]
        points = np.vstack((start,lower+genome[:-1,:4]*(upper-lower),home))
        times = np.r_[0.,np.cumsum(np.r_[.05+genome[:-1,4],1.])]
        times *= (1+genome[-1,4]*1999)/times[-1]
        expected = [start]
        for tick in range(1,2001):
            target = np.array([np.interp(tick,times,axis) for axis in points.T])
            expected.append(expected[-1]+np.clip(target-expected[-1],-rates,rates))
        np.testing.assert_array_equal(paths[lane],expected)


@pytest.mark.parametrize("enabled,ready,history,result",[
    (False,True,[True]*4,False), (True,False,[True]*4,False),
    (True,True,[True]*3,False), (True,True,[False,False,True,True],False),
    (True,True,[False,True,True,True],True)])
def test_stop_requires_complete_nominal_window(enabled,ready,history,result):
    schedule = SimpleNamespace(options=dict(window=4,advance_at=.7),nominal_outcomes=history,
                               nominal_ready=ready,nominal_enabled=enabled)
    assert verified_stop.eligible(schedule) is result


@pytest.mark.parametrize("outcome",["passed","failed","missing","incomplete","scripted","wrong_case","execution_error"])
def test_stop_checks_three_fresh_trials(tmp_path,monkeypatch,outcome):
    case = dict(case_id="a")
    def worker(args,**kw):
        job = json.loads(Path(args[-1]).read_text())
        assert job["kind"] == "policy"
        directory = Path(job["output"])
        directory.mkdir()
        accepted = outcome != "failed"
        row = dict(case_id="a",scripted_prefix=outcome=="scripted",policy_execution=True,
                   accepted=accepted,fault=False,wrong_face=False,
                   linear=dict(at_target=True,budget_exceeded=False),final_hold_ticks=500,
                   hold_contact_fraction=.85,maximum_hold_slip_m=.009)
        for i in range(1,4):
            if i == 3 and outcome == "missing":
                continue
            (directory / f"rollout-{i}.npz").touch()
        report = dict(accepted=accepted,case_sha256=contracts.canonical(case) if outcome!="wrong_case" else "",
                      nominal_home=True,repetitions=3,results=[row]*(2 if outcome=="incomplete" else 3))
        if outcome == "execution_error":
            report = dict(accepted=False,status="execution_error")
        contracts.save(job["result"],report)
        return SimpleNamespace(returncode=0 if report["accepted"] else 1)
    monkeypatch.setattr(verified_stop.subprocess,"run",worker)
    args = (tmp_path,tmp_path,dict(case=case,settings=DEFAULTS),"policy",tmp_path / "policy.npz")
    if outcome in ("passed","failed"):
        assert verified_stop.run_trial(*args) is (outcome=="passed")
    else:
        with pytest.raises(RuntimeError,match="evidence"):
            verified_stop.run_trial(*args)
