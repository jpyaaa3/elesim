"""Offline consistency checks. These do not establish GPU physical behavior."""
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from workbench.research.experiments import go2_compound_domains as d

ASSEMBLY = Path(__file__).resolve().parents[4] / "payload/data/models/assemblies/zed-mini"


def test_split_is_physical_and_controller_independent():
    development = d.domain_cases("B", "dev")
    final = d.domain_cases("B", "final")
    assert len(final) == len(development) == 96
    assert len(set(c["name"] for c in development + final)) == 192
    assert {(c["domain"], c["key"]) for c in final} == {(x,y) for x in d.DOMAINS for y in d.KEYS}
    for a,b,c in zip(development,final,d.domain_cases("D1", "final")):
        assert a["n"] == 280 and b["n"] == 350
        assert b["key"] == c["key"] and b["noise_seed"] == c["noise_seed"]
        assert json.loads(json.dumps(b)) == b
        if b["domain"] == "X1":
            assert b["mu"] == .93 and b["delay"] == 1 and b["pose"] == "capture"
        if b["domain"] == "X2":
            assert b["mu"] == 1.07 and b["push"] == .5 and b["dynamic"]
    with pytest.raises(ValueError):
        d.domain_cases("D1", "typo")


def test_certified_continuous_sweep_returns_to_home():
    case = d.domain_cases("B","final",keys=["WQ"],domains=["H2"])[0]
    assert case["arm_certificate"]["accepted"]
    assert case["arm_certificate"]["minimum_margin_m"] > 0.
    trajectory = np.array([d.arm_target(case,k) for k in range(351)])
    np.testing.assert_allclose(trajectory[[0,175,350]], [d.HOME,d.CAPTURE,d.HOME])
    np.testing.assert_allclose(trajectory,trajectory[::-1],atol=1e-12)
    assert np.max(abs(np.diff(trajectory,axis=0))) / .01 < 3.
    fraction = (trajectory-d.HOME)/(np.array(d.CAPTURE)-d.HOME)
    assert np.ptp(fraction,axis=1).max() < 1e-10
    assert fraction.min() >= -1e-12 and fraction.max() <= 1+1e-12


@pytest.mark.parametrize("domain,total,dx", [("H3",4.725,0.),("H4",4.5,.0076755597)])
def test_mass_and_inertia_model_is_private_and_consistent(tmp_path,domain,total,dx):
    original = d._hash(ASSEMBLY/"robot.physics.urdf")
    ab = SimpleNamespace(MODEL=ASSEMBLY,URDF_HASH=original)
    info = d.prepare_model(ab,{"domain":domain},tmp_path)
    try:
        assert info["upper_kg"] == pytest.approx(total)
        assert info["upper_com_dx_m"] == pytest.approx(dx)
        assert ab.MODEL != ASSEMBLY and info["robot_hash"] != original
        assert d._hash(ASSEMBLY/"robot.physics.urdf") == original
        assert d._hash(ab.MODEL/"robot.physics.urdf") == ab.URDF_HASH
        for path in ("robot.physics.urdf","arm.physics.urdf"):
            before = ET.parse(ASSEMBLY/path)
            after = ET.parse(ab.MODEL/path)
            for a,b in zip(before.findall("link"),after.findall("link")):
                assert a.get("name") == b.get("name")
                for old,new in zip(a.findall("collision"),b.findall("collision"),strict=True):
                    assert ET.tostring(old) == ET.tostring(new)
                factor = info["factors"].get(a.get("name"),1.)
                if a.find("inertial") is not None:
                    np.testing.assert_allclose(d._tensor(a)*factor,d._tensor(b))
                    assert a.find('inertial/origin').attrib == b.find('inertial/origin').attrib
        with pytest.raises(ValueError):
            d.prepare_model(ab,{"domain":domain},tmp_path)
    finally:
        ab.domain_tmp.cleanup()


@dataclass
class Sample:
    omega: np.ndarray
    stamp: int


def test_actor_delay_and_noise_do_not_leak_into_scoring():
    sensor = d.Sensor({"delay":2})
    raw = [Sample(np.zeros((1,3)),k) for k in range(6)]
    assert [sensor.observe(k,s).stamp for k,s in enumerate(raw)] == [0,0,0,1,2,3]
    with pytest.raises(ValueError):
        sensor.observe(7,raw[0])
    a,b = [d.Sensor(d.domain_cases(p,"final",keys=["SE"],domains=["P5"])[0]) for p in ["B","D1"]]
    for k,s in enumerate(raw):
        obs = a.observe(k,s)
        np.testing.assert_array_equal(obs.omega,b.observe(k,s).omega)
        np.testing.assert_array_equal(s.omega,np.zeros((1,3)))
        assert not np.array_equal(obs.omega,s.omega)


@pytest.mark.parametrize("key,sign", [("WQ",1),("SE",-1)])
def test_lateral_push_at_base_com_ten_ticks(key,sign):
    events = []
    robot = SimpleNamespace(get_links_mass=lambda:np.array([10.,9.5]),
                            get_link=lambda name:SimpleNamespace(idx_local=7),
                            apply_links_external_wrench=lambda **kwargs:events.append(kwargs))
    ab = SimpleNamespace(array=np.asarray,gs=SimpleNamespace(link_ref_frame=SimpleNamespace(link_COM=77)))
    trial = d.Domain({"push":.5,"key":key},(None,robot,None,None,None,None,None),ab)
    sample = SimpleNamespace(rot=Rotation.from_euler("z",[-90.],degrees=True))
    for k in range(90,121):
        trial.before_step(k,sample)
    force = trial.export()["domain_force"]
    np.testing.assert_array_equal(force[:,0],np.arange(100,110))
    assert len(events)==10
    for event in events:
        assert event["links_idx_local"]==[7] and event["ref"]==77
        np.testing.assert_allclose(event["force"],[[-sign*9.75,0,0]],atol=1e-10)


@pytest.mark.parametrize("axis,force", [("+x", [0., 10., 0.]), ("-x", [0., -10., 0.]),
                                        ("+y", [-10., 0., 0.]), ("-y", [10., 0., 0.])])
def test_training_impulse_direction_is_independent_of_command(axis, force):
    events = []
    robot = SimpleNamespace(get_links_mass=lambda: np.array([20.]),
                            get_link=lambda name: SimpleNamespace(idx_local=7),
                            apply_links_external_wrench=lambda **kw: events.append(kw))
    ab = SimpleNamespace(array=np.asarray, gs=SimpleNamespace(link_ref_frame=SimpleNamespace(link_COM=77)))
    sample = SimpleNamespace(rot=Rotation.from_euler("z", [-90.], degrees=True))
    for key in ("WQ", "SE"):
        case = dict(key=key, split="train", train_push_axis=axis, push=.5)
        trial = d.Domain(case, (None, robot, None, None, None, None, None), ab)
        for k in range(99, 111):
            trial.before_step(k, sample)
        observed = trial.export()["domain_force"]
        np.testing.assert_array_equal(observed[:, 0], np.arange(100, 110))
        np.testing.assert_allclose(observed[:, 1:], np.tile(force, (10, 1)), atol=1.e-10)
        case["split"] = "development"
        with pytest.raises(ValueError, match="Unregistered training impulse"):
            trial.before_step(100, sample)
    assert len(events) == 20


@pytest.mark.parametrize("domain,extra", [("H3",.225),("H4",0.)])
def test_live_mass_includes_inferred_calf_links_but_no_arm_mass_tolerance(tmp_path, domain, extra):
    original = d._hash(ASSEMBLY/"robot.physics.urdf")
    ab = SimpleNamespace(MODEL=ASSEMBLY,URDF_HASH=original)
    info = d.prepare_model(ab,{"domain":domain},tmp_path)
    try:
        assert info["expected_live_kg"] == pytest.approx(d.NOMINAL_LIVE_KG + extra)
        tree = ET.parse(ab.MODEL/"robot.physics.urdf")
        measured = d._masses(tree)
        unknown = {l.get("name") for l in tree.findall("link") if l.find("inertial/mass") is None}
        assert unknown == d.INFERRED and len(unknown)==8
        extra_mass = info["nominal_live_kg"] - info["nominal_urdf_kg"]
        measured.update(dict.fromkeys(unknown, extra_mass / len(unknown)))
        d._verify_mass(info,tree,measured)
        # A compensating edit keeping total mass constant must still fail.
        with pytest.raises(ValueError):
            d._verify_mass(info,tree,dict(measured,plate=measured["plate"]+.001,
                                         housing=measured["housing"]-.001))
        with pytest.raises(ValueError):
            d._verify_mass(info,tree,dict(measured,FL_calflower=0.))
    finally:
        ab.domain_tmp.cleanup()


def test_ideal_sweep_velocity_matches_command_increments():
    case = dict(dynamic=True,n=280)
    reg = d.Domain.__new__(d.Domain)
    reg.case = case
    v = np.array([reg.arm_velocity(k) for k in range(302)])
    target = np.array([d.arm_target(case,k) for k in range(302)])
    np.testing.assert_allclose(.01*v[1:],np.diff(target,axis=0),atol=1e-12)
    assert not v[0].any() and not v[281:].any()
    reg.probe_path = target[:3]
    np.testing.assert_allclose(.01 * reg.arm_velocity(2), target[2] - target[1], atol=1e-12)
    assert not reg.arm_velocity(3).any()
    reg.case = {}
    assert reg.arm_velocity(1) is None
