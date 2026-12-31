"""Recreate the opened static batch without reading a run tree or starting a solver."""
from hashlib import sha256
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_hug
from workbench.research.experiments.go2_gen2_carry import common_plant, commanded_path
from workbench.research.experiments.go2_gen2_payload import MODEL
from workbench.research.experiments.go2_gen2_static import check_xml
from workbench.research.support import go2_gen2_stage_two_development as dev
from workbench.research.support.go2_gen2_load_recovery import build
from workbench.research.support.go2_gen2_stage_two import expand


def _recorded_hold(*, ticks):
    # One constant-pose sample from the public D100 certificate. The original
    # batch hash checks all these values and the time-dependent path binding.
    angles = [-10.5, -169.5]
    xy = [-100.06183079523038, 315.2096922748759]
    q = np.tile(np.r_[-.02, -np.pi/2, np.deg2rad(angles)/5], (ticks, 1)).astype("<f8")
    solver = dict(q_deg=angles, xy_mm=xy, mu_min=.07696006580029721, feature="side", root=-1,
                  preparation_passed=True, preparation_gap_mm=6.061830795230378,
                  preparation_margin_mm=5.01915509262383, proximal_arc_index=4.1912497038855,
                  terminal_s_mm=12.917206228159989)
    return q, dict(model_sha256=sha256(MODEL.read_bytes()).hexdigest(), anchor_index=42,
                   diameter_mm=100, height_m=.2, path_samples=ticks,
                   path_sha256=sha256(q.tobytes()).hexdigest(), preparation_pass=True,
                   continuous_3d_pass=True, q_deg=angles, xy_mm=xy, solver=solver,
                   contact_links=["node3", "gripper_base"],
                   contact_errors_mm=[[.03142278513576002, -.04000004140083746]]*ticks,
                   clearance_margin_mm=[2.0870983712937416]*ticks,
                   scope="constant held pose, initial leg posture only")


@pytest.fixture(scope="module")
def source():
    batches = [b for b in dev.batches(0) if b.name in ("dev2Aload0", "dev2Aload1")]
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(go2_gen2_hug, "static_certificate", _recorded_hold)
        return [dev.materialize(b) for b in batches]


def _mass(xml):
    return sum(float(m.get("value")) for m in ET.fromstring(xml).findall("link/inertial/mass"))


@pytest.mark.parametrize("index,mode", [(0, "G"), (1, "H")])
def test_subdivide_only_the_failed_axis(source, index, mode):
    public = source[index]
    original = dev._serialize(public)
    scene_ids = dev.inventory(public)
    raw = MODEL.read_bytes()
    for depth in (1, 2):
        first, second = build(public, failed=f"A-load-WE-{index}", exposed=scene_ids, depth=depth)
        assert len(first) == len(second) == 8
        assert tuple(c["key"] for c in first) == tuple(c["key"] for c in second) == dev.COMMANDS
        fresh = dev.inventory(first + second)
        assert len(fresh) == 16 and not scene_ids.intersection(fresh)
        scene_ids.update(fresh)
        plant = common_plant(first + second)
        before = public[0]["gen2_carry"]["expected"]["payload"]
        after = plant["expected"]["payload"]
        assert plant["expected"]["mode"] == mode
        assert after["mass_kg"] == before["mass_kg"]/2**depth
        assert after["center_m"] == before["center_m"]
        np.testing.assert_allclose(after["inertia_kg_m2"], np.array(before["inertia_kg_m2"])/2**depth)
        assert _mass(check_xml(raw, plant))-_mass(raw) == pytest.approx(after["mass_kg"])
        for old, match, neighbor in zip(public, first, second, strict=True):
            assert match["n"] == old["n"] and abs(neighbor["n"]-old["n"]) == 1
            assert match["gen2_carry"]["certificate"] == old["gen2_carry"]["certificate"]
            for c in (match, neighbor):
                assert c["split"] == "load_recovery" and c["analysis_only"] and not c["promote"]
                assert c["scene"] == dev.scene_id(c)
                for key in old.keys() - {"n", "name", "scene", "split", "gen2_carry"}:
                    assert c[key] == old[key]
                path = commanded_path(c)
                assert len(path) == 180+c["n"]+301
                assert (path == old["gen2_carry"]["static_pose"]).all()
    assert original == dev._serialize(public)


def test_first_failure_retains_its_release_without_reusing_its_physics(source, tmp_path):
    first, second = build(source[1])
    assert first[1]["key"] == "WE" and (first[1]["n"], second[1]["n"]) == (465, 464)
    assert first[1]["gen2_carry"]["expected"]["payload"]["mass_kg"] == .10653338892148956
    weights = {}
    for seed in (226101, 226102):
        for role in ("dr", "nom", "prev"):
            tag = f"{role}{seed}"
            name = f"dr{seed}-v3.npz" if role == "prev" else f"{tag}-v9.npz"
            weights[tag] = tmp_path/name
            weights[tag].write_bytes(tag.encode())
    expanded = expand(first + second, weights)
    common_plant(expanded)
    assert len(expanded) == len({c["name"] for c in expanded}) == 144
    assert len(dev.inventory(expanded)) == 16


def test_refuse_changed_inputs_duplicate_recovery_or_third_subdivision(source):
    public = source[1]
    panels = build(public)
    with pytest.raises(ValueError, match="previously exposed"):
        build(public, exposed={panels[1][-1]["scene"]})
    for depth in (True, 0, 1.5, 3):
        with pytest.raises(ValueError, match="subdivisions"):
            build(public, depth=depth)
    for other in (source[0], public[:-1], panels[0], [dict(public[0], n=480), *public[1:]]):
        with pytest.raises(ValueError, match="unregistered"):
            build(other)
