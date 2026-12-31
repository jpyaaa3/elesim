"""Worker-side physical checks using synthetic gripper scenes, without actors."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from workbench.research.experiments import go2_gen2_surface_field_path as worker
from workbench.research.experiments.go2_compound_domains import HOME
from workbench.research.experiments.go2_gen2_grip_sweep import full_path
from workbench.research.support.go2_gen2_surface_development import drive
from workbench.research.support.go2_gen2_surface_field_arm import COMMANDS, materialize


@pytest.fixture(scope="module")
def panels():
    groups = []
    for i in (0, 2):
        args = dict(index=i, split="unit", seed=123)
        drives = [drive(**args, stratum="friction_load_arm", key=k) for k in COMMANDS]
        groups.append(materialize(drives, **args))
    return json.loads(json.dumps(groups, allow_nan=False))


def test_reconstruct_all_ticks_for_original_and_expanded_rows(panels):
    for group in panels:
        for c in group:
            path = worker.gripper_path(c)
            q = c["gen2_probe"]["q"]
            assert path.shape == (c["n"]+481, 4)
            assert np.all(path[:181] == HOME)
            np.testing.assert_array_equal(path[181:181+len(q)], q)
            assert np.all(path[181+len(q):] == HOME)
            # Check the physical path after a hypothetical independent role
            # verification. This helper has no authority to admit an actor.
            for label in ("base", "dr226101", "off226101"):
                row = dict(c, name=label+"-"+c["name"], gen2_screen=label,
                           gen2_field_roles={"trial": "unit"}, boot=True)
                if label != "base":
                    row["robust"] = {"mode": "gen2"}
                if label.startswith("off"):
                    row["ablate"] = "off"
                np.testing.assert_array_equal(worker.gripper_path(row), path)


def test_bare_worker_has_no_planner_actor_or_asset_dependency(panels, tmp_path):
    script = """
import json,sys
from go2_gen2_surface_field_path import gripper_path
case = json.load(sys.stdin)
assert gripper_path(case).shape == (case["n"]+481,4)
assert "go2_gen2_payload" not in sys.modules and "go2_gen2_actor" not in sys.modules
assert not any(k.startswith(("workbench.", "elesim_pilot", "elesim_sim")) for k in sys.modules)
"""
    # Keep the active scientific site packages while removing every project
    # source root except the directory shipped to the isolated worker.
    env = dict(os.environ, PYTHONPATH=str(Path(worker.__file__).resolve().parent))
    subprocess.run([sys.executable, "-B", "-c", script], env=env, cwd=tmp_path,
                   text=True, input=json.dumps(panels[0][0]), check=True)


def test_bad_assembly_or_controller_fails_before_execution(panels):
    c = panels[0][0]
    for edit in (dict(boot=False), dict(path="A"), dict(gen2_surface_field=False),
                 dict(gen2_dynamic_support="gravity"), dict(pitch_feedback=True),
                 dict(arm_diagnostics=False), dict(gen2_grip_sweep=False), dict(promote=True),
                 dict(gen2_stage_three=False), dict(train_block=0), dict(gen2_diagonal_catch=False),
                 dict(gen2_walk_support="gravity"), dict(n=c["n"]+1), dict(tail=301),
                 dict(key="W"), dict(switch=[]), dict(gen2_terminal="other"), dict(settle=179),
                 dict(gen2_surface=dict(c["gen2_surface"], before=.8, after=.8))):
        with pytest.raises(ValueError):
            worker.gripper_path(dict(c, **edit))
    for edit in ("mode", "mass", "inertia", "center", "xml", "contact", "rail", "source"):
        row = deepcopy(c)
        plant = row["gen2_carry"]
        report = plant["expected"]
        if edit == "mode":
            report["mode"] = "H"
        elif edit == "mass":
            report["payload"]["mass_kg"] = .51
        elif edit == "inertia":
            report["payload"]["inertia_kg_m2"][1][1] *= 1.1
        elif edit == "center":
            report["gripper_base"]["center_m"][0] += .001
        elif edit == "contact":
            report["contact_m"][0] += .001
        elif edit == "xml":
            root = ET.fromstring(plant["robot_xml"])
            root.find("./link[@name='gripper_base']/inertial/inertia").set("ixx", "0.005")
            plant["robot_xml"] = ET.tostring(root).decode()
            report["model_sha256"] = sha256(plant["robot_xml"].encode()).hexdigest()
        elif edit == "rail":
            plant["certificate"]["rail"] = {}
        else:
            report["source_sha256"] = plant["certificate"]["model_sha256"] = "0"*64
        with pytest.raises(ValueError):
            worker.gripper_path(row)


@pytest.mark.parametrize("change", ["tickwise", "gap", "speed", "sweep", "hash", "settle", "clock"])
def test_reject_clearance_and_trajectory_drift(panels, change):
    row = deepcopy(panels[1][0])
    probe = row["gen2_probe"]
    plant = row["gen2_carry"]
    if change == "tickwise":
        probe["pilot_tickwise"]["accepted"] = False
    elif change == "gap":
        probe["body_floor_min_mm"][1] = 20.
    elif change == "speed":
        probe["speed_fraction"][0] = .2
    elif change == "sweep":
        q = np.asarray(probe["q"])
        q[20, 0] += .00000001
        q[-21] = q[20]
        probe.update(q=q.tolist(), target_sha256=sha256(q.tobytes()).hexdigest())
        plant["certificate"]["path_sha256"] = sha256(full_path(q, row["n"]).tobytes()).hexdigest()
    elif change == "hash":
        plant["certificate"]["path_sha256"] = "0"*64
    elif change == "settle":
        plant["static_pose"][0] += .002
    else:
        probe["half_ticks"] += 1
    with pytest.raises(ValueError):
        worker.gripper_path(row)
