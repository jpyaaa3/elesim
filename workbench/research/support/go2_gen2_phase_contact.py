"""Register one public WQ perturbation from two *unforced* four-axis records.

Use the same saved pose tick and body-local contact for both policies. This
preparation never observes forced scores and cannot establish a recovery.
"""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from ..analysis.go2_gen2_impact_timing import arm_motion, transfers
from ..experiments.go2_gen2_impact import Impact, parse_plan
from ..experiments.go2_gen2_phase_roles import WEIGHTS, _source
from .go2_gen2_impact_surface import Surface


WIDTH = 10


def _opportunities(z, n):
    """Centered close to peak outward arm speed, with 0.5 s of post-recovery walk."""
    rows = z["rows"]
    changes = [e for e in transfers(rows[:n, 10:14]) if not e["unloaded_ticks"]]
    options = {}
    for start in range(4, n-WIDTH-100+1, 4):
        end = start+WIDTH
        matches = [e for e in changes if start <= e["first"] and e["confirmed"] < end]
        if not matches:
            continue
        arm = arm_motion(z, start, end, len(rows)-1)
        if (arm and arm["tracking_ok"] and arm["prescribed"] == WIDTH
                and min(arm["following_ticks"]) == WIDTH):
            options[start] = dict(change=matches[0], arm=arm)
    return options


def _geometry(model):
    # The gripper changes inertia only. Compare all collision shapes and frames.
    root = ET.fromstring(model)
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is not None and link.get("name") == "gripper_base":
            link.remove(inertial)
    return ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)


def _reference(z, actor, model):
    case = json.loads(str(z["case"]))
    if (case.pop("gen2_screen") != actor or case.pop("boot") is not True
            or case.pop("robust")["sha256"] != WEIGHTS[actor] or str(z["rl_checkpoint"]) != WEIGHTS[actor]
            or not case["name"].startswith(actor+"-") or str(z["fault"])):
        raise ValueError("unverified WQ reference")
    case["name"] = case["name"][len(actor)+1:]
    if _source(case) != (226101, "WQ"):
        raise ValueError("expected first public gripper WQ")
    carry = case["gen2_carry"]
    if (carry["expected"]["source_sha256"] != sha256(model).hexdigest()
            or _geometry(model) != _geometry(carry["robot_xml"])):
        raise ValueError("different contact geometry")
    return case


def _site(meshes, start):
    """Require a lateral hit with a yaw lever, visible from both reference poses."""
    first = meshes["dr226101"]
    rng = np.random.default_rng(875041)
    for _ in range(64):
        site = first.sample("body", rng, side="left")
        if site["link"] != "base" or abs(site["point_local_m"][0]) < .06:
            continue
        if site["outward_local"][1] < .75:
            continue
        lateral = first.frames["base"][:2, 1]
        vector = (*(-lateral/np.linalg.norm(lateral)), 0.)
        event = Impact("body", "base", tuple(site["point_local_m"]), start, WIDTH, .9,
                       vector, tuple(site["outward_local"]))
        try:
            hits = {k: mesh.exposure(event) for k, mesh in meshes.items()}
        except ValueError:
            continue
        parse_plan(dict(stage=4, events=[asdict(event)], trace_substeps=True), start+WIDTH+50)
        return event, hits
    raise ValueError("no common exposed lateral body contact")


def register(paths, review, urdf):
    """Bind raw reference files to the verified public acquisition ledger."""
    model = Path(urdf).read_bytes()
    data, options, pins = {}, {}, {}
    for actor in WEIGHTS:
        name = actor+"-train3-carry-G-226101-0-WQ"
        path = Path(paths[actor])
        pin = pins[actor] = sha256(path.read_bytes()).hexdigest()
        row = review["records"][name]
        if (review["batch"] != "overlap" or row["sha256"] != pin or path.stem != name
                or review["replay"][name]["sha256"] != pin or not row["walking"]["success"]
                or not row["stop"]["functional"]["ok"] or not row["motion"]["braking_overlap"]):
            raise ValueError("different or incomplete unforced WQ records")
        with np.load(path, allow_pickle=False) as z:
            case = _reference(z, actor, model)
            fields = ("rows", "arm_target", "arm_measured", "arm_tracking_ok",
                      "g2_motion", "links", "pos", "quat")
            data[actor] = {k: z[k] for k in fields}
        options[actor] = _opportunities(data[actor], case["n"])
    common = set.intersection(*(set(t) for t in options.values()))
    if not common:
        raise ValueError("missing simultaneous arm and load-transfer window")
    peak = case["gen2_brake_sweep"]["start"]+case["gen2_probe"]["half_ticks"]//2
    start = min(common, key=lambda k: (abs(k+WIDTH//2-peak), k))
    i = start//4
    meshes = {a: Surface(urdf, z["links"], z["pos"][i], z["quat"][i]) for a, z in data.items()}
    event, hits = _site(meshes, start)
    return dict(event=asdict(event), references=pins, overlap={k: t[start] for k, t in options.items()},
                surfaces=hits, forced=False, promote=False, training=False)
