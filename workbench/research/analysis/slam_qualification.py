"""Evaluator for frozen analytical cases. No runtime imports this module."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import slam_qualification_surfaces, slam_qualification_texture, slam_score
from .slam_qualification_verify import verify_case


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _stats(path, truth, case, result):
    score = slam_score.score(path, result)
    with np.load(result, allow_pickle=False) as poses:
        score["intervals"] = {
            name: slam_score.pose_metrics(poses["seq"], truth[key], poses[key], fps=15)
            for name, key in (("body","bodies"), ("camera","cameras"))}
    if case in ("S07", "S10"):
        score["geometry"] = slam_qualification_surfaces.score(path, result, case)
    return score


def _loops(edges, bodies, limits):
    rows = []
    for edge in edges:
        i, j = edge["seq"]
        expected = np.linalg.inv(bodies[i]) @ bodies[j]
        observed = slam_score._poses(np.asarray([edge["delta"]]), 1)
        trans, rot = slam_score._pose_errors(expected[None], observed)
        rows.append(dict(seq=[i,j], recovery=edge["recovery"],
                         separation_m=float(np.linalg.norm(expected[:3,3])),
                         error_m=float(trans[0]), error_deg=float(rot[0]),
                         reversal=bool(i <= 10 and 54 <= j <= 64 and expected[0,0] < -.95),
                         consistent=bool(trans[0] <= limits["loop_m"] and rot[0] <= limits["loop_deg"])))
    return rows


def _gates(case, sensor, row, rules):
    """All available qualified intervals enter the RMSE. Never bridge missing ticks."""
    limits = rules["sensor"][sensor]
    count = rules["cases"][case]
    expected = set(range(count))
    if case == "S09":
        expected.difference_update(range(*rules["outage"]))
        expected.remove(rules["isolated_drop"][sensor])
    accepted = set(row["accepted"])
    checks = dict(missing_required=sorted(expected-accepted), forbidden_tracked=sorted(accepted-expected))
    failed, unavailable, excluded = [], [], []

    def require(key, condition):
        if not condition:
            failed.append(key)

    def bound(key, measured, limit, *, minimum=False):
        if measured is None or not np.isfinite(measured):
            unavailable.append(key)
            return
        require(key, measured >= limit if minimum else measured <= limit)

    require("valid_observations", accepted == expected)
    require("outputs", not row["errors"] and "graph" in row)
    require("constraints", all(e["consistent"] for e in row["edges"]))
    if case == "S07":
        require("revisit", any(e["consistent"] and not e["recovery"] and
                                e["seq"][1]-e["seq"][0] > 15 for e in row["edges"]))
    if case == "S08" and sensor == "lidar":
        require("reverse_revisit", any(e["reversal"] and e["consistent"] for e in row["edges"]))
    if case == "S09":
        end = rules["outage"][1]
        events = [event for event in row.get("recoveries", []) if event["seq"] == end]
        recovery = [e for e in row["edges"] if e["recovery"] and e["seq"][1] == end]
        # An optimizer veto is a measured failure. Do not let a different
        # accepted revisit substitute for either of the two proposed links.
        require("verified_recovery", len(events) == 1 and len(recovery) == 2
                and {e["seq"][0] for e in recovery} ==
                    {events[0]["previous_seq"], events[0]["keyframe_seq"]}
                and all(e["consistent"] for e in recovery))
    graph = row.get("graph")
    if graph is not None and case <= "S08":
        for key in ("body", "camera"):
            ate = "reverse_ate_m" if case=="S08" else "ate_m"
            angle = "reverse_deg" if case=="S08" else "angle_deg"
            bound(key+".ate_m", graph[key]["ate_rmse_m"], limits[ate])
            bound(key+".ate_deg", graph[key]["ate_rmse_deg"], limits[angle])
            if case != "S08":
                for distance in ("rpe_1s","rpe_20cm"):
                    data = graph["intervals"][key][distance]
                    tag = key+"."+distance
                    if not data["possible"]:
                        excluded.append(tag)
                    elif data["valid"] < min(data["possible"], rules["minimum_intervals"]):
                        unavailable.append(tag)
                    else:
                        bound(tag+"_m", data["rmse_m"], limits["rpe_m"])
                        bound(tag+"_deg", data["rmse_deg"], limits["angle_deg"])
        if case <= "S03":
            stationary = graph["stationary"] or {}
            for unit in ("m","deg"):
                bound("static_"+unit, stationary.get("max_"+unit), limits["static_"+unit])
        if case <= "S07":
            surface = graph["surface"]
            bound("surface_p95_m", surface["p95_m"], limits["surface_p95_m"])
            bound("coverage_5cm", surface.get("camera_coverage_5cm"), limits["coverage_5cm"], minimum=True)
    state = "fail" if failed else ("unverified" if unavailable else "pass")
    return dict(**checks, status=state, failed=failed, missing_evidence=unavailable,
                not_applicable=excluded)


def score_case(capture: Path, results: Path, variants, rules, output: Path, *, lidar_voxel_m=.04):
    """Only after all variants finish, unseal paired truth and held-out views."""
    variants = tuple(variants)
    labels = capture/"evaluation"
    report = verify_case(capture, results, variants, lidar_voxel_m=lidar_voxel_m)
    params = _read(labels/"parameters.json")
    case = params["case"]
    if (case != capture.name or case != report["case"] or params["fps"] != 15
            or params["count"] != rules["cases"][case] or report["count"] != params["count"]
            or params["seed"] != rules["seeds"][params["layout"]]+int(case[1:])):
        raise ValueError("unexpected case or time base")
    path = labels/"truth.npz"
    if sha256(path.read_bytes()).hexdigest() != params["truth_sha256"]:
        raise ValueError("truth archive mismatch")
    truth = slam_score._load(path, slam_score._TRUTH | {"K","image_shape"})
    output.mkdir(parents=True, exist_ok=False)
    _write(output/"verified.json", report)
    rows, exports = {}, {}
    for variant in variants:
        folder = results / variant
        row = rows[variant] = _read(folder/"cell.json")
        sensor = "lidar" if variant.isdecimal() else ("rgbd" if variant=="fixed" else variant)
        if row["sensor_digest"] != params["sensors"][sensor]:
            raise ValueError("wrong sensor for variant")
        row["edges"] = _loops(row.get("constraints",[]), truth["bodies"], rules["sensor"][sensor])
        for phase in ("graph","raw"):
            predicted = folder / phase / "estimate.npz"
            if predicted.exists():
                row[phase] = _stats(path, truth, case, predicted)
            if phase in row["exports"]:
                exports[variant+"-"+phase] = folder / (phase+"-scene")
        row["gate"] = _gates(case, sensor, row, rules)
        row["role"] = "candidate" if variant in rules["selected"] else "control"
        row["push_percentiles_ms"] = np.percentile(row["push_ms"],[50,95,100]).tolist()
        row["within_common_5cm"] = bool(row.get("graph",{}).get("surface",{}).get("p95_m",np.inf)
                                       <= rules["common_surface_target_m"])
    if len({row["shared_sha256"] for row in rows.values()}) != 1:
        raise ValueError("unpaired wrist observations")
    texture = None
    if exports:
        views = labels/"views.npz"
        texture = slam_qualification_texture.score(views, exports)
        if texture["reference_sha256"] != params["views_sha256"]:
            raise ValueError("unrelated texture views")
        for name, score in texture["exports"].items():
            variant, phase = name.split("-")
            if score["revision"] != rows[variant]["exports"][phase]["revision"]:
                raise ValueError("texture export revision mismatch")
        _write(output/"texture.json", texture)
    if case in rules["bake"]:
        expected = {v+"-"+phase for v in variants if v in rules["selected"]
                    for phase in (("graph","raw") if case in rules["raw"] else ("graph",))}
        if set(exports) != expected:
            # Never advertise a smaller set of common pixels as a full comparison.
            for v in variants:
                if v in rules["selected"] and any(k.startswith(v+"-") for k in expected-exports.keys()):
                    rows[v]["gate"]["failed"].append("requested_bake")
                    rows[v]["gate"]["status"] = "fail"
    result = dict(layout=params["layout"], case=case, seed=params["seed"],
                  paired=report["shared_sha256"], variants=rows,
                  texture_models=sorted(exports))
    _write(output/"scores.json", result)
    return {v:row["gate"]["status"] for v,row in rows.items()}
