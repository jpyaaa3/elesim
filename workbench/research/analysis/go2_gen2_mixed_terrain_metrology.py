"""Independent float32 film metrology. Never changes the primary motion gate.

Each saved arm link is an absolute world coordinate. At metre-scale positions
a sub-micrometre roundoff can accumulate along the joint chain and enter a
moment calculation. Test the rigid offsets using measured parent orientations,
without feeding the commanded angles or the sought moment to the reconstruction.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from ..experiments.go2_gen2_arm_table import apply, compile_table
from ..experiments.go2_gen2_inverse import InverseArm
from ..experiments.go2_gen2_support import StaticSupport


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _edge(parent, child, offset):
    """Keep the observed edge unless rounding the independent prediction
    reproduces the actual world-coordinate bits. Decide per coordinate.
    """
    _require(parent.dtype == child.dtype == np.float32 and parent.shape == child.shape == offset.shape
             and all(np.isfinite(x).all() for x in (parent, child, offset)), "invalid fp32 edge")
    predicted = (parent.astype(float)+offset).astype(np.float32)
    same = predicted.view(np.uint32) == child.view(np.uint32)
    observed = child.astype(float)-parent
    return np.where(same, offset, observed), same


def localized(xml, info, xyz, quat):
    """Return relative positions in a separate array, preserving the film.

    Prismatic translations are always measured directly. Rigid joint origins
    are fixed in the measured parent frame even while a revolute joint moves.
    """
    n, links = len(xyz), list(info["links"])
    _require(xyz.shape == (n, len(links), 3) and xyz.dtype == np.float32
             and quat.shape == (n, len(links), 4) and quat.dtype == np.float32
             and np.isfinite(xyz).all() and np.isfinite(quat).all()
             and np.all(abs(np.linalg.norm(quat, axis=2)-1.) < 1.e-4), "invalid film frame")
    rotation = Rotation.from_quat(quat[:, :, [1, 2, 3, 0]].reshape(-1, 4))
    rot = rotation.as_matrix().reshape(n, len(links), 3, 3)
    keys = {j.find("child").get("link"): j for j in ElementTree.fromstring(xml).findall("joint")}
    model = InverseArm(xml, info)
    measured = xyz.astype(float)-xyz[:, model.root:model.root+1]
    local = measured.copy()
    exact = []
    for i, k, _, _, kind in model.edges:
        delta = xyz[:, k].astype(float)-xyz[:, i]
        if kind != "prismatic":
            origin = keys[links[k]].find("origin")
            text = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
            offset = rot[:, i] @ np.fromstring(text, sep=" ")
            delta, same = _edge(xyz[:, i], xyz[:, k], offset)
            exact.append(same)
        local[:, k] = local[:, i]+delta
    return local, np.stack(exact, axis=1), measured


def compare(z, xml, info, gravity, up):
    """Run the unchanged primary check and a separate numerical diagnosis."""
    from .go2_gen2_motionload import filmed_gravity

    ticks = np.arange(0, len(up)-1, 4)
    pos, quat = z["pos"], z["quat"]
    _require(len(pos) == len(quat) == len(up[::4]) and ticks.size, "wrong film clock")
    pos, quat = pos[:len(ticks)], quat[:len(ticks)]
    local, same, measured = localized(xml, info, pos, quat)
    model = StaticSupport(xml, info)
    expected = apply(gravity[ticks+1], up[ticks])
    def residual(points):
        effort = np.stack([model.effort(p, q) for p, q in zip(points, quat, strict=True)])
        return effort-expected
    raw = residual(pos)
    centred = residual(measured)
    secondary = residual(local)
    limit = 2.e-5
    bad = abs(raw) > limit
    try:
        filmed_gravity(z, xml, info, gravity, up)
    except AssertionError:
        if not bad.any():
            raise
    else:
        _require(not bad.any(), "primary measurement contract changed")
    frame, j = np.unravel_index(abs(raw).argmax(), raw.shape)
    gripper = list(info["links"]).index("gripper_base")
    return dict(primary_ok=not bad.any(), failed_values=int(bad.sum()), measurements=int(raw.size),
                primary_atol=limit, primary_max=float(abs(raw).max()),
                secondary_consistent=bool((abs(secondary) <= limit).all()),
                secondary_max=float(abs(secondary).max()),
                recenter_only_max=float(abs(centred).max()),
                rigid_axes_roundtripped=int(same.sum()), rigid_axes_total=int(same.size),
                peak=dict(tick=int(ticks[frame]), joint=str(info["arm_names"][j]),
                          raw_error=float(raw[frame, j]), secondary_error=float(secondary[frame, j]),
                          translation_component=float((raw-secondary)[frame, j]),
                          gripper_world_m=pos[frame, gripper].tolist(),
                          gripper_ulp_nm=(abs(np.spacing(pos[frame, gripper]))*1.e9).tolist(),
                          gripper_chain_difference_nm=((measured-local)[frame, gripper]*1.e9).tolist(),
                          rigid_edges=int(same.shape[1]),
                          rigid_edge_matches_by_axis=same[frame].sum(axis=0).tolist()))


def _pin(path):
    _require(path.is_file() and not path.is_symlink(), "unverified metrology input")
    return sha256(path.read_bytes()).hexdigest()


def panel(base):
    """Read only the public mix974 pilot and its registered, local DR parents."""
    from .go2_gen2_grip_sweep import _plant
    from .go2_gen2_mixed_terrain import audit, impact
    from ..experiments import go2_gen2_mixed_terrain_pilot as pilot
    from ..experiments.go2_gen2_surface_phase_path import commanded_path
    files, results = {}, {}
    for kind in pilot.BATCHES:
        plans = base/("mix974"+kind)/"plans"
        folder = base/("jobs-mix974"+kind)/"optimized/work/trials"
        plan_hash = _pin(plans/"d2.json")
        cases = json.loads((plans/"d2.json").read_bytes())
        public = json.loads((plans/"public.json").read_bytes())
        receipt = json.loads((folder/"receipt.json").read_bytes())
        weights = {tag: (base/("jobs-brake780-"+tag)/"optimized/work/trials/results"/
                         (tag+"-v10.npz")).resolve() for tag in pilot.WEIGHTS}
        # Server actor paths differ from the local read-only archive. Bind both
        # to the frozen bytes, and retain the exact unmodified logged plan.
        expanded = pilot.expand(public, weights, batch=kind)
        _require(receipt["accepted"] and len(receipt["files"]) == len(cases) == len(expanded),
                 "incomplete terrain collection")
        files[kind] = dict(plan=plan_hash, public=_pin(plans/"public.json"),
                           receipt=_pin(folder/"receipt.json"))
        for c, local in zip(cases, expanded, strict=True):
            _require(c == dict(local, robust=dict(local["robust"], path=c["robust"]["path"])),
                     "unexpected registration or changed weight")
            source = pilot.check_role(local, local["gen2_screen"])
            path = folder/"results"/(c["name"]+".npz")
            pin = _pin(path)
            _require(receipt["files"][path.name] == pin, "different metrology evidence")
            with np.load(path, allow_pickle=False) as z:
                _require(str(z["plan_hash"]) == plan_hash and json.loads(str(z["case"])) == dict(c, boot=True)
                         and str(z["rl_checkpoint"]) == c["robust"]["sha256"], "changed metrology plan")
                info, _ = _plant(c["gen2_carry"], z)
                steps = len(z["write"])
                warm = c.get("settle", 180)
                full = commanded_path(source)
                q = full[np.minimum(warm+1+np.arange(steps+1), len(full)-1)]
                _require(np.array_equal(z["arm_target"], q[:-1]), "different arm pose")
                xml = c["gen2_carry"]["robot_xml"]
                gravity, _ = compile_table(xml, info, q)
                up = z["g2_support"][warm:, :3]
                body_up = Rotation.from_euler("xyz", z["rows"][:, 4:7], degrees=True).inv().apply([0., 0., 1.])
                np.testing.assert_allclose(up, body_up, atol=2.e-6, rtol=0)
                measurement = compare(z, xml, info, gravity, up)
                result = dict(file_sha256=pin, metrology=measurement, terrain=audit(z, c),
                              ticks=steps, fault=str(z["fault"]))
                if c.get("gen2_impacts", {}).get("trace_substeps"):
                    result["force"] = impact(z, c)
                results[c["name"]] = result
    return dict(scope="Public mix974 film metrology only", analysis_only=True, promote=False,
                method_sha256=_pin(Path(__file__)), inputs=files, parents=pilot.WEIGHTS,
                primary_failures=[k for k, r in results.items() if not r["metrology"]["primary_ok"]],
                physical_faults=[k for k, r in results.items() if r["fault"]],
                secondary_failures=[k for k, r in results.items()
                                    if not r["metrology"]["secondary_consistent"]], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = panel(args.base)
    raw = json.dumps(report, allow_nan=False, sort_keys=True, indent=2,
                     default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())+"\n"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as stream:
        stream.write(raw)
    print(_pin(args.output), {k: report[k] for k in ("primary_failures", "physical_faults", "secondary_failures")})
