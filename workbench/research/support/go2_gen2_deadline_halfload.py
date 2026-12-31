"""Public H load contrast on the eight original screen994 restart schedules.

This is an offline registration and provenance check. It neither executes
the simulator nor changes the 994 worker, v10 actors or acceptance gates.
The old 500 g release had a different schedule. Only the 1 kg and 750 g
restart panels are matched. Both remain exposed regression cases.
"""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..analysis.go2_compound_score import commanded
from ..analysis.go2_robust_acceptance_registry import require
from ..experiments import go2_gen2_deadline_training_eval as frozen
from ..experiments.go2_gen2_deadline_contract import KEYS, SEEDS, V10, digest
from ..experiments.go2_gen2_payload import MODEL, compose_urdf
from ..experiments.go2_gen2_restart_clock import restart_clock
from .go2_gen2_criteria import RANDOM, criteria
from .go2_gen2_deadline_selection import SCREEN
from .go2_gen2_deadline_training import _save, family, physical_id


SOURCE = "v2-screen975-dev"
ORIGINAL = "84710bf1b60cf44c6ca1c4ddb3c9a2a2360d0ba02946b29eb421f98c71b4b487"
RESTART = "7ac52956674fdb77ff196ad6b40a418c8bf8d0abcada7c422d259690e67334a0"
PROOF = "243d467c122a1ad5af7007265eeefaba95bcbe9e4663b270628244ea07d28d20"
MODELS = {
    .50: "94c6b12211f9dc32eee6904b29d28d30bd64685321496f4f82a8fcb5d43c6d50",
    .75: "9de2b95b572a8af3b29e770e41d80b0998e14fcfa46e53ae9ebb7aa639e75fb6",
    1.: "6a665c0e577ce17abcb0ffc4e51e5ecb71e5de07525ef6eaf6d9a5992f2a1f4b",
}
# Ordered 994 plans with legacy rows excluded and absolute actor locations
# reduced to basenames. All observations and actuator bindings remain exact.
CONTROL994 = {
    226101: "9be3880ab020889ae4d9291799b840aa5b6460093ac7829b82a34be380e91848",
    226102: "79845f797c01e174a5882af169a6184648dfc8f750fcb353375bc27686d16126",
}


def _load(path, pin):
    require(path.is_file() and not path.is_symlink(), "missing direct input "+str(path))
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "unregistered input "+path.name)
    return json.loads(raw)


def _original(root):
    folder = Path(root)
    if folder.name != SOURCE:
        folder = folder/SOURCE
    spec = _load(folder/"screen.json", SCREEN)
    require(spec["panels"]["restart"] == ORIGINAL, "different public restart panel")
    rows = _load(folder/"restart.json", ORIGINAL)
    require([c["key"] for c in rows] == list(KEYS) and all(
        c["split"] == "screen" and c["deadline_trial"]["group"] == "restart"
        and c["seed"] == 226102 and c["gen2_carry"]["expected"]["mode"] == "H"
        and c["gen2_carry"]["expected"]["payload"]["mass_kg"] == 1.
        and physical_id(c) == c["scene"] for c in rows), "wrong 994 control")
    return rows


def _assembly(config, mass):
    cert = config["certificate"]
    xml, report = compose_urdf("H", mass, approval=cert, path_sha256=cert["path_sha256"])
    require(report["model_sha256"] == MODELS[mass], "different H cylinder model")
    result = dict(config, robot_xml=xml.decode(), expected=report)
    # The normal 994 assembly check allows an inertial change only.
    require(frozen.carry.check_xml(MODEL.read_bytes(), result) == xml, "changed assembly")
    return result


def _convert(row):
    original = frozen.original(row)
    case = deepcopy(original)
    prior = case["gen2_carry"]
    require(_assembly(prior, 1.) == prior and physical_id(original) == original["scene"],
            "cannot reconstruct original 1 kg donor")
    reduced = _assembly(prior, .75)
    case["gen2_carry"] = reduced
    case["scene"] = physical_id(case)
    # The original arm certificate covers the donor duration. 994 extends
    # only its static dwell. Keep that distinction in the recovered source.
    meta = row["deadline_trial"]
    changed = dict(meta, donor=digest(case), source=dict(meta["source"], scene=case["scene"]))
    out = dict(row, gen2_carry=reduced, deadline_trial=changed)
    out["scene"] = physical_id(out)
    require(frozen.original(out) == case and out["scene"] != row["scene"]
            and family(out) == family(row) and criteria(out) == criteria(row) == RANDOM,
            "different task or judge")
    return out


def _fixed(row):
    """Include all input fields except load-derived metadata and inertia."""
    cfg = row["gen2_carry"]
    meta = row["deadline_trial"]
    assembly = {k:v for k,v in cfg.items() if k not in ("expected","robot_xml")}
    source = {k:v for k,v in meta["source"].items() if k != "scene"}
    fields = {k:v for k,v in meta.items() if k not in ("source","donor")}
    return digest(dict(row, gen2_carry=assembly, scene=None, deadline_trial=dict(fields,source=source)))


def _motion(row):
    start, resume, release = restart_clock(row)
    n = release + row["tail"]
    src = frozen.original(row)
    q = frozen._targets(src)
    require(len(q) <= src["n"] <= release and np.array_equal(q[0],q[-1]), "changed arm dwell")
    tail = q[np.minimum(np.arange(n),len(q)-1)]
    probe = frozen.carry.commanded_path(src)
    warm = src.get("settle",180)+1
    require(np.array_equal(tail[:len(probe)-warm], probe[warm:]), "wrong arm clock")
    array = np.column_stack((commanded(row,n)[:n], tail)).astype("<f8")
    return dict(stop=start, restart=resume, release=release, ticks=n,
                command_arm_sha256=sha256(array.tobytes()).hexdigest(),
                support_sha256=digest(row["gen2_surface"]),
                rail_sha256=src["gen2_carry"]["certificate"]["path_sha256"])


def _proof(old, new):
    require(_fixed(old) == _fixed(new) and _motion(old) == _motion(new),
            "changes outside load or derived identity")
    a,b = (r["gen2_carry"]["expected"] for r in (old,new))
    require(a["payload"]["center_m"] == b["payload"]["center_m"]
            and a["approval_sha256"] == b["approval_sha256"]
            and a["contact_m"] == b["contact_m"]
            and abs(a["zero_pose"]["mass_kg"]-b["zero_pose"]["mass_kg"]-.25) < 1.e-10
            and np.allclose(np.asarray(a["payload"]["inertia_kg_m2"])*.75,
                            b["payload"]["inertia_kg_m2"], rtol=0., atol=1.e-14),
            "changed H anchor, geometry or inertia")
    return dict(key=old["key"], scene=new["scene"], reference_scene=old["scene"],
                family=family(old), fixed_sha256=_fixed(old), donor=new["deadline_trial"]["donor"],
                reference_donor=old["deadline_trial"]["donor"], **_motion(new))


def _documents(root):
    original = _original(root)
    rows = [_convert(row) for row in original]
    require(digest(rows) == RESTART, "changed 750 g restart matrix")
    prior = frozen.carry.common_plant([frozen.original(r) for r in original])
    new = frozen.carry.common_plant([frozen.original(r) for r in rows])
    proof = [_proof(a,b) for a,b in zip(original,rows,strict=True)]
    require(len({r["scene"] for r in rows+original}) == 16 and len({p["family"] for p in proof}) == 8,
            "duplicate or unmatched restart condition")
    document = dict(public_only=True, regression_only=True, new_families=0, promote=False,
                    training=False, sealed=False, executed=False, reference_kg=1., mass_kg=.75,
                    prior_kg=.50, prior_matched=False, assembly_sha256=new["expected"]["model_sha256"],
                    reference_assembly_sha256=prior["expected"]["model_sha256"],
                    historical_assembly_sha256=MODELS[.5], reference=SCREEN, reference_rows=ORIGINAL,
                    panels={"restart":RESTART}, proof=proof, roles=["actor","off"], environment_seed=226102,
                    actors={str(s):dict(v10=V10[s], control994=CONTROL994[s]) for s in SEEDS},
                    count=8, trials_per_seed=16, ticks_per_role=sum(p["ticks"] for p in proof))
    require(digest(document) == PROOF, "different restart motion proof")
    return rows, document


def panels(root):
    """Unbound inputs for the original 994 stage, with no new worker hooks."""
    return {"restart":_documents(root)[0]}


def _bind(base, role, actor):
    record = dict(base, name=role+"-"+base["name"], robust=actor)
    if role == "off":
        record["ablate"] = "off"
    return record


def verify_bound(root, rows, seed):
    """Compare a staged actor/off batch with its exact 994 parent schedule."""
    require(seed in SEEDS and len(rows) == 16, "wrong H policy seed or count")
    original = _original(root)
    converted = panels(root)["restart"]
    actor = rows[0]["robust"]
    prior = []
    for index, actual in enumerate(rows):
        source = original[index//2]
        role = ("actor","off")[index%2]
        spec = actual["robust"]
        path = Path(spec["path"])
        require(spec == actor and path.is_absolute() and path.name == f"dr{seed}-v10.npz"
                and spec["sha256"] == V10[seed], "different 994 policy")
        require(actual == _bind(converted[index//2], role, spec), "different 750 g schedule")
        prior.append(_bind(source, role, dict(spec, path=path.name)))
    frozen.carry.common_plant([frozen.original(row) for row in rows])
    require(digest(prior) == CONTROL994[seed], "different 994 actor/off contract")
    return digest(rows)


def register(root, destination):
    rows, proof = _documents(root)
    folder = Path(destination)
    require(folder.resolve() != (Path(root) if Path(root).name == SOURCE else Path(root)/SOURCE).resolve(),
            "cannot overwrite the baseline")
    folder.mkdir(exist_ok=True, parents=True)
    require(_save(folder/"restart.json", rows)==RESTART, "changed restart input")
    return _save(folder/"proof.json", proof)


def verify(root, destination):
    rows, proof = _documents(root)
    folder = Path(destination)
    require(_load(folder/"restart.json",RESTART)==rows
            and _load(folder/"proof.json",digest(proof))==proof, "changed load proof")
    return proof


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if not args.verify:
        register(args.root,args.output)
    print(digest(verify(args.root,args.output)))


if __name__ == "__main__":
    main()

