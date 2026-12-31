"""Admit v15 public surface trials from the independent paired replay only.

Keep the original v9 public controller, device and four assemblies. The
training worker never participates in this comparison. The only changes in
the acquired source inventory are the version guard and the actor receipt.
"""
from pathlib import Path

from ..analysis.go2_robust_acceptance_registry import (
    checked_path, digest, fingerprint, read, require)
from ..experiments.go2_gen2_actor import read as actor
from ..experiments.go2_gen2_surface_roles import V9
from .go2_gen2_stage_two_dispatch import IMAGE, PATHS, inventory
from .go2_gen2_surface_admission import _finished, _receipt
from .go2_gen2_surface_continue import EARLY, early
from .go2_gen2_surface_evidence import BY_TAG, TRIAL, specimen, support, worker_inputs


CERTIFICATE = "16fe777d36055ceaafa41b3a05a83b0e66c5fac3f4a7538c7fc47467766ff677"
BUFFER_CERTIFICATE = "4deabf7c87c039d52dee0ee0b96300a78d47c022a40f432ba1445ce14c84130f"
JOINT_CERTIFICATE = "79710040165c211671f5ca9e79387e85e3ba21e0de556e3eb7999802c177da0e"
RECORD = "go2_gen2_surface_v15.json"
PUBLIC = {
    False: "dcde346f6db5125f51b45181f9fccbefa7473b98f5b6156e871d7faae22d0c96",
    True: "cf4a2284b717436e5f7ec7e90e46f441b51917554ca75afc71ddda1030c51747",
}
PARENTS = {tag: pin for tag, pin in V9.items() if tag.startswith("dr")}


def check_public(reference, current, pitch, receipt_sha256):
    """Reject any plant change, including an extra experimental controller."""
    require(type(pitch) is bool and set(current) == set(reference) == set(PATHS),
            "different input families")
    for group, old in reference.items():
        new = current[group]
        if group != "research":
            require(new == old, "changed physical input "+group)
            continue
        require(RECORD not in old and set(new) == set(old) | {RECORD}
                and {name for name in old if old[name] != new[name]} == {TRIAL}
                and new[TRIAL]["sha256"] == PUBLIC[pitch]
                and new[RECORD]["sha256"] == receipt_sha256, "changed public controller")


def _actors(root, field, report, outputs):
    require(field in EARLY and set(report) == {"version", "parents", "weights"}
            and report["version"] == 15 and report["parents"] == PARENTS
            and report["weights"] == outputs and set(outputs) == set(V9),
            "unpaired v15 actor set")
    paths = {}
    for tag, pin in outputs.items():
        name = f"jobs-surface-{field}-edge-{tag}/optimized/work/trials/results/{tag}-v15.npz"
        path = checked_path(root, name, pin)
        require(actor(path, pin)[2] == 15, "wrong actor version")
        paths[tag] = str(path)
    for tag, pin in PARENTS.items():
        name = f"jobs-upper112-edge-{tag}/optimized/work/trials/results/{tag}-v9.npz"
        path = checked_path(root, name, pin)
        require(actor(path, pin)[2] == 9, "wrong previous actor version")
        paths["prev"+tag[2:]] = str(path)
    return paths


def _study(root, tag):
    if tag == "toe413":
        return root/"v2-cert426", root/"v2-chain425", JOINT_CERTIFICATE
    if tag == "toe370":
        return root/"v2-cert385", root/"v2-chain384", BUFFER_CERTIFICATE
    require(tag in {s+"259"+f for s in ("reach", "toe", "level") for f in "fs"},
            "unknown public study")
    return root/"v2-cert271", root/"v2-chain270", CERTIFICATE


def actors(root, tag):
    """Recheck the hardware assignment, final edge outputs and replay proof."""
    cert, chain, certificate = _study(root, tag)
    activation = f"../{chain.name}/activated.ok"
    completion = f"../{chain.name}/updates.ok"
    for folder in (cert, chain):
        _finished(folder)
    pins = _receipt(cert, "review.ok")
    require(set(pins) == {"preflight.ok", "audit.json", RECORD, activation, completion}
            and pins["preflight.ok"] == certificate, "different independent replay")
    _receipt(cert, "preflight.ok", pin=certificate)
    approved = _receipt(chain, "activated.ok", pin=pins[activation])
    updates = _receipt(chain, "updates.ok", pin=pins[completion])
    auth = read(checked_path(chain, "activation.json", approved["activation.json"]))
    field = auth["selected"]
    require(field in ({BY_TAG[tag].field} if tag in BY_TAG else {"first248", "smooth248"})
            and auth["tag"] == tag and auth["training_only"] is True
            and auth["promote"] is False and auth["loads"] == approved["support.json"]
            and fingerprint(early(root, field)/"updates.ok") == auth["initial"],
            "wrong training source")
    proof = support(root, field)
    require(proof["tag"] == tag and read(chain/"support.json") == proof,
            "different public support controller")
    audit = read(cert/"audit.json")
    require(audit == dict(actors=pins[RECORD], candidate=tag, brake=field, early=auth["initial"],
                          later=pins[completion], support=auth["loads"],
                          admission=auth["approval"], physical_ticks=307200, paired_updates=12,
                          public_comparisons_only=True, promote=False, final_accepted=False),
            "wrong independent replay scope")
    outputs = {}
    for seed in (226101, 226102):
        stem = f"{seed}-edge"
        files = _receipt(chain, stem+".ok", pin=updates[stem+".ok"])
        pair = read(checked_path(chain, stem+".json", files[stem+".json"]))
        require(pair["seed"] == seed and pair["update"] == 5 and pair["training_only"] is True
                and pair["promote"] is False and set(pair["branches"]) == {f"dr{seed}", f"nom{seed}"},
                "wrong final pair")
        outputs.update({key: row["output"] for key, row in pair["branches"].items()})
    return _actors(root, field, read(cert/RECORD), outputs)


def screen(root, tag, worker, index):
    """Build the six-file manifest. The two off roles share their DR file."""
    paths = actors(root, tag)
    reference, device = specimen(root, tag, index)
    active = worker_inputs(worker)
    cert, _, _ = _study(root, tag)
    pin = fingerprint(cert/RECORD)
    check_public(reference, active, tag.startswith("level"), pin)
    weights = {k: inventory(Path(v)) for k, v in paths.items()}
    gpu = device["gpu_uuid"]
    bundle = digest([{**active, **weights}, gpu, IMAGE])
    return paths, dict(screen=device["screen"], gpu_uuid=gpu, screen_bundle=bundle,
                       weights={k: v["."]["sha256"] for k, v in weights.items()})
