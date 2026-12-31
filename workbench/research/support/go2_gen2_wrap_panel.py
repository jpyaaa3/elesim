"""Two public D2 batches with a moving 1 kg D100 wrap on the same plant.

The first batch repeats the eight transport inputs. The second reassigns
stroke, material treatment and release tick for every command. Both are
diagnostic inputs only. Measured contact and exposure still need a Sim run.
"""
from copy import deepcopy

from ..experiments.go2_gen2_carry import common_plant
from ..experiments.go2_gen2_surface_roles import PANELS, _digest
from ..experiments.go2_robust_factor_design import COMMANDS
from . import go2_gen2_surface_transport as transport
from .go2_gen2_stage_two_development import scene_id
from .go2_gen2_surface_unloaded import _prior

INDEX = 3
CHANGED_SEED = 2703892
# Ordered physical identities, independent of labels and Robot setup metadata.
REPLAY_SCENES = "e3b624a7fcdd5b6a1a3cb44c24e743b905741e9a07ac08368f5a70fd0a6ef9a3"


def allocations():
    """Inspect the two eight-direction draws without running the arm checker."""
    return transport.allocations(INDEX) + transport.allocations(INDEX, seed=CHANGED_SEED)


def _replay(prior):
    if prior is None:
        return transport.materialize(INDEX)
    if not isinstance(prior, list) or _digest([_digest(c) for c in prior]) != PANELS[INDEX]:
        raise ValueError("expected the original unexpanded public transport group 3")
    return deepcopy(prior)


def materialize(*, prior=None, exposed=()):
    """Build sixteen unexpanded rows, replay first, then changed, in key order.

    Supply the original eight signed rows to preserve their exact certificates.
    Otherwise the same eight physical scenes are recertified on this checkout.
    Only replay may overlap the supplied ledger of canonical scene IDs.
    """
    seen = _prior(exposed)
    replay = _replay(prior)
    if _digest([scene_id(c) for c in replay]) != REPLAY_SCENES:
        raise ValueError("changed public transport replay")
    changed = transport.materialize(INDEX, seed=CHANGED_SEED)
    for case in changed:
        case["name"] = f"surface3-carry-{INDEX}-{CHANGED_SEED}-{case['key']}"
    cases = replay + changed
    if tuple(c["key"] for c in cases) != COMMANDS * 2:
        raise ValueError("incomplete public wrap directions")
    plant = common_plant(cases)
    if plant["expected"]["mode"] != "H" or plant["expected"]["payload"]["mass_kg"] != 1.:
        raise ValueError("expected a 1 kg wrap")
    identities = [scene_id(c) for c in cases]
    if identities != [c["scene"] for c in cases] or len(set(identities)) != len(cases):
        raise ValueError("stale or duplicate public wrap scene")
    if seen.intersection(identities[len(replay):]):
        raise ValueError("previously exposed changed wrap scene")
    return cases
