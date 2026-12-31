"""Section 7 paired static-load checks after a shared stage-two failure.

Only an already opened A batch is eligible. The caller owns the evidence of
a shared failure, authorization to subdivide and the separate full-load replay.
This generator cannot admit another A/B batch or issue a promotion.
"""
from copy import deepcopy
from hashlib import sha256

from .go2_gen2_stage_two_development import _serialize, scene_id


# SHA256 over sorted public cases before actor expansion. The first recovery
# used only A0/A1. The independent field248 prefix later exposed A0 through A3.
OPENED = {
    "593f2daba805f81ab9a4f761ca1ba28bb4fb12482d1a263c6daa24215df64dec": "G",
    "db8392e1e2169289371fdc3f4e3edc05c08e3f930b63a872618ed6028d9043ad": "H",
}
FIELD248_H = "9efacd5e0ab475fc2beefd6b7e84efc4a250f396d885f6e69251208bee49265b"
FIELD248_FAILURE = "A-load-WE-3"
FIELD248_PANELS = (
    "50e06c66a5475d27acd2c71ee9b8bd239dceb256fd37e5980dfafdcdad0bb74c",
    "d19db59147d4c227c8400e11252bf98cef23125b471a073a9c2762ee71bfbc31",
)


def _plant(template, path, n, mode, mass):
    from ..experiments.go2_gen2_payload import compose_urdf

    # Every supported path is the same constant pose. Use only an already
    # certified prefix, including the settling period and final Stand sample.
    size = template.get("settle", 180) + n + template["tail"] + 1
    if not 0 < size <= len(path):
        raise ValueError("uncertified hold extension")
    cfg = template["gen2_carry"]
    certificate = cfg["certificate"]
    cert = dict(certificate, path_samples=size, path_sha256=sha256(path[:size].tobytes()).hexdigest(),
                clearance_margin_mm=certificate["clearance_margin_mm"][:size],
                contact_errors_mm=certificate["contact_errors_mm"][:size])
    approval = dict(approval=cert, path_sha256=cert["path_sha256"]) if mode == "H" else {}
    model, report = compose_urdf(mode, mass, **approval)
    return dict(static_pose=cfg["static_pose"], certificate=cert, robot_xml=model.decode(),
                expected=report)


def build(public, *, failed="A-load-WE-1", exposed=(), depth=1):
    """Return two eight-command D2 batches, before nine-role actor expansion.

    At depth 1 the failure's original payload is halved from the verified
    zero-load baseline. Depth 2 always starts from the *original* public
    batch and quarters its mass. Keep the original release ticks in the
    first batch. The second changes just the release by one 10 ms tick,
    alternating release on a 50 Hz update or its intervening hold tick.
    """
    from ..experiments.go2_gen2_carry import commanded_path, common_plant

    if type(depth) is not int or depth not in (1, 2):
        raise ValueError("stage-two load allows at most two subdivisions")
    pin = sha256(_serialize(public)).hexdigest()
    mode = OPENED.get(pin)
    if pin == FIELD248_H:
        if failed != FIELD248_FAILURE or depth != 1:
            raise ValueError("only the exposed field248 WE half-step is registered")
        mode = "H"
    if mode is None or failed not in {c["name"] for c in public}:
        raise ValueError("unregistered public failure batch")
    expected = common_plant(public)["expected"]
    mass = expected["payload"]["mass_kg"] / 2**depth
    template = max(public, key=lambda c: c["n"])
    path = commanded_path(template)
    if expected["mode"] != mode or not (path == path[0]).all():
        raise ValueError("expected a static stage-two load")
    seen = set(exposed) | {scene_id(c) for c in public}
    panels = []
    for variant in ("matched", "adjacent"):
        rows = []
        for source in public:
            n = source["n"]
            if variant == "adjacent":
                n += -1 if n > 421 else 1
            plant = _plant(template, path, n, mode, mass)
            case = deepcopy(dict(source, n=n, gen2_carry=plant,
                                 name=f"half{depth}-{variant}-{source['name']}",
                                 split="load_recovery", analysis_only=True, promote=False))
            case["scene"] = scene_id(case)
            if case["scene"] in seen:
                raise ValueError("previously exposed or mirrored recovery scene")
            seen.add(case["scene"])
            rows.append(case)
        common_plant(rows)
        panels.append(rows)
    if pin == FIELD248_H and tuple(sha256(_serialize(p)).hexdigest() for p in panels) != FIELD248_PANELS:
        raise ValueError("changed field248 half-step inputs")
    return panels
