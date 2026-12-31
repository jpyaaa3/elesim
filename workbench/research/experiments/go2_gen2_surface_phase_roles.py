"""Isolated phase ablations for four already exposed public v9 regressions."""
if __package__:
    from . import go2_gen2_surface_roles as public
else:
    import go2_gen2_surface_roles as public


TARGETS = {
    1: ("SE", ("dr226102",)),
    2: ("SQ", ("dr226102",)),
    3: ("AQ", ("dr226101", "dr226102")),
}
MASKS = ("off_walk", "off_prebrake", "off_decel", "off_land")


def _target(index):
    if type(index) is not int or index not in TARGETS:
        raise ValueError("unregistered public phase panel")
    return TARGETS[index]


def _index(case):
    proof = case.get("gen2_surface_roles") if isinstance(case, dict) else None
    if not isinstance(proof, dict) or proof.get("version") != 9:
        raise ValueError("expected a public v9 phase role")
    return proof.get("index")


def check_role(case, label):
    """Remove only the named intervention before authenticating the parent."""
    key, labels = _target(_index(case))
    mask = case.get("ablate")
    name = case.get("name")
    if (case.get("key") != key or label not in labels or mask not in MASKS
            or not isinstance(name, str) or not name.startswith(mask + "-")):
        raise ValueError("unregistered public phase intervention")
    parent = case.copy()
    del parent["ablate"]
    parent["name"] = name[len(mask) + 1:]
    public.check_role(parent, label)


def check_panel(trials):
    """Each physical assembly has its own complete seed-major panel."""
    if not isinstance(trials, (list, tuple)) or not trials:
        raise ValueError("missing public phase panel")
    index = _index(trials[0])
    _, labels = _target(index)
    expected = [(label, mask) for label in labels for mask in MASKS]
    if len(trials) != len(expected):
        raise ValueError("incomplete public phase panel")
    for case, (label, mask) in zip(trials, expected):
        if _index(case) != index or case.get("ablate") != mask:
            raise ValueError("mixed or disordered public phase panel")
        check_role(case, label)


def expand(cases, weights, *, index):
    """Select only registered DR rows from a complete authenticated v9 plan."""
    key, labels = _target(index)
    original = public.expand(cases, weights, version=9)
    public.check_panel(original)
    if _index(original[0]) != index:
        raise ValueError("wrong public phase assembly")
    rows = [dict(case, name=mask + "-" + case["name"], ablate=mask)
            for case in original if case["key"] == key and case["gen2_screen"] in labels
            for mask in MASKS]
    check_panel(rows)
    return rows
