"""Four exposed v9 DR cases. Both steering controllers receive the same rows."""
if __package__:
    from . import go2_gen2_surface_roles as public
else:
    import go2_gen2_surface_roles as public


TARGETS = {
    1: ("SE", ("dr226102",)),
    2: ("SQ", ("dr226102",)),
    3: ("AQ", ("dr226101", "dr226102")),
}


def _target(index):
    if type(index) is not int or index not in TARGETS:
        raise ValueError("unregistered public steering assembly")
    return TARGETS[index]


def _index(case):
    proof = case.get("gen2_surface_roles") if isinstance(case, dict) else None
    if not isinstance(proof, dict) or proof.get("version") != 9:
        raise ValueError("expected a public v9 steering role")
    return proof.get("index")


def check_role(case, label):
    """Validate the original signed role, including the checkpoint on replay."""
    key, labels = _target(_index(case))
    if case.get("key") != key or label not in labels or "ablate" in case:
        raise ValueError("unregistered public steering target")
    public.check_role(case, label)


def check_panel(rows):
    """One complete assembly at a time, in original DR seed order."""
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("missing public steering panel")
    index = _index(rows[0])
    _, labels = _target(index)
    if len(rows) != len(labels):
        raise ValueError("incomplete public steering panel")
    for case, label in zip(rows, labels, strict=True):
        if _index(case) != index:
            raise ValueError("mixed public steering assemblies")
        check_role(case, label)


def expand(cases, weights, *, index):
    """Authenticate all eight inputs before selecting unchanged v9 DR rows."""
    key, labels = _target(index)
    if not isinstance(cases, (list, tuple)) or len(cases) != len(public.KEYS):
        raise ValueError("expected complete public steering inputs")
    original = public.expand(cases, weights, version=9)
    public.check_panel(original)
    if _index(original[0]) != index:
        raise ValueError("wrong public steering assembly")
    rows = [c for c in original if c["key"] == key and c["gen2_screen"] in labels]
    check_panel(rows)
    return rows
