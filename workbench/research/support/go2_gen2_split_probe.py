"""Public, solver-free split-floor calibration, with no policy or promotion credit."""
from .go2_gen2_stage_two_development import scene_id
from ..experiments.go2_gen2_surface import surface
from ..experiments.go2_gen2_surface_credit import KEYS


def panel(public):
    rows = []
    for i, key in enumerate(KEYS):
        name = "surface3-friction-0-" + key
        donor, = [c for c in public if c["name"] == name]
        if (donor["key"] != key or donor["scene"] != scene_id(donor)
                or donor.get("gen2_stage_three") is not True or donor.get("path") != "D2"
                or not donor.get("analysis_only") or donor.get("promote") is not False
                or any(k in donor for k in ("robust", "switch", "gen2_impacts", "dynamic"))):
            raise ValueError("unknown public material reference")
        base = dict(donor, gen2_stage_four=True, split="split_probe")
        del base["gen2_stage_three"]
        before, after = (.5, 1.05) if i % 2 == 0 else (1.05, .5)
        for tag, mu in (("split", after), ("constant", before), ("repeat", before)):
            spec = dict(normal=[0., 1.], offset_m=0., before=before, after=mu)
            case = dict(base, name=f"floor4-{key}-{tag}", gen2_surface=spec)
            surface(case)
            rows.append(dict(case, scene=scene_id(case)))
    if len({r["scene"] for r in rows}) != 16:
        raise ValueError("duplicate split or uniform control")
    return rows
