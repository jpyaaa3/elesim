"""Replay exposed Gen2 regression and qualification cohorts on the pinned Sim.

Each job owns a new allowlist and exactly one seed. Input hashes are fixed
before actor binding. This runner has no route to generate private trials.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re

if __package__:
    from . import go2_gen2_deadline_fit as fit
    from . import go2_gen2_deadline_selection as selection
else:
    import go2_gen2_deadline_fit as fit
    import go2_gen2_deadline_selection as selection


DRIVER = Path(__file__).resolve()
QUALIFICATION = "7345361f7c471d1c68fe781778990e289507b01159876c9367891ddabcd04fba"
QUAL_DIR = "v2-qualification1001"
FRESH_M2 = "4e9422d1e138ecfd4f7e1ee0b7d89f05bef48d740510a4a38eae8fca8b4aba94"
FRESH_CODE = "aece87392ecb04efc9ed58651bc2002d469af7c2434462409cc4c66e5bb21d6b"
PUBLIC_REGRESSION = "regression1189"
PULSE_STUDIES = ("axis-plus", "axis-minus")
SWING_STUDIES = ("swing-plus", "swing-minus")
LEAD_STUDIES = selection.LEAD_STUDIES
COMPRESS_STUDIES = selection.COMPRESS_STUDIES
RETENTION_STUDIES = selection.RETENTION_STUDIES
ONSET_STUDIES = selection.ONSET_STUDIES
RECEIVE_STUDIES = selection.RECEIVE_STUDIES
PICK_STUDIES = selection.PICK_STUDIES
MOMENT_STUDIES = selection.MOMENT_STUDIES
FRESH_CODES = {
    "screen1182": FRESH_CODE,
    "screen1189": "9934b42d0568d03cf0db0c350912e8c715eaf49dbd534eb97a73c9cd9b7bc178",
}
PITCH_STUDIES = ("rate", "reach", "brace")
SPEED_STUDIES = ("track", "reserve", "coupled", "front", "deficit", "support")
REDUCED_STUDIES = ("half-front", "half-deficit", "half-support")
TOE_STUDIES = ("shorttoe", "diagonal")
RESTART_STUDIES = ("baseline-restart", "level-restart", "sidefoot-restart", "footprint-restart", "touchdown", "trunk-restart", "departure", "arrival") + TOE_STUDIES + PITCH_STUDIES + SPEED_STUDIES + REDUCED_STUDIES
PANEL_SETS = {
    "front-pulse": ("pulse",),
    **{name: ("restart",) for name in RESTART_STUDIES},
    "retain": ("retain250", "retain500"),
    "axes": ("axes-g500",),
    "settle": ("restart",),
    "halfload": ("restart",),
    "front-step": ("restart", "restart-full"),
    "upper-hip": ("m2-weak", "m2-new"),
    "moment": ("m2-weak", "m2-new"),
    "m2": ("m2-weak", "m2-new"),
    PUBLIC_REGRESSION: ("m2-weak", "m2-new"),
    "settle-span": ("m2-weak", "m2-new"),
    "load-ramp": ("m2-weak", "m2-new"),
    **{study: ("m2-weak", "m2-new") for study in (*PULSE_STUDIES, *SWING_STUDIES, *selection.SIGNED_STUDIES)},
    **{key: ("m2-weak", "m2-new") for key in FRESH_CODES},
    "m2impact": ("m2impact-weak", "m2impact-new"),
    "footing": ("m2-weak", "m2-new"),
    "heave": ("m2-weak", "m2-new"),
    "balance-point": ("m2-weak", "m2-new"),
    "tripod-m2": ("m2-weak", "m2-new"),
    "tripod-impact": ("impact-weak", "impact-new"),
    "settle-gap-m2": ("m2-weak", "m2-new"),
    "settle-gap-impact": ("impact-weak", "impact-new"),
    "third-m2": ("m2-weak", "m2-new"),
    "third-impact": ("impact-weak", "impact-new"),
    "touchdown-m2": ("m2-weak", "m2-new"),
    "level-m2": ("m2-weak", "m2-new"),
    "level-impact": ("impact-weak", "impact-new"),
    "sidefoot-m2": ("m2-weak", "m2-new"),
    "sidefoot-impact": ("impact-weak", "impact-new"),
    "footprint-m2": ("m2-weak", "m2-new"),
    "footprint-impact": ("impact-weak", "impact-new"),
    "anchor-m2": ("m2-weak", "m2-new"),
    "anchor-impact": ("impact-weak", "impact-new"),
    "trunk-m2": ("m2-weak", "m2-new"),
    "trunk-impact": ("impact-weak", "impact-new"),
    "damping-m2": ("m2-weak", "m2-new"),
    "damping-impact": ("impact-weak", "impact-new"),
    "edge-brake": ("m2-weak", "m2-new"),
    "rear-guard": ("m2-weak", "m2-new"),
    "impact": ("impact-weak", "impact-new"),
    "heave-impact": ("impact-weak", "impact-new"),
    "terrain-weak": ("terrain-weak-W", "terrain-weak-S"),
    "terrain-new": ("terrain-new-W", "terrain-new-S"),
}
PANEL_SETS["terrain"] = PANEL_SETS["terrain-weak"] + PANEL_SETS["terrain-new"]
for _study in ("m2","impact","terrain"):
    PANEL_SETS["upper-"+_study] = PANEL_SETS[_study]
LOADED_HIP_STUDIES = {"load-hip-" + panel: panel for panel in ("impact", "upper-m2", "upper-impact")}
TRANSFER_STUDIES = {"transfer-" + panel: panel for panel in ("m2", "impact", "m2impact")}
TAPER_STUDIES = {"taper-" + panel: panel for panel in ("m2", "impact")}
BEARING_STUDIES = {"late-" + panel: panel for panel in ("m2", "m2impact")}
BRAKING_STUDIES = TRANSFER_STUDIES | TAPER_STUDIES | BEARING_STUDIES
for _study, _panel in (LOADED_HIP_STUDIES | BRAKING_STUDIES).items():
    PANEL_SETS[_study] = PANEL_SETS[_panel]
FLOOR_STUDIES = {"rear-"+k:k for k in ("m2", "impact")}
for _study, _panel in FLOOR_STUDIES.items():
    PANEL_SETS[_study] = PANEL_SETS[_panel]
CHANNEL_STUDIES = {mode+"-"+panel: (mode, panel)
                   for mode in ("nosteer", "notranslate") for panel in ("m2", "impact")}
PHASE_STUDIES = {mode+"-"+panel: (mode, panel)
                 for mode in ("walk", "stop") for panel in ("m2", "impact")}
for _study, (_, _panel) in (PHASE_STUDIES | CHANNEL_STUDIES).items():
    PANEL_SETS[_study] = PANEL_SETS[_panel]
ROLES = {"reference": ("actor",), "controls": ("actor", "off"),
         "candidate": ("dr",), "learned": ("dr", "nom"),
         "comparison": ("actor", "off", "dr", "nom")}


def request(kit):
    fit.checked(kit, "files.sha256")
    spec = fit.read(kit/"request.json")
    fit.require(spec["board"] == int(os.environ["GO2_BOARD"])
                and spec["seed"] in (226101, 226102), "different board or seed")
    for series, studies in selection.SIGNED_SERIES.items():
        if (spec["study"] in studies or kit.name.startswith("v2-control"+series)
                or any(name.startswith("control"+series) for name in spec["groups"])):
            fit.require(spec["study"] in studies and spec["roles"] == "reference" and spec["board"] == 1,
                        "public signed probe only")
            number = f"{series}{spec['seed']-226100}{1+studies.index(spec['study'])}"
            fit.require((not kit.name.startswith("v2-control") or kit.name == "v2-control"+number)
                        and spec["groups"] == {f"control{number}b{i}": panel
                                               for i, panel in enumerate(PANEL_SETS[spec["study"]])},
                        "unregistered signed pair")
    if spec["study"] == "settle-span" or kit.name.startswith("v2-control1211"):
        number = "121110" if spec["seed"] == 226101 else "121120"
        fit.require(spec["study"] == "settle-span" and spec["roles"] == "controls"
                    and spec["board"] == 1 and (not kit.name.startswith("v2-control")
                    or kit.name == "v2-control"+number)
                    and spec["groups"] == {f"control{number}b{i}": panel
                                           for i, panel in enumerate(PANEL_SETS["settle-span"])},
                    "unregistered settle-span pair")
    if spec["study"] in SWING_STUDIES:
        fit.require(spec["roles"] == "reference" and spec["board"] == 1, "public swing only")
    if spec["study"] in (*PULSE_STUDIES, "load-ramp"):
        fit.require(spec["roles"] == "reference" and spec["board"] == 1,
                    "public axis pulse only" if spec["study"] in PULSE_STUDIES else "public ramp only")
    if spec["study"] in FRESH_CODES:
        fit.require(spec["roles"] == "reference" and spec["board"] == 1,
                    "unregistered first M2 screen")
    if spec["study"] in BRAKING_STUDIES or spec["study"] in ("m2impact", PUBLIC_REGRESSION):
        fit.require(spec["roles"] == "controls" and spec["board"] == 1, "unregistered braking study")
    if spec["study"] in LOADED_HIP_STUDIES:
        fit.require(spec["roles"] == "controls" and spec["board"] == 1
                    and (spec["study"] == "load-hip-impact" or spec["seed"] == 226101),
                    "unregistered loaded hip study")
    fit.require(spec["study"] in PANEL_SETS and spec["roles"] in ROLES
                and (spec["study"] not in CHANNEL_STUDIES or spec["roles"] == "reference")
                and not (spec["roles"] == "comparison" and spec["study"] == "retain")
                and (spec["study"] != "settle" or spec["roles"] in ("reference", "controls"))
                and (spec["study"] not in (*RESTART_STUDIES, "front-pulse") or spec["roles"] == "controls")
                and (spec["study"] not in ("halfload", "footing", "heave", "front-step", "edge-brake", "rear-guard", "upper-hip", "moment", "touchdown-m2", "settle-gap-m2", "settle-gap-impact", "third-m2", "third-impact", "tripod-m2", "tripod-impact", "footprint-m2", "footprint-impact", "sidefoot-m2", "sidefoot-impact", "level-m2", "level-impact", "anchor-m2", "anchor-impact", "trunk-m2", "trunk-impact", "damping-m2", "damping-impact") or spec["roles"] == "controls")
                and tuple(sorted(spec["groups"].values())) == tuple(sorted(PANEL_SETS[spec["study"]]))
                and all(re.fullmatch("[a-z][a-z0-9-]{2,62}", name) for name in spec["groups"]),
                "unregistered public study")
    return spec


def carrier(base, study):
    if study in selection.SIGNED_STUDIES:
        if study in LEAD_STUDIES:
            from . import go2_gen2_deadline_lead as adapter
        elif study in COMPRESS_STUDIES:
            from . import go2_gen2_deadline_compress as adapter
        elif study in RETENTION_STUDIES:
            from . import go2_gen2_deadline_hind_retention as adapter
        elif study in ONSET_STUDIES:
            from . import go2_gen2_deadline_onset as adapter
        elif study in RECEIVE_STUDIES:
            from . import go2_gen2_deadline_hind_receive as adapter
        elif study in PICK_STUDIES:
            from . import go2_gen2_deadline_lateral_pick as adapter
        elif study in MOMENT_STUDIES:
            from . import go2_gen2_deadline_support_moment as adapter
        else:
            raise ValueError("unknown public probe")
        scenes = {r["scene"] for batch in inputs(base, PUBLIC_REGRESSION).values() for r in batch}
        fit.require(len(scenes) == 16, "incomplete exposed signed probe inventory")
        return adapter, (study, scenes)
    if study == "settle-span":
        from . import go2_gen2_deadline_settle_span as adapter
        scenes = {r["scene"] for batch in inputs(base, PUBLIC_REGRESSION).values() for r in batch}
        fit.require(len(scenes) == 16, "incomplete exposed settle inventory")
        return adapter, (study, scenes)
    if study in SWING_STUDIES:
        from . import go2_gen2_deadline_swing_pulse as adapter
        scenes = {r["scene"] for batch in inputs(base, PUBLIC_REGRESSION).values() for r in batch}
        fit.require(len(scenes) == 16, "incomplete exposed swing inventory")
        return adapter, (study, scenes)
    if study == "load-ramp":
        from . import go2_gen2_deadline_load_ramp as adapter
        scenes = {r["scene"] for batch in inputs(base, PUBLIC_REGRESSION).values() for r in batch}
        fit.require(len(scenes) == 16, "incomplete exposed brake inventory")
        return adapter, (study, scenes)
    if study in PULSE_STUDIES:
        from . import go2_gen2_deadline_axis_pulse as adapter
        scenes = {r["scene"] for batch in inputs(base, PUBLIC_REGRESSION).values() for r in batch}
        fit.require(len(scenes) == 16, "incomplete exposed pulse inventory")
        return adapter, (study, scenes)
    if study == "screen1189":
        from . import go2_gen2_deadline_fresh_bearing as adapter
        return adapter, adapter.config(base)
    if study == "screen1182":
        from . import go2_gen2_deadline_fresh_transfer as adapter
        return adapter, adapter.config(base)
    if study in BRAKING_STUDIES:
        if study in BEARING_STUDIES:
            from . import go2_gen2_deadline_late_bearing as adapter
        elif study in TAPER_STUDIES:
            from . import go2_gen2_deadline_taper as adapter
        else:
            from . import go2_gen2_deadline_transfer as adapter
        rows = [r for batch in inputs(base, BRAKING_STUDIES[study]).values() for r in batch]
        scenes = {r["scene"] for r in rows}
        expected = 32 if BRAKING_STUDIES[study] == "m2impact" else 16
        fit.require(len(scenes) == len(rows) == expected, "incomplete braking controls")
        if study in BEARING_STUDIES:
            source = base.parent/"go2-gen2-v2-field413"/"turn965control"/fit.RESEARCH/"go2_compound_finish.py"
            return adapter, (study, scenes, source)
        return adapter, (study, scenes)
    if study in LOADED_HIP_STUDIES:
        from . import go2_gen2_deadline_loaded_hip as adapter
        panel = LOADED_HIP_STUDIES[study]
        rows = [r for batch in inputs(base, panel).values() for r in batch]
        scenes = {r["scene"] for r in rows}
        fit.require(len(scenes) == len(rows) == 16, "incomplete loaded hip controls")
        registered = carrier(base, panel)[1] if panel.startswith("upper-") else None
        return adapter, (study, scenes, registered)
    if study in ("anchor-m2", "anchor-impact"):
        from . import go2_gen2_deadline_side_anchor as adapter
        return adapter, {r["scene"] for batch in inputs(base, study).values() for r in batch}
    if study in ("settle-gap-m2", "settle-gap-impact"):
        from . import go2_gen2_deadline_settle_gap as adapter
        source = base.parent/"go2-gen2-v2-field413"/"turn965control"/fit.RESEARCH/"go2_compound_finish.py"
        donors = {r["scene"] for batch in inputs(base, study).values() for r in batch}
        return adapter, (study, donors, source)
    if study in ("touchdown", "touchdown-m2", "third-m2", "third-impact"):
        from . import go2_gen2_deadline_touchdown as adapter
        from . import go2_gen2_deadline_contact_probe as probe
        source = base.parent/"go2-gen2-v2-field413"/"turn965control"/fit.RESEARCH/"go2_compound_finish.py"
        donors = (probe.restart(base) if study == "touchdown" else
                  {r["scene"] for batch in inputs(base, study.split("-", 1)[1]).values() for r in batch})
        return adapter, (study, donors, source)
    if study in ("level-restart", "footprint-restart", "sidefoot-restart", "footprint-m2", "footprint-impact", "sidefoot-m2", "sidefoot-impact", "level-m2", "level-impact"):
        from . import go2_gen2_deadline_footprint as adapter
        if study in ("level-restart", "footprint-restart", "sidefoot-restart"):
            from . import go2_gen2_deadline_contact_probe as probe
            return adapter, (study, probe.restart(base))
        return adapter, (study, {r["scene"] for batch in inputs(base, study).values() for r in batch})
    if study in ("trunk-restart", "trunk-m2", "trunk-impact"):
        from . import go2_gen2_deadline_trunk_return as adapter
        if study == "trunk-restart":
            from . import go2_gen2_deadline_contact_probe as probe
            return adapter, (study, probe.restart(base))
        return adapter, (study, {r["scene"] for batch in inputs(base, study).values() for r in batch})
    if study in ("departure", "arrival"):
        from . import go2_gen2_deadline_contact_probe as probe
        from . import go2_gen2_deadline_release_window as adapter
        return adapter, (study, probe.restart(base))
    if study in ("damping-m2", "damping-impact"):
        from . import go2_gen2_deadline_front_damping as adapter
        return adapter, {r["scene"] for batch in inputs(base, study).values() for r in batch}
    if study == "moment":
        from . import go2_gen2_deadline_moment as adapter
        donors = {r["scene"] for batch in inputs(base, "m2").values() for r in batch}
        source = base.parent/"go2-gen2-v2-field413"/"turn965control"/fit.RESEARCH/"go2_repair_finish.py"
        return adapter, (donors, source)
    if study == "front-step":
        from . import go2_gen2_deadline_front_step as adapter
        return adapter, {r["scene"] for batch in inputs(base, study).values() for r in batch}
    if study == "rear-guard":
        from . import go2_gen2_deadline_rear_guard as adapter
        return adapter, {r["scene"] for batch in inputs(base, "m2").values() for r in batch}
    if study == "edge-brake":
        from . import go2_gen2_deadline_edge_brake as adapter
        return adapter, {r["scene"] for batch in inputs(base, "m2").values() for r in batch}
    if study == "balance-point":
        from . import go2_gen2_deadline_balance_point as adapter
        return adapter, {r["scene"] for batch in inputs(base, "m2").values() for r in batch}
    if study in FLOOR_STUDIES:
        from . import go2_gen2_deadline_rear_floor as adapter
        donors = {r["scene"] for batch in inputs(base, FLOOR_STUDIES[study]).values() for r in batch}
        source = base.parent/"go2-gen2-v2-field413"/"turn965control"/fit.RESEARCH/"go2_compound_finish.py"
        return adapter, (donors, source)
    if study in CHANNEL_STUDIES:
        from . import go2_gen2_deadline_channel as adapter
        mode, panel = CHANNEL_STUDIES[study]
        return adapter, (mode, {r["scene"] for batch in inputs(base, panel).values() for r in batch})
    if study in PHASE_STUDIES:
        from . import go2_gen2_deadline_phase_probe as adapter
        mode, panel = PHASE_STUDIES[study]
        return adapter, (mode, {r["scene"] for batch in inputs(base, panel).values() for r in batch})
    if study in ("heave", "heave-impact"):
        from . import go2_gen2_deadline_heave as adapter
        panel = "m2" if study == "heave" else "impact"
        return adapter, {row["scene"] for batch in inputs(base, panel).values() for row in batch}
    if study in ("tripod-m2", "tripod-impact"):
        from . import go2_gen2_deadline_tripod as adapter
        return adapter, {row["scene"] for batch in inputs(base, study).values() for row in batch}
    if study == "footing":
        from . import go2_gen2_deadline_foothold as adapter
        return adapter, {row["scene"] for batch in inputs(base, "m2").values() for row in batch}
    if study in TOE_STUDIES:
        from . import go2_gen2_deadline_contact_probe as probe
        from . import go2_gen2_deadline_toe as adapter
        return adapter, (study, probe.restart(base))
    if study == "front-pulse":
        from . import go2_gen2_deadline_training_selection as judge
        from . import go2_gen2_deadline_speed as adapter
        donors = {k: row for k, row in judge._source(base/"v2-screen975-dev").items()
                  if row["deadline_trial"]["group"] == "pulse"}
        fit.require(len(donors) == 8, "incomplete pulse controls")
        return adapter, ("front", donors)
    if study in REDUCED_STUDIES:
        from . import go2_gen2_deadline_halfload as half
        from . import go2_gen2_deadline_speed as adapter
        rows = half.panels(base)["restart"]
        return adapter, (study.removeprefix("half-"), {r["scene"]: r for r in rows})
    if study in SPEED_STUDIES:
        from . import go2_gen2_deadline_contact_probe as probe
        from . import go2_gen2_deadline_speed as adapter
        return adapter, (study, probe.restart(base))
    if study in PITCH_STUDIES:
        from . import go2_gen2_deadline_contact_probe as probe
        from . import go2_gen2_deadline_pitch as adapter
        return adapter, (study, probe.restart(base))
    if study == "settle":
        from . import go2_gen2_deadline_contact_probe as probe
        return probe, probe.restart(base)
    if study == "upper-hip":
        from . import go2_gen2_deadline_hip_clearance as adapter
        return adapter, carrier(base, "upper-m2")[1]
    if study == "axes":
        from . import go2_gen2_deadline_partial_arm as adapter
        source = base/"v2-axes1012"
    elif study.startswith("upper-"):
        from . import go2_gen2_deadline_upper as adapter
        source = base/"v2-upper1002"
    else:
        return None
    return adapter, adapter.inventory(source,adapter.PIN)


def inputs(base, study):
    if study in (*PULSE_STUDIES, *SWING_STUDIES, *selection.SIGNED_STUDIES, "load-ramp", "settle-span"):
        return inputs(base, PUBLIC_REGRESSION)
    if study == PUBLIC_REGRESSION:
        from .go2_gen2_deadline_exposed import exposed
        exposed(base)
        return inputs(base, "screen1189")
    if study in FRESH_CODES:
        from . import go2_gen2_deadline_fresh_m2 as fresh
        source = base / "v2-draw1182"
        if not source.exists():
            source = base
        return fresh.panels(source, source / "v2-qualification1182", FRESH_M2)
    if study == "m2impact":
        from .go2_gen2_deadline_shared_plant import merge
        return merge(inputs(base, "m2"), inputs(base, "impact"))
    if study in BRAKING_STUDIES:
        return inputs(base, BRAKING_STUDIES[study])
    if study in LOADED_HIP_STUDIES:
        return inputs(base, LOADED_HIP_STUDIES[study])
    if study in ("settle-gap-m2", "settle-gap-impact"):
        return inputs(base, study.rsplit("-", 1)[1])
    if study == "baseline-restart":
        from . import go2_gen2_deadline_contact_probe as probe
        return {"restart": list(probe.restart(base).values())}
    if study in ("third-m2", "third-impact", "tripod-m2", "tripod-impact", "footprint-m2", "footprint-impact", "sidefoot-m2", "sidefoot-impact", "level-m2", "level-impact", "anchor-m2", "anchor-impact", "trunk-m2", "trunk-impact", "damping-m2", "damping-impact"):
        return inputs(base, study.split("-", 1)[1])
    if study == "upper-hip":
        return inputs(base, "upper-m2")
    if study == "front-step":
        from . import go2_gen2_deadline_contact_probe as probe
        return dict(inputs(base, "halfload"), **{"restart-full":list(probe.restart(base).values())})
    if study == "heave-impact":
        return inputs(base, "impact")
    if study in FLOOR_STUDIES:
        return inputs(base, FLOOR_STUDIES[study])
    if study in CHANNEL_STUDIES:
        return inputs(base, CHANNEL_STUDIES[study][1])
    if study in PHASE_STUDIES:
        return inputs(base, PHASE_STUDIES[study][1])
    if study in ("touchdown-m2", "footing", "heave", "balance-point", "edge-brake", "rear-guard", "moment"):
        return inputs(base, "m2")
    if study == "halfload":
        from . import go2_gen2_deadline_halfload as half
        return half.panels(base)
    custom = carrier(base,study)
    if study == "front-pulse":
        return {"pulse":list(custom[1][1].values())}
    if study in RESTART_STUDIES:
        return {"restart":list(custom[1][1].values())}
    if study == "settle":
        return {"restart":list(custom[1].values())}
    if study == "axes":
        return {"axes-g500":list(custom[1].values())}
    if custom:
        source = base/"v2-upper1002"
        index = fit.read(source/"upper.json")
        return {name:custom[0].ledger._json(source/(name+".json"),index["panels"][name])
                for name in PANEL_SETS[study]}
    if study == "retain":
        from .go2_gen2_deadline_retention import panels
        return panels(base)
    source = base/QUAL_DIR
    fit.require(fit.pin(source/"qualification.json") == QUALIFICATION, "changed public panel index")
    index = fit.read(source/"qualification.json")
    fit.require(fit.pin(source/"splits.json") == index["inventory"]
                and index["public"] and not index["executed"], "changed public exposure")
    groups = {}
    for panel in PANEL_SETS[study]:
        path = source/(panel+".json")
        fit.require(fit.pin(path) == index["panels"][panel], "changed public scene")
        groups[panel] = fit.read(path)
    return groups


def _bound_order(worker, registered):
    """Recover the original literal order lost by sorted JSON serialization."""
    import ast
    raw = worker.read_bytes()
    line, = [x for x in raw.splitlines() if x.startswith(b"FROZEN = ")]
    bound = ast.literal_eval(line.removeprefix(b"FROZEN = ").decode())
    fit.require(json.dumps(bound, sort_keys=True, allow_nan=False) ==
                json.dumps(registered, sort_keys=True, allow_nan=False)
                and line == f"FROZEN = {bound!r}".encode(), "different frozen role")
    return bound


def _ordered_entries(source, role):
    # JSON sorts the input mapping. Only the frozen digest list preserves
    # the assembly order used when generating the mass adapter.
    paths = [source/"plans"/(name+".json") for name in role["inputs"]]
    indexed = {fit.pin(path): path for path in paths}
    order = role["pins"]["panels"]
    fit.require(len(paths) == len(indexed) == len(order) and set(order) == set(indexed),
                "different public panel inventory")
    return [row for digest in order for row in fit.read(indexed[digest])]


def compare_code(source, role, template, custom):
    from . import go2_gen2_deadline_training_selection as judge
    from . import go2_gen2_deadline_training_protected as registry
    code = judge._check_code(source,role)
    if custom is None:
        fit.require(code == judge.BASELINE_CODE,"changed baseline")
    else:
        # Regenerate the two import hooks and the carrier's signed bindings.
        # Only those bytes may differ from the archived executable inventory.
        bound = _bound_order(source/"worker/go2_gen2_phase_worker.py", role["pins"])
        expected = registry._frozen_sources(template, bound)
        entries = _ordered_entries(source, role)
        patched = custom[0].overlay(expected,entries,custom[1])
        fit.require(set(patched)==set(role["modules"]) and all(
            (source/"worker"/name).read_bytes() == raw for name,raw in patched.items()),
            "different public carrier or controls")
    return code


def stage(template, destination, panels, actors, custom=None):
    """Change only the bound actor list and public scene allowlist on v10."""
    from . import go2_gen2_deadline_training_protected as registry
    from . import go2_gen2_deadline_training_screen as screen
    from . import go2_gen2_deadline_training_selection as judge
    from ..experiments.go2_gen2_deadline_training_eval import original

    roles = {}
    for candidate in actors:
        label, binding, spec, version = screen._actor(**candidate)
        fit.require(label not in roles and version in (10, 16), "wrong generation")
        roles[label] = binding, spec
    fit.require(tuple(roles) in ROLES.values(), "different paired roles")
    pins = dict(roles={k:v[0] for k,v in roles.items()}, split="screen", rows=[], panels=[])
    (destination/"plans").mkdir(parents=True, exist_ok=False)
    for panel, rows in panels.items():
        batch = []
        combined = panel in PANEL_SETS["m2impact"]
        if combined:
            fit.require(len(rows) == 16 and tuple(roles) == ROLES["controls"],
                        "combined panel requires both original cohorts and controls")
        for index, row in enumerate(rows):
            group = ("m2" if index < 8 else "impact") if combined else panel.split("-")[0]
            fit.require(row["split"] == "screen" and "robust" not in row
                        and "ablate" not in row and row["deadline_trial"]["group"] == group,
                        "not a public unbound row")
            for key, (bound, spec) in roles.items():
                entry = dict(row, name=key+"-"+row["name"], robust=spec)
                if "ablate" in bound:
                    entry["ablate"] = bound["ablate"]
                original(entry)
                batch.append(entry)
        fit.require(1 <= len(batch) <= 32 and len({x["name"] for x in batch}) == len(batch),
                    "bad launch cardinality")
        pins["panels"].append(fit.store(destination/"plans"/(panel+".json"), batch))
        pins["rows"].extend(judge.digest(c) for c in batch)
    if custom is not None:
        if not getattr(custom[0], "PRESERVE_BINDING_ORDER", False):
            pins = json.loads(json.dumps(pins, sort_keys=True, allow_nan=False))
        from .go2_gen2_deadline_bundle import write
        rows = [r for name in panels for r in fit.read(destination/"plans"/(name+".json"))]
        patched = custom[0].worker_sources(template,pins,rows,custom[1])
        modules = {k:write(destination/"worker"/k,raw) for k,raw in patched.items()}
    else:
        modules = registry.stage(None, destination, pins, template=template)
    role = dict(pins=pins, modules=modules, inputs={k:judge.digest(v) for k,v in panels.items()})
    compare_code(destination,role,template,custom)
    return fit.store(destination/"role.json", role)


def verify_retention_models(model):
    """The inertial audit needs both XML inputs even when Sim loads only the assembly."""
    for path, expected in (
        (model, "a1b5b53574e06034dc9086625b021114a4e16df46218bffd98de5b5198d5b157"),
        (model.with_name("arm.physics.urdf"),
         "085b5ed0de258eb1a3182109f2f14b3e238b0328aad165d48eab50d2b52811ec"),
    ):
        fit.require(path.is_file() and fit.pin(path) == expected,
                    f"missing or changed retention scoring model {path}")


def prepare(kit, spec):
    if spec["study"] == "retain":
        from ..experiments.go2_gen2_payload import MODEL
        verify_retention_models(MODEL)
    from . import go2_gen2_deadline_child as child
    from .go2_gen2_deadline_training_selection import V10
    base = kit.parent
    seed = spec["seed"]
    tag = "dr"+str(seed)
    weight = fit.top_of(kit)/("jobs-brake780-"+tag)/"optimized/work/trials/results"/(tag+"-v10.npz")
    parent = dict(checkpoint=weight, pin=V10[seed])
    actors = []
    if "actor" in ROLES[spec["roles"]]:
        actors.append(parent)
        if "off" in ROLES[spec["roles"]]:
            actors.append(dict(actors[0], variant="off"))
    if "dr" in ROLES[spec["roles"]]:
        promoted = base/spec["selection"]
        child.verified(promoted)
        decision = fit.read(promoted/"decision.json")
        fit.require(decision["next"] == "further_checks" and decision["seed"] == seed,
                    "not eligible for expanded public screens")
        chain = fit.read(promoted/"request.json")["chain"]
        descendants = child.lineage([base/p for p in chain],seed)
        actors.extend(descendants if "nom" in ROLES[spec["roles"]] else descendants[:1])
    source = kit/tag
    pin = stage(base/"v2-dev994"/tag/"worker",source,inputs(base,spec["study"]),actors,
                carrier(base,spec["study"]))
    if spec["study"] in FRESH_CODES:
        from .go2_gen2_deadline_training_selection import _check_code
        fit.require(_check_code(source, fit.read(source/"role.json")) == FRESH_CODES[spec["study"]],
                    "different M2 screen controller")
    if spec["study"] in ("halfload", "front-step", *REDUCED_STUDIES):
        from . import go2_gen2_deadline_halfload as half
        half.verify_bound(base, fit.read(source/"plans/restart.json"), seed)
    inventory = fit.marks(kit/"stage.sha256",sorted(p for p in source.rglob("*") if p.is_file()))
    fit.store(kit/"registration.json", dict(spec, tag=tag, role=pin, source=inventory, core=kit.name))


def admission(kit):
    spec = request(kit)
    cfg = fit.read(kit/"registration.json")
    tag = "dr"+str(spec["seed"])
    source = kit/tag
    role = fit.read(source/"role.json")
    fit.checked(kit, "stage.sha256", cfg["source"])
    fit.require(cfg == dict(spec, tag=tag, role=fit.pin(source/"role.json"),
                            source=fit.pin(kit/"stage.sha256"), core=kit.name)
                and set(role["inputs"]) == set(PANEL_SETS[spec["study"]])
                and role["pins"]["split"] == "screen"
                and set(role["pins"]["roles"]) == set(ROLES[spec["roles"]]),
                "unknown public binding")
    return cfg, role, source


def score(kit, top, stand_file=None):
    import numpy as np
    from . import go2_gen2_deadline_training_selection as judge
    from ..analysis import go2_gen2_deadline_bare as bare
    from ..analysis import go2_gen2_deadline_map as motion
    cfg = fit.read(kit/"registration.json")
    if cfg["study"] == "retain":
        from ..experiments.go2_gen2_payload import MODEL
        verify_retention_models(MODEL)
    seed = cfg["seed"]
    source = kit/("dr"+str(seed))
    role = fit.read(source/"role.json")
    fit.require(fit.pin(source/"role.json") == cfg["role"] and cfg["core"] == kit.name,"changed binding")
    custom = carrier(kit.parent,cfg["study"])
    code = compare_code(source,role,kit.parent/"v2-dev994"/source.name/"worker",custom)
    if cfg["study"] in FRESH_CODES:
        fit.require(code == FRESH_CODES[cfg["study"]] and cfg["roles"] == "reference"
                    and cfg["board"] == 1, "different M2 screen controller or role")
    receipt = fit.read(kit/"collected.json")["acquired"]
    panels = inputs(kit.parent,cfg["study"])
    fit.require(set(receipt) == set(cfg["groups"]) and sorted(cfg["groups"].values()) == sorted(panels)
                and role["inputs"] == {k:judge.digest(v) for k,v in panels.items()},
                "wrong registered cohort")
    stand_file = stand_file or motion.STAND_FILE
    fit.require(fit.pin(stand_file) == motion.STAND, "unverified Stand")
    with np.load(stand_file,allow_pickle=False) as z:
        stand = dict(z)
    if custom:
        def measure(case,z,stand):
            return custom[0].score(case,z,custom[1],stand)
    elif cfg["study"] == "baseline-restart":
        measure = motion.score
    elif cfg["study"] == "retain":
        from .go2_gen2_deadline_retention import score as measure
    else:
        measure = bare.score
    scores = {}
    expected_image = judge.IMAGE
    if selection.rehosted(kit, cfg):
        from .go2_gen2_deadline_migration import verify_acquisition
        expected_image = verify_acquisition(kit, top, cfg, role)
    for name,panel in cfg["groups"].items():
        folder = top/("jobs-"+name)/"optimized/work/trials"
        auth = fit.read(kit/(name+".auth.json"))
        plan = top/name/"plans/d2.json"
        rows = fit.read(plan)
        if cfg["study"] in ("halfload", *REDUCED_STUDIES) or (cfg["study"] == "front-step" and panel == "restart"):
            from . import go2_gen2_deadline_halfload as half
            half.verify_bound(kit.parent,rows,seed)
        files = fit.read(folder/"receipt.json")
        engine = fit.read(folder/"engine.json")
        fit.require(motion.NATIVE in engine.values() and files["accepted"]
                    and auth["gpu_uuid"] in judge.GPUS and judge.GPUS[auth["gpu_uuid"]] == cfg["board"]
                    and auth["role"] == cfg["role"] and auth["image"] == expected_image
                    and auth["trial"] == name and auth["cases"] == fit.pin(plan)
                    == fit.pin(source/"plans"/(panel+".json"))
                    and auth["cases"] in role["pins"]["panels"]
                    and fit.pin(folder/"receipt.json") == receipt[name]["receipt"]
                    and len(rows) == len(panels[panel])*len(ROLES[cfg["roles"]]) == receipt[name]["count"]
                    and {r["name"]+".npz" for r in rows} == set(files["files"])
                    == {x.name for x in (folder/"results").glob("*.npz")}, "unverified physical input")
        expected = {c["name"]:c for c in panels[panel]}
        for entry in rows:
            label,version = judge._tag(entry,role["pins"],seed)
            prefix,raw = entry["name"].split("-",1)
            donor = expected[raw]
            wanted = dict(donor, name=entry["name"],robust=entry["robust"])
            if label == "off":
                wanted["ablate"] = "off"
            fit.require(prefix == ("actor" if label == "parent" else label)
                        and prefix in ROLES[cfg["roles"]] and wanted == entry
                        and judge.digest(entry) in role["pins"]["rows"],"changed physical donor")
            path = folder/"results"/(entry["name"]+".npz")
            stored = fit.pin(path)
            fit.require(stored == files["files"][path.name], "changed trajectory")
            case = dict(entry,boot=True)
            with np.load(path,allow_pickle=False) as z:
                fit.require(json.loads(str(z["case"])) == case and str(z["plan_hash"]) == auth["cases"]
                            and int(z["rl_updates"]) == version, "unverified effective policy")
                record = measure(case,z,stand)
            out = scores.setdefault(label,{})
            scene = case["scene"]
            fit.require(scene not in out,"duplicate public scene")
            out[scene] = dict(record,evidence=dict(name=case["name"], job=name, hash=stored,
                receipt=receipt[name]["receipt"], plan=auth["cases"], code=code,
                gpu=auth["gpu_uuid"], engine=judge.digest(engine)))
    result = dict(public=True, promote=False, sealed=False, seed=seed, study=cfg["study"], records=scores)
    if cfg["study"] == "settle":
        result["matched"] = custom[0].compare(kit,top,result,stand)
    return result


def main():
    cli = ArgumentParser()
    cli.add_argument("action", choices=("check","collect","run","preflight","score"))
    cli.add_argument("kit",type=Path)
    cli.add_argument("trial",nargs="?")
    args = cli.parse_args()
    kit = args.kit.resolve(strict=True)
    if args.action in ("check","collect"):
        selection._collect(kit,args.trial,args.action=="check",*admission(kit))
        return
    if args.action != "score":
        spec = request(kit)
        prepare(kit,spec)
        selection._run(kit,args.action=="preflight",*admission(kit),DRIVER)
        if args.action == "preflight":
            return
        (kit/"review.ok").rename(kit/"acquisition.ok")
    fit.checked(kit,"acquisition.ok")
    result = score(kit,fit.top_of(kit))
    with (kit/"scores.json").open("x") as f:
        json.dump(result,f,sort_keys=True,allow_nan=False,default=lambda x:x.tolist())
    paths = [kit/p for p in ("files.sha256","stage.sha256","registration.json",
              "acquisition.ok","scores.json")]
    if kit.name.startswith("v2-control1206") and result["study"] == PUBLIC_REGRESSION:
        from .go2_gen2_deadline_migration import certificate
        paths.append(certificate(kit, result))
    fit.marks(kit/"review.ok", paths)
    print({k:sum(x["passed"] for x in r.values()) for k,r in result["records"].items()},flush=True)


if __name__ == "__main__":
    main()
