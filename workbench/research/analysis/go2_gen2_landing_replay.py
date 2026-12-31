"""Reconstruct level721 or an explicit release profile on the public shards.

This is an independent command audit. It does not grant a curriculum pass.
The archived workers selected the brake by source, outside the case JSON.
"""
from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .go2_gen2_dynamics import STAND_FILE
from .go2_gen2_pair import STAND
from .go2_gen2_stand_trim import check


OPTIONS = MappingProxyType(dict(gen2_brake_clock="cts", gen2_pending_rear_contact="pair",
                                gen2_debit_wait=True, gen2_hind_search="full",
                                gen2_floor_release="partial12"))
_RELEASE = {"gen2_planted_ticks": (0, 2), "gen2_reach_ticks": (10, 11),
            "gen2_brake_lead": (1, 2), "gen2_hind_damping": (True,),
            "gen2_catch_center": (True,), "gen2_final_support": (True,), "gen2_floor_reach": (True,),
            "gen2_fore_reserve": (True,), "gen2_trunk_reserve": (True,), "gen2_hold_damping": (True,),
            "gen2_measured_reserve": (True,), "gen2_transfer_drift": (True,),
            "gen2_margin_choice": (True,), "gen2_bearing_hind": (True,),
            "gen2_stance_load": (True,), "gen2_turn_taper": (True,),
            "gen2_side_floor": (True,), "gen2_side_damping": (True,),
            "gen2_turn_support": (True,)}


def _profile(profile):
    if profile is None:
        return {}
    if not isinstance(profile, Mapping):
        raise ValueError("expected a brake profile mapping")
    result = dict(profile)
    for key, value in result.items():
        choices = _RELEASE.get(key)
        if not choices or type(value) is not type(choices[0]) or value not in choices:
            raise ValueError(f"invalid brake profile option {key}")
    if "gen2_brake_lead" in result and result.get("gen2_planted_ticks") != 0:
        raise ValueError("brake profile requires immediate planted release for lead")
    if "gen2_turn_support" in result and (result.get("gen2_turn_taper") is not True
                                         or result.get("gen2_side_damping") is not True):
        raise ValueError("turn support profile requires turn taper and side damping")
    if "gen2_side_damping" in result and result.get("gen2_side_floor") is not True:
        raise ValueError("side damping profile requires side floor")
    if "gen2_side_floor" in result and result.get("gen2_turn_taper") is not True:
        raise ValueError("side floor profile requires turn taper")
    if "gen2_turn_taper" in result and (not result.get("gen2_stance_load")
                                        or not result.get("gen2_transfer_drift")):
        raise ValueError("turn taper requires the measured stance and transfer profile")
    if "gen2_transfer_drift" in result and result.get("gen2_measured_reserve") is not True:
        raise ValueError("transfer drift requires a measured reserve")
    if "gen2_measured_reserve" in result and result.get("gen2_hold_damping") is not True:
        raise ValueError("measured reserve requires damped trunk return")
    if "gen2_hold_damping" in result and result.get("gen2_trunk_reserve") is not True:
        raise ValueError("hold damping requires the loaded trunk return")
    if "gen2_trunk_reserve" in result and (result.get("gen2_brake_lead") != 1
            or result.get("gen2_bearing_hind") is not True or any(k in result for k in
                ("gen2_fore_reserve", "gen2_floor_reach", "gen2_final_support",
                 "gen2_catch_center", "gen2_hind_damping"))):
        raise ValueError("trunk reserve requires the loaded brake alone")
    if "gen2_fore_reserve" in result and (result.get("gen2_brake_lead") != 1
            or result.get("gen2_bearing_hind") is not True or any(k in result for k in
                ("gen2_floor_reach", "gen2_final_support", "gen2_catch_center", "gen2_hind_damping"))):
        raise ValueError("forefoot reserve requires the loaded brake alone")
    if "gen2_floor_reach" in result and (result.get("gen2_brake_lead") != 1
            or result.get("gen2_bearing_hind") is not True
            or any(k in result for k in ("gen2_final_support", "gen2_catch_center", "gen2_hind_damping"))):
        raise ValueError("floor reach requires the loaded brake alone")
    if "gen2_final_support" in result and (result.get("gen2_planted_ticks") != 0
            or result.get("gen2_bearing_hind") is not True or "gen2_catch_center" in result
            or "gen2_hind_damping" in result):
        raise ValueError("brake profile requires planted release and hind preload alone")
    if "gen2_catch_center" in result and (result.get("gen2_planted_ticks") != 0
            or result.get("gen2_bearing_hind") is not True or "gen2_hind_damping" in result):
        raise ValueError("brake profile requires planted release with hind preload alone")
    if "gen2_hind_damping" in result and (result.get("gen2_planted_ticks") != 0
            or result.get("gen2_bearing_hind") is not True):
        raise ValueError("brake profile requires immediate planted release and hind preload")
    return result


def inputs(z, *, profile=None):
    """Recorded release options may confirm the requested brake but never select it."""
    options = {**OPTIONS, **_profile(profile)}
    case = json.loads(str(z["case"]))
    for key in _RELEASE:
        if key in case and key not in options:
            raise ValueError(f"unrequested brake option {key}")
    for key, value in options.items():
        if key in case and (type(case[key]) is not type(value) or case[key] != value):
            raise ValueError(f"conflicting brake option {key}")
    keys = ("trim_warm", "stand", "trace", "terminal_trace", "write", "rows",
            "stages", "release_offset", "robust_targets", "gen2_dispatch")
    data = {key: z[key] for key in keys if key in z}
    data["case"] = json.dumps(dict(case, **options))
    if options.get("gen2_stance_load") is True:
        # Only the caller can select a different hold law. Do not copy this
        # acknowledgement from the NPZ, even on a protected hold prefix.
        data["_stance_load_profile"] = True
    if options.get("gen2_side_floor") is True:
        data["_side_floor_profile"] = True
    if options.get("gen2_side_damping") is True:
        data["_side_damping_profile"] = True
    if options.get("gen2_turn_support") is True:
        data["_turn_support_profile"] = True
    return data


def audit_file(path, digest, ref, *, profile=None):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"changed record {path.name}")
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        data = inputs(z, profile=profile)
    result = check(data, ref, bound308=True)
    return dict(result, sha256=digest, ticks=len(data["terminal_trace"]))


def audit(root, job, report, *, profile=None):
    profile = _profile(profile)
    records = report["records"]
    if len(records) != 144 or sha256(STAND_FILE.read_bytes()).hexdigest() != STAND:
        raise ValueError("incomplete public panel or changed Stand reference")
    with np.load(STAND_FILE, allow_pickle=False) as z:
        ref = dict(z)
    results = {}
    for i in range(2):
        trials = root/f"jobs-{job}{i}"/"optimized/work/trials"
        files = json.loads((trials/"receipt.json").read_bytes())["files"]
        if len(files) != 72 or set(files) != {p.name for p in (trials/"results").glob("*.npz")}:
            raise ValueError("missing or unexpected trial files")
        for name, digest in sorted(files.items()):
            key = Path(name).stem
            if key in results or key not in records or records[key]["sha256"] != digest:
                raise ValueError(f"duplicate or mismatched trial {key}")
            results[key] = audit_file(trials/"results"/name, digest, ref, profile=profile)
    return dict(options={**OPTIONS, **profile}, records=results,
                ticks=sum(x["ticks"] for x in results.values()))
