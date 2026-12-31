"""Reconstruct the signed phase790 test inputs independently of Robot setup.

The planning metadata includes a digest of Robot's native serial configuration.
The registered experiment was issued with the certificate below. A live
certificate with a different digest must still fail production admission.
"""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from workbench.research.experiments import go2_gen2_phase_roles as roles
from workbench.research.support.go2_gen2_surface_schedule import scenes


# Original arm certificate shared by the sixteen phase790 rows.
CERTIFICATE = {
    "accepted": True,
    "arm_hash": "085b5ed0de258eb1a3182109f2f14b3e238b0328aad165d48eab50d2b52811ec",
    "capture": [-.10206937, -1.52703309, -.23178031, -.13882657],
    "checked_configurations": 37,
    "checker_hash": "95cf754bbaae9f02198112bf99057c7fb036f65e99635530773e435000fc5b52",
    "home": [-.12, 0., -.5934119456780721, .5934119456780721],
    "metadata_hash": "0d12986784d2640de50a0cfca5fc05b4dc1f1f7811b490246589c916d1d286c8",
    "minimum_margin_m": .0008690736082332326,
    "reason": "continuous_sphere_separation",
    "tracking": [.001, .015, .015, .015],
}


def _recorded_probe(seed, key, live):
    # An unused direct endpoint jump was rejected in the original draw.
    # Pilot may exhaust its time budget before naming the collision pair.
    # Require rejection on the same segment. Preserve the signed historical
    # result separately and leave all 100 Hz path checks unchanged.
    fifth = {226101: {"WE", "AQ", "SE"}, 226102: {"WE", "DQ", "SE"}}
    link = "node5" if key in fifth[seed] else "node4"
    recorded = dict(accepted=False, first_rejected_segment=1,
                    reason="manual arm path blocked: self-collision margin between housing and "+link)
    timed_out = dict(recorded, reason="manual arm path blocked: clearance could not be certified within budget")
    assert live["pilot_direct"] in (recorded, timed_out)
    return dict(live, pilot_direct=recorded)


def expected_live_certificate():
    """Pin the registered geometry while checking the current metadata digest."""
    root = Path(__file__).resolve().parents[4]
    raw = (root/"payload/data/models/planning/zed-mini/metadata.json").read_bytes()
    live = sha256(raw).hexdigest()
    metadata = json.loads(raw)
    metadata["sources"].pop("robot_config.yaml")
    canonical = json.dumps(metadata, sort_keys=True, allow_nan=False).encode()
    assert sha256(canonical).hexdigest() == "d8296565455884e466184b0e96d8ef0e6614523179ea3c147cd24fbdb7132859"
    return dict(CERTIFICATE, metadata_hash=live)


@lru_cache(maxsize=1)
def _draw():
    expected = expected_live_certificate()
    records = []
    for seed in (226101, 226102):
        for row in scenes(seed, 2, four_axis=True, phase_varied=True):
            assert row["arm_certificate"] == expected
            probe = _recorded_probe(seed, row["key"], row["gen2_probe"])
            records.append(dict(row, arm_certificate=deepcopy(CERTIFICATE), gen2_probe=probe))
    assert tuple(map(roles._source, records)) == tuple(roles.ROWS)
    return records


def registered_inputs():
    return deepcopy(_draw())
