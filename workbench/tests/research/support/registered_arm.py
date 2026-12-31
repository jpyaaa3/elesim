"""Public jg05/plans/jg05.json arm input, independent of the live Pilot bundle.

The checker and planning metadata match 9925a464. Keep this fixture local to
CPU replay tests. The sampler still verifies the full registered digest.
"""
from unittest.mock import patch

from workbench.research.experiments import go2_compound_domains


def registered_arm():
    return {
        "accepted": True,
        "arm_hash": "085b5ed0de258eb1a3182109f2f14b3e238b0328aad165d48eab50d2b52811ec",
        "capture": [-0.10206937, -1.52703309, -0.23178031, -0.13882657],
        "checked_configurations": 37,
        "checker_hash": "2f5edacac0d1d0423ca6fe21fa61aac425c3f6df99d6daa8ab75abbe8325a933",
        "home": [-0.12, 0.0, -0.5934119456780721, 0.5934119456780721],
        "metadata_hash": "c5f5851e1b5abb19121ab4a99eaf5fe1e7e84ce6735e1ce5ea3ce428443a1ef7",
        "minimum_margin_m": 0.0008690736082332326,
        "reason": "continuous_sphere_separation",
        "tracking": [0.001, 0.015, 0.015, 0.015],
    }


def replay_registered_arm():
    return patch.object(go2_compound_domains, "certify_arm", registered_arm)
