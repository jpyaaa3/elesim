"""Cross the v10 WALK and non-WALK channels on exposed paired controls.

The phase is sampled when the policy updates. The existing actuator slew,
odd-tick hold and plant checks remain in force across every phase edge.
"""
import numpy as np


def overlay(expected, entries, config):
    mode, donors = config
    if (mode not in ("walk", "stop") or len(donors) != 16
            or len(entries) != len(donors) or {r["scene"] for r in entries} != donors
            or any("ablate" in r or not r["name"].startswith("actor-") for r in entries)):
        raise ValueError("invalid public phase comparison")
    key = "go2_robust_control.py"
    text = expected[key].decode()
    for old, new in (
        ("        self.proposals = []", "        self.proposals = []\n        self.before_phase = []"),
        ("                self.raw = update", f"""                self.before_phase.append(update.copy())
                if (phase == 'walk') != {mode == 'walk'}:
                    update = np.zeros_like(update)
                self.raw = update"""),
        ("dict(robust_policy_raw=", "dict(before_phase=np.asarray(self.before_phase), robust_policy_raw="),
    ):
        if text.count(old) != 1:
            raise ValueError("changed actor interface")
        text = text.replace(old, new)
    compile(text, key, "exec")
    return dict(expected, **{key: text.encode()})


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def check_output(z, mode):
    original = z["before_phase"]
    phase = z["robust_phase"]
    walk = phase[::2] == "walk"
    if (mode not in ("walk", "stop") or original.shape != (len(walk), 12)
            or not np.isfinite(original).all()):
        raise ValueError("missing unmasked output")
    expected = original.copy()
    expected[walk != (mode == "walk")] = 0.
    if not np.array_equal(np.repeat(expected, 2, axis=0)[:len(phase)], z["robust_policy_raw"]):
        raise ValueError("phase gate mismatch")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    mode, donors = config
    if case["scene"] not in donors:
        raise ValueError("unknown public trial")
    check_output(z, mode)
    return bare.score(case, z, stand)
