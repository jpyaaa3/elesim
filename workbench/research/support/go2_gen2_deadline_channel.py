"""Remove one frozen v10 action contribution on an exposed physical panel."""
import numpy as np


IDS = {"nosteer": 1, "notranslate": 2}


def overlay(expected, entries, config):
    mode, donors = config
    if (mode not in IDS or len(donors) != 16 or len(entries) != len(donors)
            or {r["scene"] for r in entries} != donors
            or any("ablate" in r or not r["name"].startswith("actor-")
                   or r["split"] != "screen" for r in entries)):
        raise ValueError("unexpected public channel panel")
    key = "go2_robust_actor.py"
    text = expected[key].decode()
    for old, new in (
        ("        self.options, self.choices, self.trace, self.sensors = {}, [], [], []",
         """        self.options, self.choices, self.trace, self.sensors = {}, [], [], []
        self.channel_parts = []"""),
        ("        ids = np.full(len(CHANNELS), -1, int)",
         """        ids = np.full(len(CHANNELS), -1, int)
        self.channel_parts.append(np.zeros((len(CHANNELS), 12)))"""),
        ("                out[:] += gain*basis", f"""                self.channel_parts[-1][ch] = gain*basis
                if ch != {IDS[mode]}:
                    out[:] += gain*basis"""),
        ("        return dict(rl_options=", """        return dict(rl_parts=np.asarray(self.channel_parts),
                    rl_options="""),
    ):
        if text.count(old) != 1:
            raise ValueError("changed frozen action path")
        text = text.replace(old, new)
    compile(text, key, "exec")
    return dict(expected, **{key: text.encode()})


def worker_sources(template, pins, rows, config):
    from . import go2_gen2_deadline_training_protected as registry
    return overlay(registry._frozen_sources(template, pins), rows, config)


def check_output(z, mode):
    ch = IDS[mode]
    parts = z["rl_parts"]
    raw = z["robust_policy_raw"]
    phase = z["robust_phase"]
    n = (len(phase)+1)//2
    if (int(z["rl_updates"]) != 10 or len(phase) < 1 or raw.shape != (len(phase), 12)
            or parts.shape != (n, 7, 12) or not np.isfinite(parts).all()
            or np.any(parts[phase[::2] != "walk", ch])):
        raise ValueError("unexpected channel evidence")
    # The v10 early reversal contribution is exactly zero. At most two
    # distinct terms are active on each tick, so the sum is order-independent.
    expected = np.delete(parts, ch, axis=1).sum(axis=1)
    if not np.array_equal(raw, np.repeat(expected, 2, axis=0)[:len(raw)]):
        raise ValueError("channel removal mismatch")


def score(case, z, config, stand):
    from ..analysis import go2_gen2_deadline_bare as bare
    mode, donors = config
    if case["scene"] not in donors:
        raise ValueError("unregistered action ablation")
    check_output(z, mode)
    return bare.score(case, z, stand)
