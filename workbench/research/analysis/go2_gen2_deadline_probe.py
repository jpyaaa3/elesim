"""Independent 100 Hz authority check for a single signed reversal quartet."""
import json

import numpy as np

if __package__:
    from ..experiments.go2_compound_matrix import velocity
else:
    from go2_compound_matrix import velocity


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _identity(z):
    c = json.loads(str(z["case"]))
    c.pop("name")
    spec = c.pop("robust")
    w, r = z["write"], z["rows"]
    _require(spec["mode"] == "gen2" and spec["sha256"] == str(z["rl_checkpoint"])
             and z["boot"] and not len(z["attempts"]) and not z["prep"].any()
             and r.shape == (len(w)+1, 59) and w.shape[1:] == (19,)
             and np.isfinite(w).all() and np.isfinite(r).all()
             and np.all(w[:, 0] == 1) and not w[:, 2:7].any()
             and np.array_equal(r[:, 0], np.arange(len(r))), "unverified physical probe")
    return c, spec


def audit(parent, disabled, positive, negative):
    """parent = archived run, disabled = same anchor with exploration off."""
    quartet = (parent, disabled, positive, negative)
    cases, specs = zip(*(_identity(z) for z in quartet))
    _require(all(c == cases[0] for c in cases), "different physical plan")
    _require(len({s["sha256"] for s in specs}) == 1 and not specs[0].get("sigma")
             and not specs[1].get("sigma"), "different parent or stochastic baseline")
    (tick, after), = cases[0]["switch"]
    initial = cases[0].get("cmd") or velocity(cases[0]["key"])
    axes = np.flatnonzero(np.asarray(after)[:2] * np.asarray(initial)[:2] < 0)
    end = min(cases[0]["n"], tick + 10)
    _require(len(axes) and all(len(z["write"]) >= end for z in quartet),
             "missing translated reversal or incomplete probe")
    for key in ("rows", "write", "robust_targets", "robust_policy_raw", "rl_sensors"):
        np.testing.assert_array_equal(parent[key], disabled[key], err_msg="changed parent " + key)
    _require(specs[2]["noise"] == specs[3]["noise"], "different signed noise")
    first = []
    for z, spec, sign in zip(quartet[1:], specs[1:], (0, 1, -1)):
        _require(spec.get("deadline") == "steer-translate-v1" and spec["anchor"] == specs[1]["anchor"]
                 and np.array_equal(z["rl_anchor"], spec["anchor"]), "changed anchor")
        if sign:
            _require(spec.get("probe_early") is True and spec["sigma"] == .12
                     and spec["sign"] == sign, "expected signed probe")
        opt, early = z["rl_options"], z["rl_early"]
        _require(early.dtype == np.bool_ and early.shape == (len(opt),) and early.any()
                 and np.isfinite(opt).all() and not opt[~early, 4:6].any()
                 and np.array_equal(opt[~early, 2], opt[~early, 3]), "non-isolated exploration")
        choices = opt[early]
        first.append(int(choices[0, 0]))
        _require(np.all(choices[:, 1] == 2) and np.all(choices[:, 0] % 2 == 0)
                 and np.all((choices[:, 0] >= tick) & (choices[:, 0] < end)),
                 "early decision outside reversal")
        samples = np.array([np.random.default_rng([spec["noise"], 2, i, 1]).normal()
                            for i in range(len(choices))]) if sign else np.zeros(len(choices))
        np.testing.assert_allclose(choices[:, 2], choices[:, 3] + sign*.12*samples, atol=1.e-11, rtol=0)
        np.testing.assert_allclose(choices[:, 3], choices[:, 7:] @ z["rl_anchor"], atol=1.e-11, rtol=0)
        _require(np.all(choices[:, 4] == (.12 if sign else 0.)), "wrong probe variance")
        indices = z["rl_index"][:, 2]
        active = np.flatnonzero(np.isin(indices, np.flatnonzero(early))) * 2
        _require(len(active) and active[0] == first[-1] and np.all((active >= tick) & (active < end))
                 and np.all((z["robust_feedback"][active, 12:16] > 7.).sum(1) >= 2),
                 "missing early contact authority")
    _require(len(set(first)) == 1, "different signed action onset")
    k = first[0]
    for z in (positive, negative):
        np.testing.assert_array_equal(z["rows"][:k+1], parent["rows"][:k+1])
        np.testing.assert_array_equal(z["write"][:k], parent["write"][:k])
        _require(z["write"][k, 1] == 0, "first change was not torque control")
    goal = positive["robust_targets"][k, 38:] - negative["robust_targets"][k, 38:]
    torque = positive["write"][k, 7:] - negative["write"][k, 7:]
    delta = positive["rows"][k+1] - negative["rows"][k+1]
    _require(np.isfinite(goal).all() and goal.any() and torque.any() and delta[10:17].any(),
             "signed gain lost at servo, saturation or next physical state")
    return dict(first_tick=k, latency_ms=10*(k-tick), goal_rad=float(abs(goal).max()),
                torque_nm=float(abs(torque).max()), load_n=float(abs(delta[10:14]).max()),
                speed_mps=float(abs(delta[14:17]).max()), promote=False)
