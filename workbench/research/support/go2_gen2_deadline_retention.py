"""Public M1 retention on the original 250 g and 500 g wrapped-load cases.

The historical brake worker added gen2_stage_two at expansion. No surface
trace or material setter is allowed in these runs. Only this analysis reads
the prior decisions. Neither weights nor outcomes are inputs to panels().
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..analysis.go2_robust_acceptance_registry import digest, require
from ..experiments import go2_gen2_deadline_training_eval as worker
from ..experiments.go2_gen2_deadline_contract import KEYS, digest as worker_digest


@dataclass(frozen=True)
class Panel:
    directory: str
    public: str
    initial: str
    rows: tuple[str, ...]


# File and ordered registry fingerprints. Per-row pins let an independent
# scorer identify the exact donor even without access to the original folder.
# Initial hashes and historical strict outcomes are shared by both seeds.
PANELS = {
    "retain250": Panel(
        "v2-retain858", "109d4d7e1c47d9d85edc845982c3c0506dffe20d7360c9397f893286f65677f5",
        "eb097c5d8657735941d533f1b7acdee8e28700046e34edfbed07f53f5ab89655", (
            "ec7ab0c69c2376cfa1d310fb838cf7bb46caac80b9a95fc10338b79dd0b8a9a9",
            "2c84d267ecd42ef6c9b6e6814bc3a0af401586a10c0b9710b2531fcdc6063343",
            "1c8905419c757462e5b7e8b615105d7c4e1e71c927c198839cd5baf347ed6757",
            "67ca0697002d43ad6526777357db0fe120f2df175d76dc7006412a4ad912d482",
            "cb04a6043db5f24fb854d9b14ba96887bf75a82156011915b1f023bbacc5b032",
            "24c131052bc9f2b0436731a7c745d197fe1c108d011424d6946fb1013f393d9d",
            "c6ad8a1bcea3b9978a639cea8a18683f8608cb9eb26b7cefaadb0f4fd54e06e3",
            "fe2f6eeb1079ccdbe5c46885d0a09201d756206489b24731e03a5b8621b18ba9",
            "2d8add29fef6db5642b9118da65c48147581ebfcbdcaaa76aba18a4109560271",
            "74debf60bd4839317c3591be49ec898e58278dcbaba86ad308885fddcf11aafb",
            "fb153f7780f47190a6e01ee0fbcbfd282c36a3e6d34cd71764879999edfc0910",
            "61fb7fb500fdba2ed98674e3efd7f789aeca7ad5c95d1fd9482fdd39e16b6f0b",
            "1ab3dd7c08989d6eac68d963e9fe5236188f661863a5d2457fcc671d6452bed0",
            "109916c0566152dc08f9d7fb017a942cb6689a36907e1e8605c57682410ca863",
            "06ad2e965df76f50fd718cc0b485939bdac4386afb3bcbf494822428641f05eb",
            "f130e58b86b121d152a9b1b3ad0bb8d9e9362ce5cb0fa17834bd7ecadf8ba40f",
        )),
    "retain500": Panel(
        "v2-panel849", "238ad3cde749fbbe7dc72b249d7cb45fa0d0d8353126b2d4e48bfdabe0136dd9",
        "9bd9ed682e3b900358e02b33f6540fef0fa589cf8ba1dee64b2bd1a48c294255", (
            "5f2dcd9d82a6c1e0707b67e511f6c5bbf2911bbb4dd0fdf84f3cf1c4f7a6e6bc",
            "14f1544b825f9726956a3b7cb8a37c62292be59b43d714a6f3dd8f2a9c7c2812",
            "cb9f3dcf6ed0a2181e1c5fa72a622dee5390ae5bc49fdb337a2141f611ffb3ce",
            "b66012c7d8700a0d3564c2b99379ef75d4d53be05df47a397934ffc584a67f7b",
            "25fd79cef339d9d34d8b93e5df9eb29bcd827b401f2e47512cf305594defbad2",
            "ef5fcf90754f87ceb464d2b9ec66b94ec0ec17b465b435dd4701370728989b84",
            "99add5862413d27aacb88cb71eddbf8410a6e983a64c646730e31a083a212664",
            "7eaf24552e43e2fc09543fde458312d5f7ec9abf3a62700c0f071b3aa479d63a",
            "0ef31f7e33aaa976fc77ddf945ac1f4fff300a84ce147e6498dd94d1261c6777",
            "6d5385dab45ce4863d89ee279f5f7d13eceacfb5e2c098e6c97c1b13625853ed",
            "caf1453cd22be752fe4439bb42c24634ac0025c7d2ba9625e6179801fbe9f5f1",
            "3bb584140ea9905d3d5e7e9994a0813cb2c62459713d9cc244eaa327ce5ad442",
            "2182b33cee0d8dbdbea522802c26ea9b5334b4d70b7c69b813d5940c777d4cd6",
            "2327069a8f0bdc19c180b9b063e261a774d8c682bcf3c3e5dbe40f681058ed5a",
            "f631dc0cda06459ba2013e5b94867bfe8de6171969dbc3ecdfdeb458385e4aa2",
            "032e90bf4a9ea7c3a030e9958ec15c174f1df06ef1e36388808f0b7bb2168f27",
        )),
}


def _metadata(group, slot, donor):
    return dict(group=group, slot=slot, donor=worker_digest(donor),
                source={k: donor[k] for k in worker.CHANGED if k in donor})


def _source(case):
    metadata = case.get("deadline_trial", {})
    group, slot = metadata.get("group"), metadata.get("slot")
    require(group in PANELS and type(slot) is int and 0 <= slot < 16 and case["split"] == "screen",
            "unknown M1 retention case")
    donor = worker.original(case)
    require(donor.get("gen2_stage_two") is True and metadata == _metadata(group, slot, donor),
            "changed retention metadata")
    source = {k: v for k, v in donor.items() if k != "gen2_stage_two"}
    require(digest(source) == PANELS[group].rows[slot], "different approved M1 donor")
    # original() authenticates the pre-expansion schedule. Check the actual
    # one too: changing n, friction or a switch must never be silently undone.
    physical = {k: v for k, v in case.items()
                if k not in ("name", "deadline_trial", "boot", "robust", "ablate")}
    expected = {k: v for k, v in donor.items() if k != "name"}
    require(digest(physical) == digest(dict(expected, split="screen")), "changed M1 physical plan")
    return group, slot, source


def panels(root):
    result = {}
    for group, spec in PANELS.items():
        path = Path(root)/spec.directory/"public.json"
        if group == "retain500" and not path.exists() and not path.is_symlink():
            path = Path(root)/"v2-panel850/public.json"
        require(path.is_file() and not path.is_symlink(), "missing retention panel "+group)
        raw = path.read_bytes()
        require(sha256(raw).hexdigest() == spec.public, "unapproved retention panel "+group)
        originals = json.loads(raw)
        require(len(originals) == 16 and [x["key"] for x in originals] == list(KEYS)*2
                and len({x["scene"] for x in originals}) == 16, "incomplete retention panel")
        rows = []
        for slot, source in enumerate(originals):
            donor = dict(source, gen2_stage_two=True)
            row = dict(donor, split="screen", deadline_trial=_metadata(group, slot, donor))
            require(_source(row)[2] == source, "retention donor mismatch")
            worker._targets(donor)
            rows.append(row)
        worker.carry.common_plant([worker.original(row) for row in rows])
        result[group] = rows
    return result


# The release worker fixes these terms internally. Never read the brake
# profile from a case or its trial output.
_BRAKE = dict(gen2_bearing_hind=True, gen2_brake_lead=1, gen2_hold_damping=True,
              gen2_margin_choice=True, gen2_measured_reserve=True, gen2_planted_ticks=0,
              gen2_reach_ticks=10, gen2_transfer_drift=True, gen2_trunk_reserve=True)
_PROFILE994 = dict(_BRAKE, gen2_stance_load=True, gen2_turn_taper=True,
                   gen2_side_floor=True, gen2_side_damping=True, gen2_turn_support=True)


def _sensors(z, ticks):
    """At control k the latest physical sample is from step k - 1."""
    sensor = z["rl_sensors"]
    require(sensor.shape == (ticks, 26) and np.isfinite(sensor).all()
            and np.array_equal(sensor[:, 0], np.arange(ticks))
            and np.array_equal(sensor[:, 1], np.arange(ticks))
            and np.array_equal(sensor[0, 2:14], z["arm0"][:12])
            and np.array_equal(sensor[0, 14:], z["arm_dq0"])
            and np.array_equal(sensor[1:, 2:14], z["arm_measured"][:-1])
            and np.array_equal(sensor[1:, 14:], z["arm_log"][:-1, 0, :12]),
            "wrong arm sensor clock or encoder")


def _initial(z):
    names = ("arm0", "stand", "mu", "history0")
    for name, length in zip(names, (14, 12, 4, 237), strict=True):
        require(z[name].shape == (length,) and np.isfinite(z[name]).all(), "missing initial "+name)
    require(np.array_equal(z["mu"], np.full(4, np.float32(.8)))
            and not {"gen2_material", "gen2_reaction"}.intersection(z)
            and not any(k.startswith(("surface_", "terrain_")) for k in z),
            "changed M1 floor friction or terrain")
    return digest([z["rows"][0, 1:56].tolist()] + [z[name].tolist() for name in names])


def _cargo(z, source):
    from ..analysis.go2_gen2_carry import analyze
    from ..analysis.go2_gen2_grip_sweep import _unloaded
    from ..experiments.go2_gen2_payload import MODEL
    from ..experiments.go2_gen2_arm_table import ARM_ORDER
    model = ElementTree.parse(MODEL)
    base = _unloaded(model, z["links"].tolist())
    joints = [model.find(f"./joint[@name='{k}']/dynamics") for k in ARM_ORDER]
    base["resistance"] = {
        key: np.array([j.get(attr) for j in joints], dtype=np.float32).astype(float)
        for key, attr in (("frictionloss", "friction"), ("damping", "damping"))}
    return analyze(z, source, base)


def _physical(z, source, stand, stop):
    """Legacy random-profile motion and strict Hold on the original NPZ arrays."""
    from ..analysis.go2_robust_acceptance_trials import movement
    from ..analysis.go2_robust_acceptance_independent import _motion
    from ..analysis.go2_compound_score import stance_excursion
    from .go2_gen2_criteria import criteria
    r, n, ticks = z["rows"], source["n"], stop["ticks"]
    rules = criteria(source)
    ready = r[:, 9].astype(bool)  # Independent Stand flags already checked by analyze.
    stats, events = movement(r, source, ready, rules=rules)
    if stop["fault"]:
        events.append((ticks, stop["fault"]))
    if ticks != n + rules.tail:
        events.append((ticks, "early_termination"))
    else:
        final, issues = rules.stand(ready[n+1:].tolist(), n)
        stats.update(final)
        events.extend(issues)
        brake = r[n:]
        yaw = np.rad2deg(np.unwrap(np.deg2rad(brake[::48, 6])))
        stats.update(brake_peak_mm=float(1000*np.linalg.norm(brake[:, 1:3]-brake[0, 1:3], axis=1).max()),
                     brake_slip_mm=float(stance_excursion(brake).max()),
                     brake_net_deg=float(abs(np.diff(yaw)).max()))
    if stop["first_excess_tick"] is not None:
        events.append((stop["first_excess_tick"], "tilt"))
    for label in ("recovery", "reposition", "low_body", "support_loss"):
        at = stop[label]["first_tick"]
        if at is not None:
            events.append((at, "body_height" if label == "low_body" else label))
    raw = dict(status="FAIL" if events else "PASS", ticks=ticks, release=n, criteria_version=2,
               profile=rules.name, independent=True, solver_free=True, fault=stop["fault"],
               violations=sorted(events), roll=float(abs(r[:, 4]).max()),
               pitch=float(abs(r[:, 5]).max()), **stats)
    _motion(z, source, raw, stand)
    return raw


def _measure(case, z, stand, group, slot, source, profile):
    from ..analysis import go2_gen2_deadline_map as m
    from ..analysis.go2_gen2_brake_screen import verdict
    from ..analysis.go2_gen2_landing_replay import inputs
    from ..analysis.go2_gen2_stage_two_transport import tracking as replay_turn
    from ..analysis.go2_gen2_stand_trim import check
    from ..analysis.go2_gen2_terminal import replay_trace
    from ..analysis.go2_robust_acceptance_trials import check_condition

    if stand is None:
        require(m._pin(m.STAND_FILE) == m.STAND, "changed Stand reference")
        with np.load(m.STAND_FILE, allow_pickle=False) as ref:
            stand = dict(ref)
    command_hash, environment_hash = check_condition(source, case, tail=300)
    r, w = z["rows"], z["write"]
    ticks, fault = len(w), str(z["fault"])
    require(0 < ticks <= source["n"]+300 and case["path"] == "D2"
            and case["robust"]["mode"] == "gen2" and not case["robust"].get("sigma")
            and str(z["rl_checkpoint"]) == case["robust"]["sha256"]
            and z["boot"].shape == () and z["boot"].dtype.kind == "b" and bool(z["boot"])
            and np.isfinite(z["prep"]).all() and np.isin(w[:, 1], [0, 1]).all(),
            "wrong M1 checkpoint, path, horizon or boot")
    m.history(z, case, r, w, z["ms"], fault)
    require(all(m.solver_audit(z, case, w)), "shared or solver-dependent writer")
    m.check_force(z, case, dict(audited=True, solo=True, ticks=ticks, fault=fault,
                                submits=int(w[-1, 5])))
    motor = m.audit_targets(z, case, case.get("ablate", "candidate"))
    _sensors(z, ticks)
    initial = _initial(z)
    stop = m.analyze(case, z, stand)
    raw = _physical(z, source, stand, stop)
    arm = m._arm(case, z, ticks)
    cargo = _cargo(z, source)
    turn = replay_turn(z, source)
    trim = terminal = None
    if stop["complete"]:
        trim = check(inputs(z, profile=profile), stand, bound308=True)
        terminal = replay_trace(z, stand)
    decision = verdict(raw, stop, cargo["bounded"])
    spec = PANELS[group]
    # Both historical seeds lost only the 500 g slot-0 strict window.
    prior_precise = not (group == "retain500" and slot == 0)
    prior = dict(stable=True, stopped=True, success=True, precise=prior_precise,
                 official_motion_pass=prior_precise)
    losses = [k for k in prior if prior[k] and not decision[k]]
    retention = dict(group=group, slot=slot, public_sha256=digest(source), panel_sha256=spec.public,
                     identity=[initial, command_hash, environment_hash, source["n"]],
                     historical_initial_hash=spec.initial, identical_initial=initial == spec.initial,
                     prior=prior, lost=losses, retained=not losses, raw=raw, cargo=cargo,
                     turn=turn, trim=trim, terminal=terminal, **decision)
    tracking = m.motion(case, r, r[:, 9].astype(bool), [], [])
    events = []
    for tick, reason in raw["violations"]:
        if tick > source["n"] and reason in ("stand_revoked", "home100"):
            continue
        gate = "command" if reason in ("tracking", "yaw_leak") else "balance"
        m._event(events, tick, gate, reason)
    if not decision["stopped"]:
        violation = stop["functional"]["first_violation"]
        m._event(events, ticks if violation is None else violation, "stand", "functional_stand")
    if not arm["reached"] or not cargo["bounded"]:
        at = cargo.get("geometry", {}).get("first_bad_tick")
        m._event(events, ticks if at is None else at, "exposure", "wrapped_load_not_confirmed")
    for event in events:
        tick = event["tick"]
        event.update(phase=m._phase(case, tick, []), writer="D2",
                     servo_phase=str(z["robust_phase"][max(0, min(tick-1, ticks-1))]))
    events.sort(key=lambda x: x["tick"])
    calibration = dict(writer=True, motor=True, sensor_clock=True, commanded=True,
                       arm=arm["tracking"], arm_motion=arm["reached"], wrapped_load=cargo["bounded"],
                       floor=True, force=True, complete=stop["complete"])
    observed = all(calibration.values())
    return dict(key=case["key"], role=Path(case["robust"]["path"]).stem, scene=case["scene"],
                ticks=ticks, checkpoint=str(z["rl_checkpoint"]), updates=int(z["rl_updates"]),
                fault=fault, writer=dict(owner="D2", writes=ticks, solver_calls=0, **motor),
                calibration=calibration, observed=observed, balance=decision["stable"],
                stand=decision["stopped"], precise_stand=decision["precise"],
                command=bool(raw["windows"]) and not any(e["gate"] == "command" for e in events),
                passed=bool(observed and decision["success"]),
                first_violation=events[0] if events else None, violations=events,
                first_motion_violation=next((e for e in events if e["gate"] != "exposure"), None),
                tracking=tracking, stop=stop, retention=retention, clearance=m._clearance(case, z),
                material=dict(boundary=None, reached=True, transitioned_feet=0, mu=z["mu"].tolist()),
                arm=arm, impact=[], roll_deg=raw["roll"], pitch_deg=raw["pitch"])


def score(case, z, stand=None):
    """Grade one registered 994 trial. Historical precision is a separate gate."""
    return _measure(case, z, stand, *_source(case), _PROFILE994)

