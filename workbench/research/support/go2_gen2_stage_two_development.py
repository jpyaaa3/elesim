"""Freeze both stage-two development panels before opening any evaluation.

Each batch has eight physical scenarios on the same assembled plant. Expansion
adds the nine actor roles only after registration. Inputs are generated from
the installation's public model and the Pilot and Sim geometry checkers.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil, floor, sqrt
from pathlib import Path
from random import Random

import numpy as np

from ..experiments.go2_compound_domains import HOME
from ..experiments.go2_compound_matrix import velocity
from ..experiments.go2_robust_factor_design import COMMANDS
from .go2_gen2_criteria import registered as apply_criteria

SEEDS = {"A": 2700021, "B": 2700022}
STRATA = ("load", "load_arm", "arm_switch")


def _serialize(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _hash(value):
    return sha256(value).hexdigest()


def _surface_id(spec, direct, mirrored):
    before, after = float(spec["before"]), float(spec["after"])
    if before == after:
        return None if before == .8 else {"uniform": before}

    nx, ny = map(float, spec["normal"])
    # Reflect the normal with the chosen path. A mirror-symmetric path
    # leaves the normal itself to break the tie. Keep the offset and the
    # >= side intact, since reversing both sides changes the boundary value.
    _, ny = min((direct, ny), (mirrored, -ny))
    return dict(normal=[nx or 0., ny or 0.], offset_m=float(spec["offset_m"]) or 0.,
                before=before, after=after)


def _impact_path(case, direct, mirrored, idle):
    """Bind delivered waveforms, not random seeds, exposure rays or solver hooks."""
    from ..experiments.go2_gen2_impact import parse_plan

    events, plan = parse_plan(case["gen2_impacts"], case["n"] + case["tail"])
    if case.get("push") or any(e["type"] == "push" for e in case.get("events", ())):
        raise ValueError("overlapping push sources")
    if events[0].start < idle:
        raise ValueError("impact precedes the registered active path")

    def encode(path, reflect):
        pulses = []
        for event, (forces, _) in zip(events, plan, strict=True):
            link = event.link
            point = np.array(event.point_local_m, dtype=float)
            force = forces.copy()
            if reflect:
                if link[:3] in ("FL_", "FR_", "RL_", "RR_"):
                    link = link[0] + ("L" if link[1] == "R" else "R") + link[2:]
                claws = ("gripper_claw_left", "gripper_claw_right")
                if link in claws:
                    # Both finger frames have a 90-degree roll in the physics URDF.
                    link = claws[1-claws.index(link)]
                    point[2] *= -1
                else:
                    point[1] *= -1
                force[:, 1] *= -1
            point[point == 0.] = 0.
            force[force == 0.] = 0.
            pulses.append((link, point.tolist(), int(event.start-idle), force.tolist()))
        return _hash(_serialize([path, pulses]))

    return encode(direct, False), encode(mirrored, True)


def scene_id(case):
    """Canonical physical input. Drop labels, policy, noise and leading idle time.

    Stage 0–2 all start on the level surface with no push. Include any explicit
    terrain, coefficients or forces in legacy records. The observation tail
    cannot make a previously exposed request novel.
    """
    n = case["n"]
    if type(n) is not int or n <= 0:
        raise ValueError("invalid release tick")
    request = np.tile(np.asarray(case.get("cmd", velocity(case["key"])), dtype="<f8"), (n, 1))
    previous = -1
    for k, cmd in case.get("switch", ()):
        if type(k) is not int or not previous < k < n or np.shape(cmd) != (3,):
            raise ValueError("invalid command transition")
        request[k:] = cmd
        previous = k
    plant = case.get("gen2_carry", {})
    arm = case.get("gen2_probe", {}).get("q")
    if "gen2_brake_sweep" in case:
        from ..experiments.go2_gen2_physics import trajectory
        arm = trajectory(case)
    start = plant.get("static_pose", HOME)
    if arm is None and case.get("dynamic"):
        raise ValueError("missing delivered arm target schedule")
    q = np.asarray(arm if arm is not None else [start], dtype="<f8")
    if (q.ndim != 2 or q.shape[1] != 4 or not len(q) or request.shape != (n, 3)
            or not np.isfinite(request).all() or not np.isfinite(q).all()):
        raise ValueError("invalid scene vectors")
    # A motion is identified by every 100 Hz sample, including a neutral pause.
    # Drop only ticks before *both* the arm and drive start.
    if "gen2_brake_sweep" in case:
        request = np.pad(request, ((0, len(q)-n), (0, 0)))
    arms = q[np.minimum(np.arange(len(request)), len(q)-1)]
    active = np.flatnonzero(request.any(axis=1) | (arms != q[0]).any(axis=1))
    if not len(active):
        raise ValueError("empty scene")
    path = np.column_stack((request, arms))[active[0]:]

    def encoded(sign):
        reflected = path * [1, sign, sign, 1, sign, 1, 1]
        reflected[reflected == 0] = 0.
        return _hash(reflected.astype("<f8").tobytes())

    direct, mirrored = encoded(1), encoded(-1)
    if "gen2_impacts" in case:
        direct, mirrored = _impact_path(case, direct, mirrored, int(active[0]))
    info = plant.get("expected", {})
    environment = {k: case[k] for k in ("terrain", "events", "push", "physical", "slope", "rough")
                   if case.get(k)}
    if "gen2_surface" in case:
        surface = _surface_id(case["gen2_surface"], direct, mirrored)
        if surface is not None:
            environment["surface"] = surface
    return _hash(_serialize(dict(platform="zed-mini", pose=case.get("pose", "home"),
                                assembly=info.get("model_sha256"), load=info.get("payload"),
                                mode=info.get("mode"), path=min(direct, mirrored),
                                friction=float(case.get("mu", 1.)), other=environment)))


def inventory(cases):
    return {scene_id(c) for c in cases}


@dataclass(frozen=True)
class Batch:
    split: str
    seed: int
    stratum: str
    index: int

    @property
    def name(self):
        return f"dev2{self.split}{self.stratum}{self.index}"

    def rng(self, stream):
        return Random(f"{self.seed}/{self.stratum}/{self.index}/{stream}")


def batches(attempt):
    if type(attempt) is not int or attempt < 0:
        raise ValueError("invalid panel generation")
    for split, seed in SEEDS.items():
        for stratum in STRATA:
            for index in range(4):
                yield Batch(split, seed + 100*attempt, stratum, index)


def _payload(batch):
    # Matched G/H exposure counts at the same certified grasp geometry.
    mode = "GH"[batch.index % 2]
    limit = .25 if mode == "G" else .50
    mass = limit if batch.index >= 2 else batch.rng("mass").uniform(.2, .8) * limit
    return mode, mass


def _releases(batch):
    # Use a permutation across both panels. Partitioning by parity would
    # alias one split to every other motor update on the 50 Hz CTS clock.
    slots = list(range(421, 501))
    Random(f"release/{batch.stratum}/{batch.index}").shuffle(slots)
    attempt = (batch.seed - SEEDS[batch.split]) // 100
    offset = (16*attempt + 8*int(batch.split == "B")) % len(slots)
    times = slots[offset:offset + 8]
    batch.rng("command").shuffle(times)
    return times


def _loads(batch):
    from ..experiments.go2_gen2_hug import static_certificate
    from ..experiments.go2_gen2_linear_load import rail_certificate
    from ..experiments.go2_gen2_payload import compose_urdf
    from .go2_gen2_development import settings, certify_arm

    mode, mass = _payload(batch)
    rng = batch.rng("arm")
    times = _releases(batch)
    spans = [rng.randint(lo, hi) for lo, hi in
             ((15, 20), (21, 26), (27, 32), (33, 38), (39, 45), (46, 52), (53, 59), (60, 65))]
    rng.shuffle(spans)
    speed, accel = (float(limits[0]) for limits in settings())
    for key, n, span in zip(COMMANDS, times, spans, strict=True):
        if batch.stratum == "load":
            q, cert = static_certificate(ticks=180+n+301)
            opts = dict(gen2_ideal=True, gen2_walk_support="gravity")
        else:
            width = span * .001
            low = max(1.875*width/(.50*speed), sqrt(10*width/(sqrt(3)*accel)))
            high = min((n//2)*.01, 1.875*width/(.20*speed))
            half = rng.randint(ceil(100*low), floor(100*high))
            q, cert = rail_certificate(span, half, release=n)
            probe = dict(cert["rail"]["checks"], q=q[181:182+2*half].tolist(),
                         half_ticks=half, axis=0, trace_substeps=False, pulse_tick=None,
                         point=None, arm="axis")
            opts = dict(dynamic=True, gen2_probe=probe, gen2_dynamic_support="carriage",
                        domain="gen2-arm", arm_certificate=certify_arm())
        args = dict(approval=cert, path_sha256=cert["path_sha256"]) if mode == "H" else {}
        model, report = compose_urdf(mode, mass, **args)
        plant = dict(static_pose=q[0].tolist(), certificate=cert,
                     expected=report, robot_xml=model.decode())
        yield dict(key=key, n=n, gen2_carry=plant, **opts)


def _sweeps(batch, speed, accel):
    from .go2_gen2_second_screen import sweep, envelope
    from .go2_gen2_development import commands

    arm, cmd = batch.rng("arm"), batch.rng("command")
    for i, key in enumerate(COMMANDS):
        # The rotation requests are whole-arm angles. sweep divides into five nodes.
        kind = (i+batch.index) % 4
        mm = arm.randint(52, 65)
        roll = arm.choice((-1, 1)) * arm.randint(39, 45)
        near, far = arm.randint(44, 60), -arm.randint(44, 60)
        spec = ((mm, 0, near, 0), (0, roll, arm.randint(32, 41), 0),
                (0, 0, near, far), (mm, 0, 0, far))[kind]
        span = np.abs([spec[0]*.001, *np.deg2rad(spec[1:])/[1, 5, 5]])
        active = span > 0
        low = max(np.max(1.875*span/(.50*speed)), np.max(np.sqrt(10*span/(sqrt(3)*accel))))
        high = min(2.85, np.min(1.875*span[active]/(.20*speed[active])))
        half = arm.randint(ceil(100*low), floor(100*high)-1)
        q = sweep(half, *spec)
        bounds = envelope(q, speed, accel)
        # Each direction gets one complete Stand restart, a single left/right
        # change and a pair of switches. No future switch reaches the controller.
        change = (i//2+batch.index) % 4
        if change == 3:
            stop = 2 * cmd.randint(half//2+18, half//2+48)
            plan = dict(gen2_restart="stand", switch=[
                [stop, [0., 0., 0.]], [stop+220, velocity(key).tolist()]])
            n = stop + 220 + cmd.randint(221, 290)
        else:
            at = half//2 + cmd.randint(-8, 8)
            plan = commands(key, ("left", "right", cmd.choice(("left", "right")))[change], at)
            if change == 2:
                plan["switch"].append([3*half//2+cmd.randint(-8, 8), velocity(key).tolist()])
            n = 2*half + cmd.randint(76, 114)
        yield key, n, q, bounds, plan


def _arm_cases(batch):
    from .go2_gen2_development import diagnose, settings, certify_arm

    for key, n, q, bounds, plan in _sweeps(batch, *settings()):
        measured = diagnose(bounds["half_ticks"], paths_in={key: q})["paths"][key]
        # Require the actual tickwise path, not an uncommanded direct jump.
        probe = dict(measured, **bounds, q=q.tolist(), trace_substeps=False,
                     pulse_tick=None, point=None, arm="sweep")
        yield dict(key=key, n=n, dynamic=True, arm_certificate=certify_arm(),
                   gen2_dynamic_support="carriage", domain="gen2-arm", gen2_probe=probe, **plan)


def materialize(batch):
    from ..experiments.go2_gen2_carry import common_plant
    from ..experiments.go2_gen2_physics import trajectory
    from ..experiments.go2_gen2_restart_clock import restart_clock
    from ..experiments.go2_repair_evaluation import controller
    cases = []
    rows = _arm_cases(batch) if batch.stratum == "arm_switch" else _loads(batch)
    for row in rows:
        case = apply_criteria(controller(dict(
            row, name=f"{batch.split}-{batch.stratum}-{row['key']}-{batch.index}",
            gen2_terminal="angular135", split=batch.split, stratum=batch.stratum,
            gen2_first=True, arm_diagnostics=True), "D2"))
        if case.get("dynamic") and len(trajectory(case)) > case["n"] + 1:
            raise ValueError("arm motion beyond planned release")
        if "gen2_restart" in case:
            restart_clock(case)
        case["scene"] = scene_id(case)
        cases.append(case)
    if batch.stratum != "arm_switch":
        common_plant(cases)
    return cases


def _history(history):
    if set(history) != {"train", "screen", "regression"}:
        raise ValueError("training, screen and regression input inventories required")
    inputs, used = {}, set()
    for category, files in history.items():
        if not files:
            raise ValueError("empty " + category + " inventory")
        records = {}
        for name in files:
            raw = Path(name).read_bytes()
            data = json.loads(raw)
            if not isinstance(data, list) or not data:
                raise ValueError("expected recorded case list")
            known = inventory(data)
            records[_hash(raw)] = sorted(known)
            used.update(known)
        inputs[category] = records
    return inputs, used


def _write(path, data):
    payload = json.dumps(data, allow_nan=False).encode()
    with path.open("xb") as f:
        f.write(payload)
    return _hash(payload)


def build(out, *, history, attempt=0, workers=1):
    """Register a pair of new panels, never modifying any previous registration.

    Each history entry is a list of previous *input* files. The input hashes
    and scene IDs establish the exact extent of the disjointness check.
    """
    inputs, exposed = _history(history)
    groups = list(batches(attempt))
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    panels = {"A": [], "B": []}
    pins = {"A": {}, "B": {}}
    seen = set(exposed)
    engine = nullcontext() if workers == 1 else ProcessPoolExecutor(max_workers=workers)
    with engine as pool:
        generated = map(materialize, groups) if pool is None else pool.map(materialize, groups)
        for batch, cases in zip(groups, generated, strict=True):
            identities = inventory(cases)
            if (len(identities) != 8 or tuple(c["key"] for c in cases) != COMMANDS
                    or any(c["scene"] != scene_id(c) for c in cases)
                    or not identities.isdisjoint(seen)):
                raise ValueError("repeated or invalid physical input in " + batch.name)
            seen.update(identities)
            panels[batch.split].extend(cases)
            path = root / batch.name / "plans"
            path.mkdir(parents=True)
            pins[batch.split][batch.name] = _write(path/"public.json", cases)
    # Registration is published last. A partial build cannot authorize motion.
    manifest = dict(stage=2, attempt=attempt, criteria_version=2, splits=pins,
                    seeds={b.split: b.seed for b in groups},
                    panel_sha256={s: _write(root/(s+".json"), rows) for s, rows in panels.items()},
                    history=inputs, exposed=sorted(exposed))
    return _write(root/"registration.json", manifest)


def _read(path, expected):
    data = path.read_bytes()
    if _hash(data) != expected:
        raise ValueError("registration digest mismatch for " + path.name)
    return json.loads(data)


def _check_b(result):
    gate = result["splits"]["A"]
    if (result["eligible_for_B"] is not True
            or gate["executed"] != 96 or gate["missing"] != 0 or gate["stop"] is not False
            or set(gate["seeds"]) != {"226101", "226102"}
            or any(not 93 <= s["passed"] <= 96 for s in gate["seeds"].values())):
        raise ValueError("A did not qualify the same candidate for B")


def registered(work, *, registration_sha256, weights, approval_sha256, authorization):
    """Expand one batch only after an external verifier has pinned its inputs.

    The caller owns actor provenance, approval of the candidate and the digest
    of the independent A review. No self-generated success marker opens B.
    """
    from .go2_gen2_stage_two import expand
    work = Path(work)
    registration = _read(work.parent/"registration.json", registration_sha256)
    groups = list(batches(registration["attempt"]))
    batch = next((b for b in groups if b.name == work.name), None)
    if batch is None or registration["stage"] != 2 or registration["criteria_version"] != 2:
        raise ValueError("unexpected stage-two batch")
    path, digest = authorization
    result = _read(Path(path), digest)
    hashes = {key: _hash(Path(value).read_bytes()) for key, value in weights.items()}
    prior = {b.name for b in groups[:groups.index(batch)]}
    if (result["registration_sha256"] != registration_sha256
            or result["approval_sha256"] != approval_sha256
            or result["weights"] != hashes
            or result["next_trial"] != work.name or set(result["inputs"]) != prior
            or result["promote"] is not False or result["stop"] is not False):
        raise ValueError("missing approval for this exact prefix or actor bundle")
    if batch.split == "B":
        _check_b(result)
    expected = registration["splits"][batch.split][batch.name]
    cases = _read(work/"plans/public.json", expected)
    if (tuple(c["key"] for c in cases) != COMMANDS
            or any(c["split"] != batch.split or c["stratum"] != batch.stratum
                   or c["scene"] != scene_id(c) for c in cases)):
        raise ValueError("invalid stage-two cases")
    return weights, expand(cases, weights)
