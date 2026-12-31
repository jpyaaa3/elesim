"""Independent training evidence for a signed brake-only update. No promotion."""
from pathlib import Path

import numpy as np

from .go2_compound_score import commanded, history, solver_audit
from .go2_gen2_partial_training import _hold_loss, prefix_clock
from .go2_gen2_screen import STAND, STAND_FILE, replay
from .go2_gen2_terminal import replay_trace
from .go2_gen2_train import inspect
from .go2_robust_acceptance_registry import SHA256, checked_path, fingerprint, parse, read, require
from ..experiments.go2_gen2_actor import SHAPE, read as checkpoint
from ..experiments.go2_gen2_credit_clock import contract
from ..experiments.go2_gen2_surface_roles import V9
from ..experiments.go2_robust_factor_design import COMMANDS
from ..experiments.go2_robust_train import episode
from ..support.go2_gen2_exploration import allocation_proof
from ..support.go2_gen2_stage_two_development import scene_id


BRAKE = 3
FIXED = np.arange(SHAPE[0]) != BRAKE
BUDGET = 11520
BRANCHES = {f"{p}{s}" for p in ("dr", "nom") for s in (226101, 226102)}


def _plan(cases, exposed, parent_sha256):
    require(len(cases) == 20 and SHA256.fullmatch(parent_sha256)
            and len({c["name"] for c in cases}) == 20, "missing signed trials")
    tag = cases[0]["branch"]
    parent = cases[0]["train_parent"]
    require(tag in BRANCHES and parent == dict(branch=tag, sha256=parent_sha256, updates=parent["updates"])
            and type(parent["updates"]) is int and parent["updates"] >= 9
            and (parent["updates"] > 9 or parent_sha256 == V9[tag]), "wrong parent")
    ids, draws = [], set()
    for j, c in enumerate(cases):
        i, side = divmod(j, 2)
        sign = 1 if not side else -1
        spec = c["robust"]
        require(c["branch"] == tag and c["train_parent"] == parent and c["train_budget"] == BUDGET
                and c["stratum"] == "load_arm" and c["gen2_brake_only"] is True
                and c["gen2_stage_two"] is True and c["key"] == COMMANDS[i % 8]
                and c["name"] == Path(c["name"]).name and contract(c)
                and type(spec["sign"]) is int and spec["sign"] == sign
                and spec["brake_only"] is True
                and spec["noise"] == 1000*int(tag[-6:]) + 20*parent["updates"] + 10 + i
                and set(spec) == {"sign", "mode", "sigma", "noise", "brake_only"},
                "invalid brake training case")
        if side:
            require(c == dict(cases[j-1], name=c["name"], robust=dict(cases[j-1]["robust"], sign=-1)),
                    "different signed inputs")
            continue
        if tag.startswith("dr"):
            payload = c["gen2_carry"]["expected"]
            require(payload["mode"] == "H" and payload["payload"]["mass_kg"] == .5,
                    "different held load")
        key = scene_id(c)
        require(c["scene"] == key and spec["noise"] not in draws, "wrong scene or repeated noise")
        draws.add(spec["noise"])
        if i < 8:
            ids.append(key)
        else:
            require(key == ids[i-8], "unregistered reserve")
    require(len(set(ids)) == 8 and not set(ids).intersection(exposed)
            and sum(c["n"]+c["tail"] for c in cases[:16]) == BUDGET, "stale, duplicate or unbalanced scenes")
    return ids


def verify_plans(plans, exposed, parent_hashes):
    """Check all four branches before acquisition, including mirror-equivalent inputs."""
    require(set(plans) == set(parent_hashes) == BRANCHES and len(set(parent_hashes.values())) == 4,
            "missing or reused parent")
    seen = set(exposed)
    require(seen and all(SHA256.fullmatch(k) for k in seen), "missing prior scene inventory")
    result = {}
    for tag, cases in sorted(plans.items()):
        require(cases[0]["branch"] == tag, "swapped branch")
        result[tag] = _plan(cases, seen, parent_hashes[tag])
        seen.update(result[tag])
    for seed in (226101, 226102):
        for a, b in zip(plans[f"dr{seed}"], plans[f"nom{seed}"], strict=True):
            require(all(a[k] == b[k] for k in ("n", "tail", "key", "robust"))
                    and a["train_parent"]["updates"] == b["train_parent"]["updates"],
                    "unmatched nominal and loaded schedule")
    return result


def _options(c, z):
    """Reconstruct each signed draw independently of the actor's exploration mask."""
    options, phases = z["rl_options"], z["robust_phase"]
    require(options.shape == (len(options), 7+SHAPE[1]) and np.isfinite(options).all()
            and np.array_equal(options[:, :2], np.rint(options[:, :2])), "invalid option history")
    fixed = options[:, 1] != BRAKE
    require(np.array_equal(options[fixed, 2], options[fixed, 3]) and not options[fixed, 4:6].any(),
            "exploration outside brake")
    spec = c["robust"]
    for i, row in enumerate(options[~fixed]):
        tick = int(row[0])
        draw = np.random.default_rng([spec["noise"], BRAKE, i]).normal()
        require(c["n"] <= tick < len(phases) and tick % 2 == 0 and phases[tick] == "decel"
                and row[4] == .12 and abs(row[2]-row[3]-.12*spec["sign"]*draw) < 1.e-12,
                "wrong brake sample")


def _unloaded(case, z, ref):
    """A failed hold writes one final position target before the fault is observed."""
    fault = str(z["fault"])
    require(fault == "unloaded_stand" and case.get("credit_version") == 2
            and case.get("gen2_stage_two") is True and case.get("gen2_brake_only") is True
            and case.get("stratum") == "load_arm" and case["robust"].get("brake_only") is True
            and case == parse(str(z["case"])) and contract(case), "unregistered brake hold loss")
    rows, writes = z["rows"], z["write"]
    n = len(writes)
    history(z, case, rows, writes, z["ms"], fault)
    require(n <= case["training_limit"] <= case["n"]+case["tail"]
            and all(solver_audit(z, case, writes)) and np.array_equal(rows[:,56:], commanded(case, n))
            and (rows[:,3] >= .20).all() and (abs(np.deg2rad(rows[:,4:6])) <= .55).all()
            and not np.lib.stride_tricks.sliding_window_view(
                rows[:,10:14].sum(axis=1) < 1., 10).all(axis=1).any(),
            "ambiguous or mistimed hold failure")
    loss = _hold_loss(z, case["n"])
    start = loss["hold_tick"]
    targets, obs, phases = z["robust_targets"], z["robust_feedback"], z["robust_phase"]
    require(targets.shape == (n, 50) and obs.shape == (n, 52) and phases.shape == (n,)
            and np.array_equal(phases == "hold", z["stages"][:-1] == "hold")
            and np.array_equal(obs[start:, 12:16], rows[start:n, 10:14])
            and np.array_equal(targets[-1, :2], [n-1, 1])
            and np.array_equal(targets[-1, 26:38], z["stand"].reshape(12))
            and np.allclose(targets[-1, 38:], writes[-1, 7:], rtol=0, atol=2.e-8),
            "unverified final hold write")
    # The fixed controller skips damping on the failing write. Actor output
    # and PD are independently checked over the entire run by replay/inspect.
    prefix = {k:z[k] for k in ("case", "rows", "stages", "terminal_trace")}
    prefix.update(write=writes[:-1], robust_targets=targets[:-1])
    return dict(status="FAIL", fault=fault, hold_loss=loss, damping=replay_trace(prefix, ref),
                ticks=n, complete=False, training_only=True, promote=False)


def _allocation(cases, records, files, interruptions):
    """Only a verified brake-only v2 loss may consume the extra reserve here."""
    if not any(r["fault"] == "unloaded_stand" for r in records):
        return allocation_proof(cases, records, files, 16, BUDGET)
    require(16 <= len(records) <= len(cases) == 20
            and sum(c["n"]+c["tail"] for c in cases[:16]) == BUDGET,
            "missing brake training samples")
    total = reserve = missing = 0
    for i, (case, record) in enumerate(zip(cases, records)):
        name, steps = case["name"], record["steps"]
        horizon = case["n"]+case["tail"]
        limit = min(horizon, BUDGET-total)
        fault = record["fault"]
        stop = interruptions.get(name, {})
        require(name == record["name"] and files.get(name+".npz") == record["sha256"]
                and files.get(name+".credit.npz") and case["train_budget"] == BUDGET
                and type(steps) is int and 0 < steps <= limit
                and record["budget_cut"] is (not fault and steps < horizon)
                and fault in ("", "body_envelope", "lost_support", "unloaded_stand")
                and ((stop.get("status") == "FAIL" and stop["ticks"] == steps
                      and stop["fault"] == fault and steps > case["n"]) if fault else steps == limit),
                "unverified reserve or protection stop")
        if i < 16:
            missing += horizon-steps
        else:
            reserve += steps
        total += steps
    require(reserve == missing and total == BUDGET, "unbalanced brake reserve")
    return dict(planned_ticks=BUDGET, executed_ticks=total, reserve_ticks=reserve,
                protected=sum(bool(r["fault"]) for r in records), episodes=len(records),
                time_limits=sum(r["budget_cut"] for r in records), training_only=True, promote=False)


def authority(positive, negative, release):
    """A clipped proposal alone gives no credit. Compare actual motor and next state."""
    a, b = positive["rows"], negative["rows"]
    wa, wb = positive["write"], negative["write"]
    end = min(len(wa), len(wb), release+24)
    require(end > release and np.array_equal(wa[:release], wb[:release])
            and np.array_equal(a[:release+1], b[:release+1]), "different pre-release history")
    delta = abs(wa[:end, 7:]-wb[:end, 7:]).max(axis=1)
    changed = np.flatnonzero(delta > 0)
    require(changed.size, "no early brake authority")
    k = int(changed[0])
    ta, tb = positive["robust_targets"][k], negative["robust_targets"][k]
    require(delta[k] > 1.e-8 and np.array_equal(a[:k+1], b[:k+1])
            and np.array_equal(ta[26:38], tb[26:38]) and not np.array_equal(ta[14:26], tb[14:26])
            and all(z["robust_phase"][k] == "decel" and z["write"][k, 1] == 0
                    and z["rl_index"][k//2, BRAKE] >= 0 for z in (positive, negative)),
            "unattributed brake motor change")
    response = float(abs(a[k+1, 14:44]-b[k+1, 14:44]).max())
    require(response > 0, "no next-tick physical response")
    loads = abs(a[k+1:end+1, 10:14]-b[k+1:end+1, 10:14]).max(axis=1)
    changed_load = np.flatnonzero(loads > 0)
    return dict(release=release, write_tick=k, response_tick=k+1, delta_Nm=float(delta[k]),
                first_load_tick=k+1+int(changed_load[0]) if changed_load.size else None,
                peak_load_delta_N=float(loads.max()))


def _weights(before, after, statistics, count):
    w, v, start = before
    actor, critic, end = after
    stats = np.asarray(statistics)
    require(end == start+1 and stats.shape == (SHAPE[0], 4) and np.isfinite(stats).all()
            and not stats[FIXED].any() and stats[BRAKE, 0] == count > 0
            and 0 <= stats[BRAKE, 3] <= .5*.22**2+1.e-10, "invalid brake gradient")
    require(w[FIXED].tobytes() == actor[FIXED].tobytes()
            and v[FIXED].tobytes() == critic[FIXED].tobytes(), "changed non-brake parameters")
    size = float(np.linalg.norm(actor[BRAKE]-w[BRAKE]))
    require(size > 0, "unchanged brake policy")
    return size


def _gradient(batch, before, child, statistics):
    """Independently reconstruct the brake step, including unmatched options."""
    records = []
    for start in range(0, len(batch), 2):
        pair = batch[start:start+2]
        acts = [d["options"][d["options"][:, 1] == BRAKE] if not d["empty"] else []
                for d in pair]
        full = len(pair) == 2 and all(not d["empty"] and not d["timeout"].any()
                                     and not d["failure"].any() for d in pair)
        suffix = [np.cumsum(d["reward"][::-1])[::-1]+d.get("bootstrap", 0.) for d in pair]
        for side, opts in enumerate(acts):
            for index, opt in enumerate(opts):
                k = int(opt[0])
                value = suffix[side][k]
                advantage = value-opt[6]
                if len(pair) == 2 and index < len(acts[1-side]):
                    peer = acts[1-side][index]
                    advantage = .5*(advantage-(suffix[1-side][int(peer[0])]-peer[6]))
                elif full:
                    advantage = .5*(value-suffix[1-side][k])
                records.append((opt, value, advantage))
    require(records, "missing brake samples")
    rows, target, advantage = map(np.asarray, zip(*records))
    x = rows[:, 7:]
    gram = x.T @ x + 2.*np.eye(x.shape[1])
    gain = (rows[:, 2]-rows[:, 3])*advantage/max(1., np.sqrt(np.mean(advantage**2)))
    step = np.linalg.solve(gram, x.T @ gain)
    shift = (x @ step)/.12
    scale = max(1., np.sqrt(np.mean(shift**2))/.22, np.max(abs(shift))/.44)
    weight = before[0][BRAKE]+step/scale
    critic = .5*(before[1][BRAKE]+np.linalg.solve(gram, x.T @ target))
    kl = np.mean(((x @ weight-rows[:, 3])/.12)**2)/2
    for actual, expected in ((child[0][BRAKE], weight), (child[1][BRAKE], critic),
                             (statistics[BRAKE], [len(target), target.mean(), abs(advantage).mean(), kl])):
        np.testing.assert_allclose(actual, expected, rtol=1.e-10, atol=1.e-10)


def audit(job, plan, exposed, *, parent_sha256):
    """Verify one GPU1 optimized job against its d2.json and the pinned preceding actor."""
    job, plan = Path(job), Path(plan)
    cases = read(plan)
    seen = set(exposed)
    require(seen and all(SHA256.fullmatch(k) for k in seen), "missing prior scene inventory")
    ids = _plan(cases, seen, parent_sha256)
    tag = cases[0]["branch"]
    work = job/"work/trials"
    folder = work/"results"
    files = read(work/"receipt.json")
    entry, = read(folder/(tag+".json"))
    records = entry["trajectories"]
    require(16 <= len(records) <= len(cases), "missing or extra training trajectories")
    output = f"{tag}-v{cases[0]['train_parent']['updates']+1}.npz"
    expected = {r["name"]+ext for r in records for ext in (".npz", ".credit.npz")} | {output}
    require(files["accepted"] is True and expected == set(files["files"])
            and expected == {p.name for p in folder.glob("*.npz")}
            and files["files"][output] == entry["to_sha256"]
            and fingerprint(STAND_FILE) == STAND, "unregistered training evidence")
    # inspect verifies the GPU, effective plan, raw writes, per-option credit,
    # recomputes the gradient from physics and checks both updated parameter arrays.
    gradient, = inspect(job, plan)
    parent = checked_path(work, "parent.npz", parent_sha256)
    before = checkpoint(parent, parent_sha256)
    child = checkpoint(checked_path(folder, output, entry["to_sha256"]), entry["to_sha256"])
    with np.load(STAND_FILE, allow_pickle=False) as z:
        ref = dict(z)
    samples = 0
    batch = []
    pairs = {}
    interruptions = {}
    for i, record in enumerate(records):
        case = cases[i]
        path = checked_path(folder, record["name"]+".npz", record["sha256"])
        with np.load(path, allow_pickle=False) as z:
            trial = parse(str(z["case"]))
            rows, writes = z["rows"], z["write"]
            n = len(writes)
            require(n == record["steps"] and str(z["fault"]) == record["fault"]
                    and int(z["rl_updates"]) == before[2] and len(z["rl_options"]) == record["options"]
                    and rows.shape == (n+1, 59) and np.array_equal(rows[:, 56:], commanded(case, n))
                    and all(solver_audit(z, trial, writes)), "wrong physical clock or ownership")
            if record["fault"] == "unloaded_stand":
                interruptions[case["name"]] = _unloaded(trial, z, ref)
            elif record["fault"] or record["budget_cut"]:
                interruptions[case["name"]] = prefix_clock(z, trial)
            replay(z, parent, ref["feet"])
            _options(trial, z)
            samples += int((z["rl_options"][:, 1] == BRAKE).sum())
            data = episode(z, *before[:2])
            batch.append(data)
            require(np.isclose(float(data["reward"].sum()), record["reward"], rtol=1.e-10, atol=1.e-9),
                    "wrong signed reward")
            if i < 16:
                if i % 2 == 0:
                    positive = {key:z[key] for key in ("rows", "write", "robust_targets", "robust_phase", "rl_index")}
                else:
                    pairs[case["key"]] = authority(positive, z, case["n"])
    account = _allocation(cases, records, files["files"], interruptions)
    size = _weights(before, child, entry["statistics"], samples)
    _gradient(batch, before, child, entry["statistics"])
    return dict(branch=tag, scenes=ids, account=account, gradient=gradient, pairs=pairs,
                parent=parent_sha256, output=entry["to_sha256"], brake_change=size,
                interruptions=interruptions,
                training_only=True, promote=False)
