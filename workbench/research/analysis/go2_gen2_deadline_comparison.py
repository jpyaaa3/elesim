"""Read-only comparison of the registered 994 controls and 1005 child screens.

Only the public development panel is read. Keep a stopped prefix as a prefix.
Never infer a missing NPZ, an execution, or a validation decision from a checkpoint.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from zipfile import BadZipFile

from ..support import go2_gen2_deadline_child as child
from ..support import go2_gen2_deadline_training_selection as judge

ROLES = ("parent", "off", "dr", "nom")
GROUPS = ("pulse", "restart")
ERRORS = (OSError, KeyError, ValueError, AssertionError, TypeError, IndexError, EOFError, BadZipFile)
NAMES = {"parent": "v10", "off": "보정 끔", "dr": "DR", "nom": "명목"}


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, default=lambda x: x.tolist())


def _chain(root, board, seed):
    chain = [root/f"v2-fit{996 if i < 5 else 997}{board}u{i}" for i in range(6)]
    proofs = [p/name for p in chain for name in ("paired.json", f"dr{seed}.replay.json", f"nom{seed}.replay.json")]
    missing = [str(p.relative_to(root)) for p in proofs if not p.is_file()]
    if missing:
        return (), dict(status="missing", missing=missing)
    actors = judge.read(chain[-1]/"paired.json")["actors"]
    final = {role: actors[f"{role}{seed}"]["pin"] for role in ("dr", "nom")}
    candidate = {role: {"final": {"checkpoint": pin}} for role, pin in final.items()}
    judge.require(judge._chain(chain, seed, candidate), "unverified six-update lineage")
    local = {}
    for role, pin in final.items():
        tag = f"{role}{seed}"
        path = ((chain[-1]/f"update-{tag}") if role == "dr" else
                root/f"jobs-fit997{board}u5-{tag}-all"/"optimized/work/trials/results")/f"{tag}-v16.npz"
        local[role] = path.is_file()
        if local[role]:
            judge.require(judge.pin(path) == pin, "different local terminal checkpoint")
    return chain, dict(status="verified", final=final, local_checkpoint=local,
                       steps_per_role=sum(u.budget for u in judge.UPDATES),
                       proofs={str(p.relative_to(root)): judge.pin(p) for p in proofs})


def _roles(root, board, seed, lineage):
    core = root/f"v2-select1005roles{board}"
    folder = core/f"dr{seed}"
    if not (core/"stage.sha256").is_file() or not (folder/"role.json").is_file():
        return dict(status="missing")
    layout = judge.read(folder/"role.json")
    judge.require(judge._check_code(folder, layout) == judge.BASELINE_CODE, "different inference worker")
    bindings = layout["pins"]["roles"]
    judge.require(layout["registration"] == judge.SCREEN and layout["pins"]["split"] == "screen"
                  and set(bindings) == {"nom", "dr"}
                  and all(v["seed"] == seed for v in bindings.values()), "different role registry")
    final = {k: v["actor"] for k, v in bindings.items()}
    if lineage["status"] == "verified":
        judge.require(final == lineage["final"], "different staged child")
    return dict(status="verified" if lineage["status"] == "verified" else "unbound",
                final=final, role=judge.pin(folder/"role.json"), stage=judge.pin(core/"stage.sha256"))


def _ready(root, kit, board, seed, phase):
    """Distinguish incomplete transfers from present but inconsistent receipts."""
    if not (kit/"registration.json").exists():
        return False
    cfg = judge.read(kit/"registration.json")
    core = f"v2-select1005roles{board}" if phase else "v2-dev994"
    groups = ({f"select1005{board}{phase}": phase} if phase
              else {f"screen994{board}{group}": group for group in GROUPS})
    judge.require(cfg["core"] == core and cfg["tag"] == f"dr{seed}" and cfg["board"] == board
                  and cfg["seed"] == seed and cfg["groups"] == groups, "wrong panel identity")
    required = [kit/"modules.json", kit/"collected.json", root/core/"stage.sha256", root/core/cfg["tag"]/"role.json"]
    for job in cfg["groups"]:
        plan = judge._part(root, job)/"plans/d2.json"
        result = root/("jobs-"+job)/"optimized/work/trials"
        required.extend([plan, kit/f"{job}.auth.json", result/"receipt.json", result/"engine.json"])
        if (result/"receipt.json").is_file():
            expected = set(judge.read(result/"receipt.json")["files"])
            if expected - {p.name for p in (result/"results").glob("*.npz")}:
                return False
    return all(p.is_file() for p in required)


def _assessment(root, kits, seed, chain):
    audit = judge.assess(kits, source=root/"v2-screen975-dev", top=root, chains={seed: chain})
    judge.require(set(audit["results"]) == {seed} and not audit["sealed"] and not audit["promote"],
                  "not a single-seed development screen")
    result = audit["results"][seed]
    rows = result["records"]
    judge.require(len(result["parity"]) == 16 and all(len(rows[role]) == 16 for role in ("legacy", "parent", "off")),
                  "incomplete baseline")
    _discordance(rows["off"], rows["parent"], rows["parent"])
    for role in ("dr", "nom"):
        want = {s for s, row in rows["parent"].items() if row["group"] in GROUPS[:len(kits)-1]}
        judge.require(set(rows.get(role, {})) == want, "incomplete or nonconsecutive child")
    if chain and len(kits) > 1:
        judge.require(judge._chain(chain, seed, rows), "unverified child binding")
    return result


def _decision(kit, result, phase):
    action = child.decision(result, phase)
    files = (kit/"decision.json", kit/"scores.json")
    if not all(p.is_file() for p in files):
        return dict(status="rescored", action=action, confirmed=False)
    decision, saved = map(judge.read, files)
    expected = dict(next=action, seed=result["seed"], phase=phase, promote=False, sealed=False,
                    results=result["summary"], score=judge.pin(files[1]))
    judge.require(decision == expected and saved["promote"] is False and saved["sealed"] is False
                  and saved["registration"] == judge.SCREEN and saved["exclusion_sha256"] == judge.EXPOSED
                  and saved["scorer_sha256"] == judge.pin(Path(judge.judge.__file__))
                  and set(saved["results"]) == {str(result["seed"])}
                  and _json(saved["results"][str(result["seed"])]) == _json(result),
                  "different stored child decision or physical score")
    return dict(status="verified", action=action, confirmed=True, decision=judge.pin(files[0]), score=expected["score"])


def _skip(kit, pulse, impossible):
    """No received restart rows is not in itself evidence of a deliberate skip."""
    if not (kit/"decision.json").is_file():
        return dict(status="missing")
    stamp = judge.read(kit/"decision.json")
    if stamp.get("next") != "skipped":
        return dict(status="missing")
    judge.require(stamp == dict(next="skipped", reason="pulse", promote=False)
                  and not any((kit/n).exists() for n in ("collected.json", "registration.json", "scores.json")),
                  "contradictory skip record")
    if not pulse.get("confirmed"):
        return dict(status="unverified_skip")
    judge.require(pulse["action"] == "stop", "restart skipped despite verified continuation")
    return dict(status="skipped_impossible" if impossible else "skipped_exposure",
                decision=judge.pin(kit/"decision.json"))


def _stats(rows, scenes):
    values = [rows[s] for s in scenes]
    fields = ("observed", "balance", "stand", "precise_stand", "command", "passed", "fault")
    return dict(n=len(values), **{name: sum(bool(row[name]) for row in values) for name in fields})


def _discordance(before, after, scenes):
    """Descriptive controls only. Causal claims stay with the official scorer."""
    for s in scenes:
        a, b = before[s], after[s]
        judge.require(a["evidence"]["environment"] == b["evidence"]["environment"]
                      and a["key"] == b["key"] and a["group"] == b["group"], "different control pairs")
    return dict(n=len(scenes), recovered=sorted(s for s in scenes if after[s]["passed"] and not before[s]["passed"]),
                lost=sorted(s for s in scenes if before[s]["passed"] and not after[s]["passed"]))


def _cohort(result, scenes):
    records = result["records"]
    roles = {name: _stats(records[name], scenes) for name in ROLES}
    pairs = {}
    for name, comparison in result["comparisons"].items():
        buckets = {k: sorted(scenes.intersection(comparison[k]))
                   for k in ("recovered", "lost", "both_passed", "both_failed")}
        judge.require(sum(map(len, buckets.values())) == len(scenes), "incomplete paired comparison")
        applied = sum(comparison["evidence"][s]["applied"] for s in scenes)
        response = sum(comparison["evidence"][s]["observed"] for s in scenes)
        pairs[name] = dict(**buckets, net=len(buckets["recovered"])-len(buckets["lost"]),
                           applied=applied, response=response)
    failed = {s for s in scenes if not records["dr"][s]["passed"]}
    lost = set(pairs["off"]["lost"]) | set(pairs["parent"]["lost"])
    return dict(n=len(scenes), scenes=sorted(scenes), roles=roles, pairs=pairs,
                lost_prior_success=sorted(lost), both_controls_already_failed=sorted(failed-lost),
                incomplete_exposure=sorted(s for s in failed if not records["dr"][s]["observed"]),
                v10_vs_off=_discordance(records["off"], records["parent"], scenes),
                nominal_vs_v10=_discordance(records["parent"], records["nom"], scenes))


def _excess(parent, dr, scenes):
    """No zero imputation, unit pooling, or favourable complete-case filtering."""
    a, b, units = [], [], set()
    for s in sorted(scenes):
        x, y = parent[s], dr[s]
        if x["passed"] and y["passed"]:
            continue
        u, v = x["first_violation"], y["first_violation"]
        if not u or not v or any(u.get(k) != v.get(k) for k in ("gate", "reason", "phase", "axis")):
            return dict(status="unproven", reason="different_first_events")
        metrics = [k for k in ("excess_deg", "excess_pp", "excess_radps") if k in u and k in v]
        if len(metrics) != 1:
            return dict(status="unproven", reason="non_quantitative_first_event")
        metric, = metrics
        units.add(metric)
        a.append(u[metric])
        b.append(v[metric])
    if len(units) != 1 or not median(a) > 0:
        return dict(status="unproven", reason="absent_or_mixed_units")
    fraction = (median(a)-median(b))/median(a)
    return dict(status="measured", unit=units.pop(), n=len(a), parent=median(a),
                dr=median(b), reduction=fraction, meets_10pct=fraction >= .1)


def _extension(result, matched):
    scenes = matched["scenes"]
    parent, dr = (result["records"][name] for name in ("parent", "dr"))
    worse = {}
    for s in scenes:
        a, b = parent[s], dr[s]
        diffs = sorted({(e["gate"], e["reason"]) for e in b["violations"] if e["gate"] in ("balance", "stand")}
                       - {(e["gate"], e["reason"]) for e in a["violations"] if e["gate"] in ("balance", "stand")})
        if diffs:
            worse[s] = diffs
    whole = (result["complete"] and len(scenes) == 16 and result["training_budget_verified"]
             and all(matched["roles"][role]["observed"] == 16 for role in ROLES))
    metric = _excess(parent, dr, scenes) if whole else dict(status="unproven", reason="incomplete_exposure")
    net = matched["pairs"]["parent"]["net"]
    supported = bool(whole and not worse and not result["impossible"] and (net > 0 or metric.get("meets_10pct")))
    return dict(parent_net_on_measured=net, first_excess=metric, new_safety_events=worse,
                physical_prerequisite=supported,
                physical_evidence="supported" if supported else "adverse" if worse else "unproven",
                time_verified=False, approved=False)


def _quarantine(exc):
    return dict(status="quarantined", reason=f"{type(exc).__name__} {exc}")


def _pending(root, board, phase):
    prefix = "screen994" if phase == "baseline" else "select1005"
    jobs = [f"{prefix}{board}{g}" for g in (GROUPS if phase == "baseline" else (phase,))]
    have = sum(len(list((root/f"jobs-{job}"/"optimized/work/trials/results").glob("*.npz"))) for job in jobs)
    planned = 48 if phase == "baseline" else 16
    return dict(status="transferring" if have else "missing", raw_received=have, expected=planned)


def _seed(root, board, seed):
    baseline = root/f"v2-screen994{board}"
    report = dict(seed=seed, phases={p: _pending(root, board, p) for p in ("baseline", *GROUPS)})
    phases = report["phases"]
    try:
        chain, lineage = _chain(root, board, seed)
    except ERRORS as exc:
        chain, lineage = (), _quarantine(exc)
    report["lineage"] = lineage
    try:
        report["roles"] = _roles(root, board, seed, lineage)
    except ERRORS as exc:
        report["roles"] = _quarantine(exc)
    try:
        if not _ready(root, baseline, board, seed, None):
            return report
        result = _assessment(root, [baseline], seed, ())
        phases["baseline"] = dict(status="verified")
    except ERRORS as exc:
        phases["baseline"] = _quarantine(exc)
        return report
    kits = [baseline]
    for phase in GROUPS:
        kit = root/f"v2-select1005{board}{phase}"
        try:
            if phase == "restart" and phases["pulse"].get("action") != "continue":
                phases[phase] = _skip(kit, phases["pulse"], result["impossible"])
                if (kit/"collected.json").exists():
                    raise ValueError("restart without valid pulse continuation")
                break
            if not _ready(root, kit, board, seed, phase):
                continue
            if phase == "restart" and not phases["pulse"].get("confirmed"):
                phases[phase] = dict(status="unverified_pulse")
                break
            if not chain or report["roles"]["status"] != "verified":
                phases[phase] = dict(status="unverified_lineage")
                break
            candidate = _assessment(root, [*kits, kit], seed, chain)
            phases[phase] = _decision(kit, candidate, phase)
            kits.append(kit)
            result = candidate
        except ERRORS as exc:
            phases[phase] = _quarantine(exc)
            break
    report["official"] = result
    records = result["records"]
    report["controls"] = {name: _stats(records[name], records[name]) for name in ("parent", "off")}
    report["v10_vs_off"] = _discordance(records["off"], records["parent"], records["parent"])
    report["baseline_groups"] = {}
    for group in GROUPS:
        ids = {s for s, row in records["parent"].items() if row["group"] == group}
        report["baseline_groups"][group] = dict(
            v10_vs_off=_discordance(records["off"], records["parent"], ids),
            roles={name: _stats(records[name], ids) for name in ("parent", "off")})
    if "dr" in records:
        shared = set.intersection(*(set(records[name]) for name in ROLES))
        report["matched"] = _cohort(result, shared)
        report["groups"] = {phase: _cohort(result, subset) for phase in GROUPS
                            if (subset := {s for s in shared if records["dr"][s]["group"] == phase})}
        report["extension"] = _extension(result, report["matched"])
    return report


def report(root):
    seeds = [_seed(root, board, seed) for board, seed in enumerate(judge.SEEDS, 1)]
    shared = set.intersection(*(set(s.get("matched", {}).get("scenes", [])) for s in seeds))
    for s in seeds:
        if shared:
            s["same_across_seeds"] = _cohort(s["official"], shared)
    both = all(s.get("official", {}).get("complete") and
               all(p["status"] == "verified" for p in s["phases"].values()) for s in seeds)
    return dict(study="994-1005", public_only=True, promote=False, sealed=False, training=False,
                more_training_authorized=False, shared_per_seed=len(shared), seeds=seeds,
                both_complete=both,
                both_screens_pass=both and all(s["official"]["screen_pass"] for s in seeds),
                both_learning_evidence=both and all(s["official"]["paired_learning_evidence"] for s in seeds),
                both_comparative_gain=both and all(s["official"]["comparative_gain"] for s in seeds),
                source=judge.SCREEN, ledger=judge.EXPOSED, scorer=judge.pin(Path(judge.judge.__file__)),
                judge=judge.pin(Path(judge.__file__)), child=judge.pin(Path(child.__file__)),
                reader=judge.pin(Path(__file__)))


STATUS = {"missing": "미수신", "verified": "검산", "rescored": "재채점만", "quarantined": "격리",
          "transferring": "원본 수신 중",
          "unverified_pulse": "급반전 판정 대기",
          "unverified_skip": "이월 미입증", "skipped_impossible": "통과 불가로 이월",
          "skipped_exposure": "노출 미달로 이월", "unbound": "계보 미확인", "unverified_lineage": "계보 미확인"}


def markdown(data):
    lines = ["# Go2 1차 공개 선별 검산", "",
             "공개 16조건에서 같은 시드와 장면끼리 비교했다. 이월과 미수신은 성공·실패 분모에서 함께 뺐다.",
             "", "| 시드 | 6회 학습 계보 | 가중치 연결 | 994 대조 | 1005 급반전 | 1005 재출발 | 실제 DR |",
             "|---|---|---|---|---|---|---|"]
    for s in data["seeds"]:
        status = [STATUS[p["status"]] + (f' {p["raw_received"]}/{p["expected"]}' if p.get("raw_received") else "")
                  for p in [s["lineage"], s["roles"], *s["phases"].values()]]
        lines.append(f'| {s["seed"]} | {" | ".join(status)} | {s.get("matched", {}).get("n", 0)}/16 |')
    lines.extend(["", "| 시드 | 장면 | v10 합격 | 보정 끔 합격 | DR 합격 | 명목 합격 |",
                  "|---|---|---|---|---|---|"])
    for s in data["seeds"]:
        for group, info in s.get("baseline_groups", {}).items():
            scores = {**info["roles"], **s.get("groups", {}).get(group, {}).get("roles", {})}
            cells = [f'{scores[k]["passed"]}/{scores[k]["n"]}' if k in scores else "—" for k in ROLES]
            lines.append(f'| {s["seed"]} | {group} | {" | ".join(cells)} |')
    lines.extend(["", "## 원래 대조군과 짝 비교", "",
                  "| 시드 | 분모 | 정책 | 측정 | 노출 | 균형 | 기능 Stand | 정밀 Stand | 명령 | 합격 | fault |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"])
    for s in data["seeds"]:
        for label, rows in [("기존", s.get("controls", {})), ("실측 짝", s.get("matched", {}).get("roles", {})),
                            ("양 시드 공통", s.get("same_across_seeds", {}).get("roles", {}))]:
            for role, row in rows.items():
                counts = " | ".join(str(row[key]) for key in ("n", "observed", "balance", "stand", "precise_stand",
                                                               "command", "passed", "fault"))
                lines.append(f'| {s["seed"]} | {label} | {NAMES[role]} | {counts} |')
    for s in data["seeds"]:
        if not s.get("matched"):
            continue
        result = s["official"]
        cases = result["records"]["dr"]
        lines.extend(["", f'## {s["seed"]} 실측 {len(cases)}건', "",
                      "| 비교 기준 | DR 회복 | DR 상실 | 순복구 | 함께 합격 | 함께 실패 | 출력 차이 | 후속 반응 |",
                      "|---|---|---|---|---|---|---|---|"])
        for role, item in s["matched"]["pairs"].items():
            lines.append(f'| {NAMES[role]} | {len(item["recovered"])} | {len(item["lost"])} | {item["net"]:+} | '
                         f'{len(item["both_passed"])} | {len(item["both_failed"])} | {item["applied"]} | {item["response"]} |')
        parent, nominal = (s["matched"][field] for field in ("v10_vs_off", "nominal_vs_v10"))
        lines.append(f'\n같은 짝에서 보정 끔 대비 v10은 {len(parent["recovered"])}건 회복·{len(parent["lost"])}건 상실, '
                     f'v10 대비 명목 학습은 {len(nominal["recovered"])}건 회복·{len(nominal["lost"])}건 상실이다.')
        lines.append(f'\nDR 미통과 중 기존 v10 또는 보정 끔이 통과했던 장면은 {len(s["matched"]["lost_prior_success"])}건, '
                     f'두 대조군 모두 실패했던 장면은 {len(s["matched"]["both_controls_already_failed"])}건이다. '
                     f'노출 미달 {len(s["matched"]["incomplete_exposure"])}건은 이 분류와 겹칠 수 있다.')
        for scene, row in sorted(cases.items(), key=lambda x: (x[1]["group"], x[1]["key"])):
            if row["passed"]:
                changed = [NAMES[k] for k, pair in s["matched"]["pairs"].items() if scene in pair["recovered"]]
                if changed:
                    error = row["tracking"]["max_error_pp"]
                    lines.append(f'\n- {row["group"]} {row["key"]}에서 {", ".join(changed)} 대비 DR이 회복했다. '
                                 f'활성 축 최대 추종 오차는 {error:.3f}%p다.')
                continue
            event = row["first_violation"]
            first = f'{event["tick"]}틱 {event["reason"]}' if event else "센서·노출 미달"
            baseline = " / ".join(f'{NAMES[r]} {"통과" if result["records"][r][scene]["passed"] else "실패"}'
                                  for r in ("parent", "off", "nom"))
            lines.append(f'\n- {row["group"]} {row["key"]}의 DR 최초 위반은 {first}. {baseline}.')
        outcome = ("통과 불가" if result["impossible"] else "통과" if result["screen_pass"]
                   else "미통과" if result["complete"] else "미완료")
        lines.append(f'\n선별 {outcome}. 학습 기여 {"확인" if result["paired_learning_evidence"] else "미입증"}. '
                     f'명목 대비 추가 효과 {"확인" if result["comparative_gain"] else "미입증"}.')
        ext = s["extension"]
        metric = ext["first_excess"]
        delta = f'{metric["reduction"]:.1%} 감소' if metric["status"] == "measured" else "감소 미입증"
        lines.append(f'\n실측에서 v10 대비 새 보호 위반 장면 {len(ext["new_safety_events"])}건. '
                     f'최초 위반 초과량 중앙값 {delta}. '
                     f'추가 블록의 물리 전제 {"확인" if ext["physical_prerequisite"] else "미입증"}.')
    lines.extend(["", f'두 시드의 동일 비교 분모는 각각 {data["shared_per_seed"]}건이다. '
                  f'양 시드 선별 통과{"를 확인했다" if data["both_screens_pass"] else "는 미입증이다"}.',
                  "추가 블록의 잔여 시간 조건은 검산하지 않았다. 추가 학습과 승격을 승인하지 않는다.",
                  "이 보고서는 미사용 환경의 일반화나 실기 보행 성능을 입증하지 않는다.", ""])
    return "\n".join(lines)


def save(data, directory):
    raw = _json(data)+"\n"
    md = markdown(data)
    directory.mkdir(exist_ok=False)
    (directory/"comparison.json").write_text(raw)
    (directory/"comparison.md").write_text(md)
    return sha256(raw.encode()).hexdigest()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--output", type=Path, help="Create a new snapshot directory")
    args = cli.parse_args()
    data = report(args.root)
    print(markdown(data))
    if args.output:
        print(save(data, args.output))


if __name__ == "__main__":
    main()
