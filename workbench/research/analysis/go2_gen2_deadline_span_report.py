"""Recheck the raw 1211 and 1206 archives without accessing server paths."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_rehost_report as reference
from . import go2_gen2_deadline_span_pairs as audit
from .go2_gen2_deadline_transfer_pairs import read, contents, require, source, ROLES, FIELDS, summarize
from .go2_gen2_deadline_panel_report import verified

PIN = "b907eb81669b55a5d4d1b659d29b9c47abe11378d1c4658e1ea0c85ddb4029bc"
STAGE = "e2193d96fe55ec1d023b94aa79b8b9c33ee038b940b5dad0e21cd85f0ba3d077"


def observe(z, role):
    audit.pairs.audit_targets(z, role)
    command = z["robust_targets"][:, 14:26]
    changes = np.diff(command, axis=0, prepend=np.zeros((1,12)))
    require(np.isfinite(command).all() and np.max(abs(command)) <= .040000000001
            and np.max(abs(changes)) <= .010000000001 and not changes[1::2].any(),
            "actor exceeded the 50 Hz envelope")
    return float(abs(command).max()), float(abs(changes).max())


def review(base, suffix):
    contents(base/"v2-frozen1211/stage.sha256", STAGE)
    jobs, _, _ = audit.frozen_jobs(base,PIN)
    number, name = "1211"+suffix, "v2-control1211"+suffix
    job = jobs[number]
    seed = job["spec"]["seed"]
    parent_review, before = reference.baseline(base,seed)
    contents(base/job["reference"]/"scores.json", job["reference_scores"])
    reference.engine(base,number,job,False)
    queue = base/"v2-deadline968"/name
    result = read(queue/"result.json")
    require(result["code"] == 0 and read(queue/"job.json")["priority"] == job["priority"],
            "unverified execution")
    after = verified(base,name,seed,audit.STUDY,result["review"])
    report = base/"v2-review1211"/name
    data = read(report.with_suffix(".json"))
    require(data["review"] == result["review"] and data["reference_review"] == parent_review
            and data["seed"] == seed and data["reference"] == job["reference"]
            and data["name"] == name and data["study"] == audit.STUDY and data["public"] is True
            and data["promote"] is data["sealed"] is False and after.keys() == ROLES.keys(),
            "incorrect audit")
    scenes = set(before["parent"])
    require(len(scenes) == 16 and all(set(after[r]) == scenes for r in ROLES), "incomplete pairs")
    rows, bounds = [], []
    for role in ROLES:
        for scene in sorted(scenes):
            old, new = before[role][scene], after[role][scene]
            a, b = old["evidence"], new["evidence"]
            require(all(a[k] == b[k] for k in ("engine","name","plan"))
                    and all(old[k] == new[k] for k in ("scene","key","checkpoint","role"))
                    and b["code"] == job["code"] and b["job"] in job["spec"]["groups"]
                    and b["gpu"] == reference.GPU, "incorrect scene or policy")
            with source(base/"v2-raw1206",old) as left, source(base/"v2-raw1211",new) as right:
                case = audit.check_archive(left,old,role,seed)
                require(case == audit.check_archive(right,new,role,seed), "changed case")
                detail = audit.traces(left,right,case,(audit.STUDY,scenes))
                bounds.append(observe(right,role))
            audit.compare_screen(old,new,detail["writer"])
            rows.append(dict(role=role, scene=scene, arm=old["arm"]["mode"], key=old["key"],
                             hashes=[a["hash"],b["hash"]], **detail,
                             **{k:[old[k],new[k]] for k in FIELDS}))
    totals = {r:summarize(x for x in rows if x["role"] == r) for r in ROLES}
    changed = sum(s["changed"] for s in totals.values())
    digest = sha256(report.with_suffix(".json").read_bytes()).hexdigest()
    require(report.with_suffix(".log").read_text().splitlines()[-1] == f"{name} {digest} {changed}"
            and rows == data["rows"] and totals == data["summary"], "different paired audit")
    return data, np.max(bounds,axis=0)


def table(batches):
    lines = ["# 후진 정착에서 지면 보정이 되살아나는 현상", "",
             "같은 공개 16개 장면을 두 시드에서 반복했다. 각 열은 1206 원본 → 1211 수정 순이다. "
             "끔은 v10의 학습 보정만 제거한 대조군이다. 두 군에 같은 제동 변경을 적용했다.", "",
             "|학습 시드|학습 보정|모터 변경|통과 / 16|회복|상실|보호 종료|신규 보호|균형|기립|명령|",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    labels = {"parent":"v10", "off":"끔"}
    for batch, _ in batches:
        for role in ("off","parent"):
            s = batch["summary"][role]
            pair = lambda f: f"{s['before'][f]} → {s['after'][f]}"
            faults = [sum(bool(x["fault"][i]) for x in batch["rows"] if x["role"] == role)
                      for i in (0,1)]
            lines.append(f"|{batch['seed']}|{labels[role]}|{s['changed']}|{pair('passed')}|"
                         f"{s['recovered']['passed']}|{s['lost']['passed']}|{faults[0]} → {faults[1]}|"
                         f"{s['new_faults']}|{pair('balance')}|{pair('stand')}|{pair('command')}|")
    lines += ["", "## 모터 출력이 달라진 시행", "",
              "정착 중 인접한 두 위치 명령의 차이만 센다. 정지 요청이 여러 번이면 전체 정착과 "
              "최종 정착을 구분한다. 저하중 경계는 네 발 하중 중 최솟값 5N이다. "
              "오른뒷발의 경계 통과는 그 발만 따로 센다. 한 틱은 10ms다.", "",
              "|시드|학습 보정|시작|첫 변경 틱|정착|시간 ms|최대 목표 변화 °|오른뒷무릎 °|저하중 경계|오른뒷발 경계|보호 종료|",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for batch, _ in batches:
        for r in batch["rows"]:
            if r["writer"]["first"] is None:
                continue
            for group,label in (("settle","전체"),("final_settle","최종")):
                if group == "final_settle" and r[group] == r["settle"]:
                    continue
                def values(field, fmt=str):
                    return " → ".join(fmt(item[field]) if item[field] is not None else "–" for item in r[group])
                deg = lambda x:f"{x:.3f}"
                faults = " → ".join(v or "없음" for v in r["fault"])
                lines.append(f"|{batch['seed']}|{labels[r['role']]}|{r['arm']} {r['key']}|"
                             f"{r['writer']['first']}|{label}|{values('ticks',lambda t:str(t*10))}|"
                             f"{values('peak_deg',deg)}|{values('rr_peak_deg',deg)}|{values('crossings')}|"
                             f"{values('rr_crossings')}|{faults}|")
    peak, step = np.max([b for _,b in batches],axis=0)
    lines += ["", f"1211의 직접 학습 보정은 최대 {peak:.6f}rad, 20ms당 최대 {step:.6f}rad다. "
              "이 값에는 제동기가 만드는 기본 관절 목표가 포함되지 않는다. 표의 변화량은 최종 위치 목표에서 "
              "계산했으며 실제 무릎 운동과는 구분한다. 사전 등록과 같은 실험이며 학습이나 독립 승급은 없다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--suffix", choices=audit.SUFFIXES)
    args = cli.parse_args()
    print(table([review(args.base.resolve(),s) for s in ([args.suffix] if args.suffix else audit.SUFFIXES)]),
          end="")
