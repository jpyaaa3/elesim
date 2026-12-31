"""Cross-check policy contribution and Stand geometry on the public 1211 pair."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .go2_gen2_deadline_span_report import review
from .go2_gen2_deadline_transfer_pairs import read, require, source
from .go2_gen2_functional_stop import STAND_FILE, analyze, reference


def foot_errors(rows, ref):
    """Horizontal distances from body-frame targets, not ground slip."""
    inv = Rotation.from_euler("xyz", rows[:, 4:7], degrees=True).inv().as_matrix()
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    local = np.einsum("tij,tfj->tfi", inv, feet - rows[:, None, 1:4])
    return 1000 * np.linalg.norm(local[:, :, :2] - ref["feet"][:, :2], axis=2)


def intervention(base, batch, row, saved):
    k = row["writer"]["first"]
    require(saved["evidence"]["hash"] == row["hashes"][1], "wrong physical result")
    with source(base/"v2-raw1211", saved) as z:
        case = json.loads(str(z["case"]))
        stop = analyze(case, z)
        require(stop == saved["stop"], "stand rescore disagrees")
        writes = z["write"]
        require(k > 0 and (writes[k-1:k+1, 1] == 1.).all(), "position switch")
        jump = abs(writes[k, -12:] - writes[k-1, -12:]).max()
        delta = row["writer"]["max_delta"]
        policy = {"parent": "v10", "off": "끔"}[row["role"]]
        label = f"{batch['seed']} {policy} {row['arm']} {row['key']}"
        line = f"|{label}|{k}|{delta:.6f}|{jump:.6f}|"
        if row["passed"] != [False, True]:
            return line, []
        with np.load(STAND_FILE, allow_pickle=False) as data:
            ref = reference(z, case, dict(data))
        hold = stop["functional"]
        tail = z["rows"][-hold["required"]:]
        require(hold["ok"] and stop["complete"], "incomplete recovered trial")
        errors = foot_errors(tail, ref)
        notes = [f"**{label}** 기능 기립 연속 {hold['tail']}틱, "
                 f"마지막 {len(tail)}틱의 최소 발 하중 {tail[:, 10:14].min():.3f}N. "
                 "정밀 기립 " + ("통과." if stop["strict"]["ok"] else "미달."), "",
                 "|발|처음 mm|마지막 mm|최대 mm|10mm 초과 틱|",
                 "|---|---|---|---|---|"]
        for leg, values in zip(("FL", "FR", "RL", "RR"), errors.T, strict=True):
            notes.append(f"|{leg}|{values[0]:.3f}|{values[-1]:.3f}|"
                         f"{values.max():.3f}|{int((values > 10).sum())}|")
        return line, notes


def table(base):
    summary = ["# 공개 1211에서 학습 보정의 기여와 정밀 기립", "",
               "각 시드에서 같은 장면에 학습 보정을 켜고 끈 결과다. "
               "같은 장면이 반복되므로 독립 환경 수로 합산하지 않는다.", "",
               "|시드|둘 다 통과|v10만 통과|끔만 통과|둘 다 미달인 시작 장면|",
               "|---|---|---|---|---|"]
    effects = ["|시드·정책·시작|첫 변경 틱|동일 상태 원본 대비 rad|직전 틱 대비 rad|",
               "|---|---|---|---|"]
    recovery = []
    for suffix in ("10", "20"):
        batch, _ = review(base, suffix)
        rows = batch["rows"]
        saved = read(base/batch["name"]/"scores.json")["records"]
        off = {r["scene"]: r["passed"][1] for r in rows if r["role"] == "off"}
        counts = np.zeros((2, 2), dtype=int)
        failed = []
        for row in rows:
            if row["role"] == "parent":
                a, b = int(row["passed"][1]), int(off[row["scene"]])
                counts[a, b] += 1
                if not a and not b:
                    failed.append(f"{row['arm']} {row['key']}")
            if row["writer"]["first"] is not None:
                line, notes = intervention(base, batch, row, saved[row["role"]][row["scene"]])
                effects.append(line)
                recovery.extend(notes)
        summary.append(f"|{batch['seed']}|{counts[1,1]}|{counts[1,0]}|{counts[0,1]}|"
                       f"{', '.join(sorted(failed))}|")
    return "\n".join([*summary, "", "H는 감싸기, G는 그리퍼다. 시작 키는 마지막 정지 직전 명령과 다를 수 있다.",
                      "", "## 처음 다른 위치 목표를 보낸 순간", "",
                      "두 값은 각각 같은 틱의 두 제동기 사이, 수정본의 연속 두 틱 사이 최대 절댓값이다. "
                      "직접 학습 출력의 상한과 구분한다.", "", *effects, "",
                      "## 회복한 시행의 몸통 기준 발 위치 오차", "",
                      "마지막 필수 유지 구간의 수평 거리다. 바닥 미끄럼과 구분한다.", "",
                      *recovery, ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(table(cli.parse_args().base.resolve()), end="")
