"""Reconstruct the front support line, carried COM and reaction moment at each brake."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_rear import center, geometry
from .go2_gen2_deadline_transfer_pairs import read, require, source
from . import go2_gen2_deadline_ramp_report as ramp


def measure(z, t):
    rows = motor(z)[0]
    c = center(z, rows)
    feet = rows[:, 44:56].reshape(-1, 4, 3)
    loads = rows[:, 10:14]
    require(t >= 5 and t+24 < len(rows) and (z["robust_phase"][t:t+24] == "decel").all(),
            "missing deceleration")
    static, projected = geometry(c, feet, loads)
    idx = np.arange(t+1, t+25)
    reaction = z["gen2_reaction"][t:t+24]
    require(np.array_equal(reaction[:, :, 2], loads[idx]), "force clock")
    yaw = np.deg2rad(rows[idx, 6])
    f = np.column_stack((np.cos(yaw), np.sin(yaw)))
    # Approximate force application at ground level under each toe.
    arm = feet[idx]-c[idx, None, :]
    arm[:, :, 2] = -c[idx, 2, None]
    vertical = -np.einsum("tij,tj->ti", arm[:, :, :2], f)*reaction[:, :, 2]
    planar = np.einsum("tij,tj->ti", reaction[:, :, :2], f)*arm[:, :, 2]
    pitch = np.einsum("tij,tj->ti", np.cross(arm, reaction)[:, :, :2], f[:, ::-1]*[-1., 1.])
    np.testing.assert_allclose(vertical+planar, pitch, atol=1.e-10, rtol=0.)
    parts = np.column_stack((vertical[:, :2].sum(1), vertical[:, 2:].sum(1), planar.sum(1), pitch.sum(1)))
    sampled = idx[np.isfinite(static[idx])]
    require(len(sampled), "no front pair")
    a = int(sampled[0])
    b = t+24
    require(np.isfinite(static[b]), "no loaded front pair at 240 ms")
    velocity = (c[b, :2]-c[b-3, :2])/.03
    projections = [geometry(c, feet, loads, lag)[1][b] for lag in (1, 3, 5)]
    return dict(first=a-t, first_static=static[a], first_proxy=projected[a], static=static[b],
                speed=np.linalg.norm(velocity), projected=projected[b],
                sensitivity=(min(projections),max(projections)),
                impulse=parts.reshape(4, 6, 4).sum(1)*.01)


def report(base, suffixes):
    lines = ["# 제동 중 두 앞발의 지지선과 하중을 포함한 무게중심", "",
             "1193에서 실제 마지막 전달 명령이 전진 선회인 공개 정지를 1200에서 다시 비교했다. "
             "G의 AQ는 시작 키이며 마지막은 전진 좌회전이다. H와 G는 하중과 장면이 달라 직접적인 원인 대조가 아니다. "
             "각 장면 안에서만 같은 시드의 원본과 감속 변경을 비교한다.", "",
             "각 링크의 실제 위치·방향, 모델 질량과 국소 질량중심으로 전체 무게중심을 계산했다. "
             "두 앞발 각각 5N을 넘을 때만 앞발 중심을 잇는 직선과의 수평 수직거리를 잰다. 양수는 뒷발 쪽이다. "
             "첫 시점은 정지 명령 뒤 처음 두 앞발이 동시에 하중을 받는 시각이다.", "",
             "동적 여유는 무게중심을 직전 30ms 속도로 √(높이/중력가속도)초만큼 이동시켜 본 근사값이다. "
             "괄호는 속도 계산에 10·30·50ms를 적용한 최솟값과 최댓값이다. "
             "상하 운동·몸통 회전이 있어 이 값으로 전도나 요구 디딤 거리를 확정할 수 없다. "
             "이 계산은 기록 분석에만 쓰고 정책에 제공하지 않는다.", "",
             "|시드|시작|구성|첫 시각 ms|첫 정적 mm|첫 동적 mm|240ms 정적 mm|240ms 동적 mm|240ms 수평 속도 m/s|",
             "|---|---|---|---|---|---|---|---|---|"]
    moments = []
    for suffix in suffixes:
        seed, verified = ramp.checked(base, suffix)
        for r in sorted(verified, key=lambda x: (x["arm"], x["key"])):
            if r["writer"]["first"] is None:
                continue
            for prefix, label in (("1193", "원본"), ("1200", "변경")):
                row = read(base/f"v2-control{prefix}{suffix}"/"scores.json")["records"]["parent"][r["scene"]]
                t = r["stops"][0]["release"]
                with source(base/f"v2-raw{prefix}", row) as z:
                    check_archive(z, row, "parent", seed)
                    u = z["robust_feedback"][t-1, :3]
                    require(u[0] > 0. and not u[1] and u[2], "wrong release direction")
                    m = measure(z, t)
                name = f"|{seed}|{r['arm']} {r['key']}|{label}|"
                lo, hi = m["sensitivity"]
                lines.append(name+f"{10*m['first']}|{m['first_static']:.1f}|{m['first_proxy']:.1f}|"
                             f"{m['static']:.1f}|{m['projected']:.1f} ({lo:.1f}~{hi:.1f})|{m['speed']:.3f}|")
                for i, vals in enumerate(m["impulse"]):
                    moments.append(name+f"{60*i}~{60*(i+1)}|"+"|".join(f"{v:+.3f}" for v in vals)+"|")
    return "\n".join(lines+["", "## 피치 방향으로 작용한 지면 반력의 모멘트 적분", "",
        "10ms마다 발 중심 바로 아래 지면에 반력이 작용한다고 보고 무게중심 기준 모멘트를 계산했다. "
        "진행 방향은 매 틱 몸통 yaw에 맞췄다. 양수는 앞쪽으로 숙이는 방향이다. "
        "단위는 N·m·s다. 각 행은 해당 구간에서 명령 직후 측정한 여섯 반력 표본을 더했다. "
        "실제 접촉점 이동과 자유 모멘트를 포함하지 않으므로 몸통 각속도 변화량 자체로 읽지 않는다.", "",
        "|시드|시작|구성|구간 ms|앞발 수직력|뒷발 수직력|네 발 수평력|합|",
        "|---|---|---|---|---|---|---|---|", *moments, ""])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--suffix", choices=ramp.audit.JOBS, action="append")
    args = parser.parse_args()
    print(report(args.base, args.suffix or ramp.audit.JOBS), end="")
