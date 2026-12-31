"""Replay the exposed 1206 turn stops. No simulated force enters a controller."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from .go2_gen2_deadline_rehost_report import baseline, source, require
from .go2_gen2_deadline_exposed_pairs import check_archive
from .go2_gen2_deadline_rear import center, forward_stops, geometry, FEET


def arrivals(loads, start):
    """First support sample after two low readings. Also include later releases."""
    require(start >= 2 and loads.shape[1:] == (4,) and len(loads) >= start+25
            and np.isfinite(loads).all(), "invalid contact clock")
    for k in range(start+1,start+25):
        for i in np.flatnonzero((loads[k] > 5.) & (loads[k-2:k] <= 5.).all(axis=0)):
            yield k,int(i)


def sample(pos, com, force, k, foot, yaw):
    axis = np.array([np.cos(yaw),np.sin(yaw)])
    v = (pos[k-1,foot,:2]-pos[k-2,foot,:2])@axis/.01
    reach = (pos[k,foot,:2]-com[k,:2])@axis
    fx = force[k-1,foot,:2]@axis
    fz = force[k-1,foot,2]
    # Approximate the contact point by projecting the toe centre onto z=0.
    # Cross product about the horizontal leftward axis at release.
    braking = -com[k,2]*fx
    vertical = -reach*fz
    return v,reach*1000,fx,fz,braking,vertical,braking+vertical


def episode(z, release):
    rows = z["rows"]
    feet, load = rows[:,44:56].reshape(-1,4,3),rows[:,10:14]
    forces, phase = z["gen2_reaction"],z["robust_phase"]
    require(forces.shape == (len(rows)-1,4,3) and np.isfinite(forces).all()
            and np.array_equal(forces[:,:,2],load[1:]) and
            np.all(phase[release:release+24] == "decel"), "misaligned ground reaction")
    com = center(z,rows)
    yaw = np.deg2rad(rows[release,6])
    events = [(10*(k-release), FEET[i], sample(feet,com,forces,k,i,yaw))
              for k,i in arrivals(load, release)]
    static, dynamic = geometry(com, feet, load)
    margins = [v[release+24] for v in (static,dynamic)]
    return events, margins


def report(base):
    lines = ["# 전진 선회 정지 첫 240ms의 재접촉", "",
             "1206의 원래 보정 켬·끔 64회에서 직전 명령이 전진과 선회인 정지만 골랐다. "
             "H는 1kg 감싸기 중간 정지, G는 500g 그리퍼 최종 정지로 서로 다른 장면이다. "
             "시드가 다른 보정 끔은 같은 입력을 반복한다. 표의 키는 정지 직전 명령이다.", "",
             "직전 두 틱이 모두 5N 이하이고 이번에 5N을 넘은 표본을 모두 센다. "
             "속도는 하중을 관측하기 직전 두 저하중 틱 사이의 세계좌표 발 중심 이동으로 구한다. "
             "x는 전진 방향, z는 위쪽, 피치 양수는 코가 내려가는 방향이다. "
             "축은 정지 요청 때의 정면으로 고정한다.", "",
             "|시드|보정|장면|시간 ms|발|직전 속도 m/s|질량중심 앞 mm|Fx N|Fz N|Fx 기여 Nm|Fz 기여 Nm|합 Nm|",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    edges = []
    for seed in (226101,226102):
        _, controls = baseline(base,seed)
        for role in ("parent","off"):
            for row in sorted(controls[role].values(),key=lambda r:(r["arm"]["mode"],r["key"])):
                with source(base/"v2-raw1206",row) as z:
                    case = check_archive(z,row,role,seed)
                    for t,key,kind in forward_stops(z["rows"],case["n"]):
                        mode = row["arm"]["mode"]
                        require((mode,kind) in (("H","pause"),("G","terminal")), "different stop")
                        events,margins = episode(z,t)
                        name = f"|{seed}|{'v10' if role=='parent' else '끔'}|{mode} {key}"
                        for age,leg,values in events:
                            lines.append(f"{name}|{age}|{leg}|"+"|".join(f"{v:+.2f}" for v in values)+"|")
                        values = "|".join(f"{v:+.1f}" if np.isfinite(v) else "미지지" for v in margins)
                        edges.append(f"{name}|{values}|{'통과' if row['passed'] else '미달'}|")
    require(len(edges)==12, "incomplete exposed turns")
    lines += ["", "질량중심은 운반물을 포함한 각 링크 질량과 중심을 합성했다. "
              "발 중심을 평면에 투영한 점을 기준으로 발 하나의 반력을 계산했다. "
              "실제 접촉점과 다를 수 있고, 한 시점의 반력은 충격량이 아니다. "
              "다른 발·몸통·팔의 운동을 분리한 인과 효과로 쓰지 않는다.", "",
              "## 감속 240ms 시점의 두 앞발을 잇는 선", "",
              "양수는 두 앞발을 잇는 선의 뒤쪽, 음수는 앞쪽이다. "
              "투영값에는 30ms간 질량중심 평균 속도와 현재 높이에서의 선형 역진자 근사를 쓴다. "
              "두 앞발이 각각 5N을 넘지 않으면 거리를 표시하지 않는다. "
              "기존 전체 판정은 유지했다.", "",
              "|시드|보정|장면|정적 거리 mm|속도 반영 거리 mm|전체 판정|",
              "|---|---|---|---|---|---|",*edges,""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
