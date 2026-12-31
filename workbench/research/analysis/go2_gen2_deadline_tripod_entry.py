"""Check the actual three-support entry clock and a static, optimistic FK bound."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .go2_gen2_deadline_hind_height import feet
from .go2_gen2_deadline_lead_authority import match, leg_motion, check_archive
from .go2_gen2_deadline_rehost_report import baseline, source, require

RADIUS = .022


def check_model():
    path = Path("payload/data/models/assemblies/zed-mini/robot.physics.urdf")
    robot = ET.parse(path)
    for leg in ("FL", "FR", "RL", "RR"):
        node = robot.find(f"link[@name='{leg}_foot']/collision")
        require(float(node.find("geometry/sphere").attrib["radius"]) == RADIUS and
                np.array_equal(np.fromstring(node.find("origin").attrib["xyz"], sep=" "),[-.002,0,0]),
                "changed toe collision model")


def clearance(z, up, angles):
    return z - RADIUS + feet(angles) @ up


def lowest(z, up, q, radius=.04, divisions=4):
    """Bound each leg's minimum height without assuming extrema occur at corners.

    Linear interpolation error over one cell is at most step² max|f''|/8.
    Grid interpolation is a convex combination. Summing the three 1D bounds
    is valid because interpolation along each remaining axis is nonexpansive.
    For revolute joints the absolute second derivative is bounded by the
    remaining link lengths, including the collision sphere centre offset.
    """
    require(q.shape == (4,3) and np.isfinite(q).all() and 0 < radius <= .04
            and np.isclose(np.linalg.norm(up),1.,rtol=0.,atol=1.e-12)
            and divisions >= 1, "invalid kinematic bound")
    axis = np.linspace(-radius,radius,divisions+1)
    grid = np.array(list(product(axis, repeat=3)))
    best = clearance(z,up,q+grid[:,None,:]).min(axis=0)
    step = 2.*radius/divisions
    calf = np.hypot(.213,.002)
    error = step**2/8*(.0955 + 2*.213 + 3*calf)
    return best - error, best


def tripod(loads):
    eligible = (loads > 5.).sum(axis=1) >= 3
    def first(mask):
        ticks = np.flatnonzero(mask)
        return None if not len(ticks) else int(ticks[0])
    return first(eligible), first(eligible[:-1] & eligible[1:])


def inspect(z, t):
    phase, y, fb, x = (z[k] for k in ("robust_phase","robust_targets","robust_feedback","rows"))
    k = t+24
    require(0 < t and k < len(phase) and not fb[t:k+1,:3].any()
            and np.array_equal(z["write"][:,1],y[:,1]) and (phase[t:k] == "decel").all() and phase[t-1] == "walk"
            and np.all(y[t:k,1] == 0.) and leg_motion(fb[t-1,:3]) in ("WQ","WE"),
            "wrong torque window")
    # Only include frames on this zero request. Ignore any later restart.
    active = np.flatnonzero(fb[t:,:3].any(axis=1))
    end = t+int(active[0]) if len(active) else len(phase)
    loads = fb[k:end,12:16]
    require(np.array_equal(loads, x[k:end,10:14]), "delayed load input")
    first, double = tripod(loads)
    modes = np.flatnonzero(y[k:end,1])
    entry = int(modes[0]) if len(modes) else None
    require(first == entry, "position entry not explained by third support")
    # Project the 230 ms CTS target on the actual 240 ms body.
    roll,pitch = np.deg2rad(x[k,4:6])
    up = np.array([-np.sin(pitch), np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll)])
    measured = x[k,46:56:3] - RADIUS
    model = clearance(x[k,3],up,x[k,20:32].reshape(3,4).T)
    require(np.max(abs(measured-model)) < 1.e-6, "incorrect FK frame")
    q = y[k-1,26:38].reshape(3,4).T
    request = clearance(x[k,3],up,q)
    lower, upper = lowest(x[k,3],up,q)
    require(np.all(lower <= request) and np.all(upper-lower < .00006), "bad grid")
    return dict(first=first, double=double, count=int((loads[0] > 5.).sum()),
                measured=1000*measured[2:], request=1000*request[2:], lower=1000*lower[2:],
                last_ms=(end-t-1)*10, error_mm=1000*np.max(abs(measured-model)))


def rows(base):
    for seed in (226101,226102):
        for row in baseline(base,seed)[1]["parent"].values():
            with source(base/"v2-raw1206",row) as z:
                check_archive(z,row,"parent",seed)
                f = z["robust_feedback"]
                for stop in [*row["tracking"]["pauses"],row["stop"]]:
                    t = stop["release"]
                    if t < len(f) and leg_motion(f[t-1,:3]) in ("WQ","WE"):
                        yield row["arm"]["mode"]+" "+row["key"],seed,row,inspect(z,t)
    for scene, pair in match.split(base):
        for seed,(item,row) in pair.items():
            with source(base/"v2-match1215",row) as z:
                check_archive(z,row,"parent",seed)
                yield scene[:12],seed,row,inspect(z,item["release"])


def report(base):
    check_model()
    records = list(rows(base))
    require(len(records)==12, "incomplete public sample")
    lines = ["# 첫 위치 제어 진입과 뒷발 지면 여유", "",
             "1206의 전진 선회 정지 6회와 1215의 세 쌍을 원본 v10으로 확인했다. "
             "240ms부터 전달 하중이 각각 5N을 넘은 발이 셋 이상인 첫 틱과 실제 위치 제어 진입이 일치했다. "
             "두 틱 열은 10ms 뒤에도 세 발 이상인 첫 구간의 시작이다. 발 구성은 바뀔 수 있다. "
             "진입 전은 CTS 토크 제어다. 시각은 정지 요청 기준이며 마지막 열의 종합은 전체 시행 판정이다.", "",
             "높이는 240ms의 실제 몸통 위치와 방향에서 발 충돌구 바닥과 지면 사이의 거리다. "
             "각 칸은 왼뒤 / 오른뒤다. 목표는 230ms에 보낸 토크를 산출할 때의 CTS 기본 목표다. "
             "하한은 그 주위 각 관절 ±0.04rad를 모두 허용한 정적 최저 높이의 보수적 추정이다.", "",
             "|장면|시드|240ms 지지 수|첫 진입 ms|두 틱 ms|실측 mm|목표 mm|목표 최저 하한 mm|관측 끝 ms|종합|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name,seed,row,r in records:
        def clock(value):
            return "없음" if value is None else str(240+10*value)
        def pair(field):
            return " / ".join(f"{value:+.2f}" for value in r[field])
        lines.append(f"|{name}|{seed}|{r['count']}|{clock(r['first'])}|{clock(r['double'])}|"
                     f"{pair('measured')}|{pair('request')}|{pair('lower')}|{r['last_ms']}|"
                     f"{'통과' if row['passed'] else '미달'}|")
    error = max(r['error_mm'] for *_,r in records)
    lines += ["", f"충돌구 중심의 2mm 오프셋을 포함한 높이 재구성 오차는 최대 {error:.6f}mm다. "
              "각 관절 5점씩 평가한 뒤 보간 오차 상한 0.06mm 이내를 차감했다. "
              "양수 하한이면 해당 몸통 자세와 CTS 목표에서 허용 범위 안의 관절 목표만 바꿔서는 "
              "기하학적으로 바닥에 이르지 않는다. 관성, 토크, 그 전의 몸통 변화와 실제 착지 여부를 "
              "예측하지 않는다. 음수는 접지를 보장하지 않는다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    print(report(parser.parse_args().base.resolve()),end="")
