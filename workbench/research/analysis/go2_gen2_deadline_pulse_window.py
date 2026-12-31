"""Trace the two common loaded turning stops, independently of pulse direction."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_gen2_deadline_pulse_report as pulses
from .go2_gen2_deadline_transfer_pairs import require


def separate(rows, t0, t1):
    """Symmetric product difference for world foot height in mm (not forces)."""
    a = rows[[t0, t1]]
    r = Rotation.from_euler("xyz", a[:, 4:7], degrees=True).as_matrix()
    base = a[:, 1:4]
    feet = a[:, 44:56].reshape(2, 4, 3)
    leg = (feet - base[:, None]) @ r
    # z_foot = z_base + row_Z(R) * vector_to_foot_in_body
    rise = 1000.*(base[1, 2]-base[0, 2])
    tilt = 500.*(leg[1]+leg[0]) @ (r[1, 2]-r[0, 2])
    reach = 500.*(leg[1]-leg[0]) @ (r[1, 2]+r[0, 2])
    total = 1000.*(feet[1, :, 2]-feet[0, :, 2])
    np.testing.assert_allclose(rise+tilt+reach, total, rtol=0, atol=1.e-8)
    return np.column_stack((np.full(4, rise), tilt, reach, total))


def report(base):
    lines = ["# 1kg 감싸기에서 전진 선회 중 정지한 두 장면", "",
             "두 학습 시드에서 보정 켬·끔 모두 보호 종료한 WQ·WE를 골랐다. 이 표본으로 전체 발생 빈도를 추정하지 않는다. "
             "아래 수치는 같은 16개 공개 장면에서 1193 원본과 1197 실험을 재생한 결과다. 모든 시간은 첫 정지 명령 기준이다.", "",
             "|시드|키|개입 ms|40ms 오른쪽 뒷발 N|개입 때 왼쪽/오른쪽 뒷발 N|10ms 뒤 왼쪽/오른쪽 뒷발 N|",
             "|---|---|---|---|---|---|"]
    effects, heights = [], []
    for seed in (226101, 226102):
        suffix = str(seed-226100)
        prior, plus = pulses.load(base, suffix+"0")
        _, minus = pulses.load(base, suffix+"1")
        for key in ("WQ", "WE"):
            x, = [r for r in prior.values() if r["key"]==key and r["arm"]["mode"]=="H"]
            scene = x["scene"]
            first = x["tracking"]["pauses"][0]["release"]
            obs = pulses.original(base/"v2-raw1193", x, seed)
            match = pulses.pair(obs, plus[scene], minus[scene])
            k = match["age"]
            for group, label in (("1193"+suffix+"0","원본"), ("1197"+suffix+"0","정"), ("1197"+suffix+"1","역")):
                result = pulses.read(base/("v2-control"+group)/"scores.json")["records"]
                row = result["parent"][scene]
                if label=="원본":
                    require(row==x and result["off"][scene]["fault"] and row["fault"], "wrong common failure")
                else:
                    checked = (plus if label=="정" else minus)[scene]
                    require(row["evidence"]["hash"] == checked["hashes"][1], "wrong archive")
                with pulses.audit.pairs.source(base/("v2-raw"+group[:4]),row) as z:
                    pulses.audit.check_archive(z, row, "parent", seed)
                    v = z["rows"][first:first+25]
                    require(len(v)==25 and row["tracking"]["pauses"][0]["release"]==first,
                            "wrong release clock")
                    if label == "원본":
                        def loads(t):
                            return "/".join(f"{f:.1f}" for f in v[t, 12:14])
                        lines.append(f"|{seed}|{key}|{k*10}|{v[4, 13]:.1f}|{loads(k)}|{loads(k+1)}|")
                        for t0, t1 in ((0,10),(10,24)):
                            values = separate(v, t0, t1)[3]
                            heights.append(f"|{seed}|{key}|{10*t0}~{10*t1}|"+"|".join(f"{x:+.1f}" for x in values)+"|")
                    low = np.count_nonzero(np.all(v[:24,12:14] <= 5., axis=1))
                    event=row["first_violation"]
                    failure = "없음" if not event else f"{(event['tick']-first)*10}ms {event['reason']}"
                    effects.append(f"|{seed}|{key}|{label}|{low}|{v[24,4]:+.3f}|{v[24,5]:+.3f}|{failure}|{row['fault'] or '없음'}|")
    lines += ["", "## 원본의 오른쪽 뒷발 높이 변화", "",
              "발 충돌구 중심의 세계 높이 변화를 몸통 원점의 상승, 몸통 회전, 몸통에 대한 발의 상대 운동으로 나눴다. "
              "두 시점 회전행렬의 평균과 몸체 좌표상 발 위치의 평균을 써서 합이 원본 높이 변화와 일치하는지 검사했다. "
              "양수는 상승이다. 이는 운동을 나눈 값으로 개별 힘의 인과 기여도는 아니다.", "",
              "|시드|키|시간 ms|몸통 mm|회전 mm|다리 mm|합계 mm|", "|---|---|---|---|---|---|---|", *heights, "",
              "## 같은 정지에서의 물리 결과", "",
              "저하중은 첫 24틱 중 양쪽 뒷발 각각 5N 이하인 틱 수다. 연속 시간이나 공중에 뜬 시간과 구별한다. "
              "정은 감쇠 요청, 역은 반대 부호다. 자세는 240ms 시점이며 마지막 열은 보호 종료 사유다.", "",
              "|시드|키|구성|저하중 틱|롤 °|피치 °|첫 위반|종료|","|---|---|---|---|---|---|---|---|", *effects, ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(report(parser.parse_args().base.resolve(strict=True)), end="")
