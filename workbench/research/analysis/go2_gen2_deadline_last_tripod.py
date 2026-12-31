"""1212. Recompute final forefoot selection margins using public 1206 telemetry."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .go2_gen2_deadline_clip_clock import FEET
from .go2_gen2_deadline_failure_clock import leg_motion
from .go2_gen2_deadline_floor_clock import rotation
from .go2_gen2_deadline_rehost_report import baseline, contents, read, require, source


def margin(triangle, point):
    edges = np.roll(triangle, -1, axis=0) - triangle
    normal = np.column_stack((-edges[:, 1], edges[:, 0]))
    lengths = np.linalg.norm(normal, axis=1)
    area = normal[0] @ (triangle[2]-triangle[0])
    require(lengths.min() >= .001 and abs(area) >= 1.e-5, "degenerate support triangle")
    return np.min(np.sign(area)*np.sum(normal*(point-triangle), axis=1)/lengths)


def reserve(front, entry, xyz, obs):
    """RepairFinish._support at selection, before swing duration is shortened."""
    require(front in (0, 1), "expected a front toe")
    support = np.arange(4) != front
    force = obs[12:16][support]
    require(np.min(force) > 5., "unloaded tripod at selection")
    feet = obs[40:52].reshape(4, 3)[support]
    triangle = feet[:, :2]
    cop = force@triangle/force.sum()
    axis = np.array([np.cos(entry[5]), np.sin(entry[5])])
    ticks = 10 if entry[6:8]@axis > .10 else 12
    center = xyz[:2]+.010*axis
    predicted = center+.005*ticks*obs[6:8]
    pressure = margin(triangle, cop)-.008
    dynamic = margin(triangle, predicted)+.25*(xyz[2]-feet[:, 2].mean())
    return np.array([pressure, dynamic])*1000.


def first_low(force, k, end):
    """First contiguous low interval, right endpoint excluded."""
    require(k < end <= len(force) and force[k] > 5., "missing initial support")
    hits = np.flatnonzero(force[k:end] <= 5.)
    if not len(hits):
        return None
    start = k+int(hits[0])
    resumed = np.flatnonzero(force[start:end] > 5.)
    require(len(resumed), "right-censored low interval")
    return start, start+int(resumed[0])


def height_terms(x, f, foot, begin, end):
    """Per-step symmetric decomposition of measured toe height in world axes."""
    points = f[begin:end+1, 40+foot*3:43+foot*3]
    origin = x[begin:end+1, 1:4]
    poses = np.stack([rotation(rpy) for rpy in f[begin:end+1, 3:6]])
    local = np.einsum("tji,tj->ti", poses, points-origin)
    vertical = poses[:, 2]
    result = np.array([origin[-1, 2]-origin[0, 2],
                       .5*np.sum(np.diff(vertical, axis=0)*(local[1:]+local[:-1])),
                       .5*np.sum(np.diff(local, axis=0)*(vertical[1:]+vertical[:-1]))])
    np.testing.assert_allclose(result.sum(), points[-1, 2]-points[0, 2], atol=1.e-12, rtol=0.)
    return result*1000.


def inspect(row, z):
    t = row["stop"]["release"]
    phase, f = z["robust_phase"], z["robust_feedback"]
    if t >= len(f) or f[t-1, 0] >= 0.:
        return None
    x, target = z["rows"], z["robust_targets"]
    case = json.loads(str(z["case"]))
    require(case["scene"] == row["scene"] and case["split"] == "screen"
            and case["reverse_stop"] == dict(mode="transfer", power=2., short_swing=True)
            and case["reverse_turn"] and phase[t] == "decel"
            and x.shape == (len(f)+1,59) and f.shape == (len(phase),52)
            and np.isfinite(f).all() and np.isfinite(x).all()
            and np.array_equal(x[:,0], np.arange(len(x)))
            and np.array_equal(f[t:, 6:16], np.c_[x[t:-1,14:20], x[t:-1,10:14]])
            and np.array_equal(f[t:, 40:52], x[t:-1,44:56]), "different route or feedback")
    entry = t+int(np.flatnonzero(target[t:,1] == 1.)[0])
    stop = t+int(np.flatnonzero(phase[t:] == "settle")[0])
    hold = stop+int(np.flatnonzero(phase[stop:] == "hold")[0])
    starts = [(i, FEET.index(phase[i][6:])) for i in range(entry,stop)
              if phase[i].startswith("place_") and phase[i] != phase[i-1]]
    require(len(starts) == 4 and len({leg for _,leg in starts}) == 4
            and (target[entry:stop+1,1] == 1.).all() and not f[t:hold,:3].any(),
            "ambiguous final placement")
    k, front = starts[-1]
    if front >= 2:
        return {"last_hind": True}
    rear = 3-front
    margins = reserve(front, f[entry], x[k,1:4], f[k])
    require(margins.min() >= 0., "selection would have been rejected")
    low = first_low(f[:,12+rear], k, hold+1)
    fore = np.flatnonzero(f[k:stop+1,12+front] <= 5.)
    return dict(last_hind=False, scene=row["scene"], arm=row["arm"]["mode"], key=row["key"],
                command=leg_motion(f[t-1,:3]), entry=entry, tick=k, stop=stop,
                order="→".join(FEET[i] for _,i in starts), rear=FEET[rear],
                loads=f[k-1:k+2,12+rear], margin=margins, low=low,
                fore_low=k+int(fore[0]) if len(fore) else None,
                terms=height_terms(x,f,rear,k-1,stop),
                stand=row["stand"], passed=row["passed"], fault=row["fault"])


def collect(base):
    rows, omitted = [], 0
    for seed in (226101,226102):
        _, records = baseline(base, seed)
        for group in ("off", "parent"):
            for row in records[group].values():
                if not row.get("stop"):
                    continue
                with source(base/"v2-raw1206", row) as z:
                    item = inspect(row, z)
                if item is None:
                    continue
                if item["last_hind"]:
                    omitted += 1
                    continue
                rows.append(dict(item, seed=seed, role="끔" if group=="off" else "v10"))
    require(len(rows) == 17 and omitted == 3, "changed reverse-stop cohort")
    inputs = read(base/"v2-raw1206/jobs-control120620b0/optimized/manifest.json")["inputs"]["research"]
    for name in ("go2_compound_finish.py", "go2_repair_finish.py", "go2_compound_trial.py"):
        contents(base/"v2-tail1208/frozen"/name, inputs[name]["sha256"])
    return sorted(rows, key=lambda r:(r["arm"],r["key"],r["seed"],r["role"]))


def report(base):
    rows = collect(base)
    main = [r for r in rows if r["arm"] == "H" and r["key"] == "SQ"]
    require(len(main) == 4 and len({r["scene"] for r in main}) == 1, "different H SQ panel")
    lines = ["# 1212 · 후진 제동에서 마지막 앞발을 고른 시점의 지지 여유", "",
             "공개 1206의 두 시드와 학습 보정 켬·끔 64회 중 최종 정지 직전 후진은 20회였다. "
             "마지막에 뒷발을 옮긴 3회는 제외했다. 같은 환경과 보정 끔 대조가 중복되므로 독립 시행 수로 해석하지 않는다.",
             "", "장면은 팔 하중과 시작 키, 직전은 마지막 정지 직전 전달 명령이다. "
             "하중은 선택 직전·선택·다음 틱의 대각 뒷발 수직력이다. 앞·뒤 저하중은 선택부터 처음 5N 이하가 된 틱이다. "
             "뒷발은 첫 연속 구간의 마지막 틱까지 포함했다. 1틱은 10ms다.", "",
             "압력 여유는 남은 세 발의 수직력 가중 중심에서 삼각형 경계까지의 내부 거리에서 8mm를 뺀 값이다. "
             "동적 여유는 예상 몸통 위치의 내부 거리에 높이 차의 25%를 더했다. "
             "두 수치 모두 원래 선택식 기준이며 실측 무게중심 여유로 해석할 수 없다.", ""]
    for title, batch in (("감싸기 1kg 후진 선회",main),
                         ("다른 후진 정지", [r for r in rows if r["scene"] != main[0]["scene"]])):
        lines += ["## "+title, "", "|장면|시드|보정|직전|배치 순서|선택 틱|대각 뒷발 하중 N|압력·동적 여유 mm|앞 저하중 틱|뒤 저하중 틱|뒤 지속 ms|Stand·종합|",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in batch:
            load = "→".join(f"{v:.1f}" for v in r["loads"])
            support = " · ".join(f"{v:.2f}" for v in r["margin"])
            verdict = " · ".join("통과" if ok else "미달" for ok in (r["stand"], r["passed"]))
            low = r["low"]
            interval = f"{low[0]}~{low[1]-1}" if low else "없음"
            lines.append(f"|{r['arm']} {r['key']}|{r['seed']}|{r['role']}|{r['command']}|{r['order']}|"
                         f"{r['tick']}|{r['rear']} {load}|{support}|{r['fore_low'] or '없음'}|{interval}|"
                         f"{(low[1]-low[0])*10 if low else 0}|{verdict}|")
        lines.append("")
    lost, = [r for r in main if not r["stand"]]
    require(lost["fault"] == "unloaded_stand" and lost["low"] and lost["fore_low"], "changed loss")
    a,b = lost["low"]
    body, turn, leg = lost["terms"]
    lines += ["## 관측된 순서", "",
              f"{lost['seed']}의 {lost['role']}에서 {lost['tick']}틱에 마지막 앞발을 선택했고, "
              f"{a}틱에 대각 뒷발 하중이 먼저 빠졌다. 앞발은 {lost['fore_low']}틱에 저하중이 됐다. "
              f"{lost['stop']}틱에 정착을 시작했고 {b}틱에 뒷발이 처음 5N을 다시 넘었다.", "",
              f"선택 직전부터 정착 진입까지 대각 뒷발 높이 변화 {body+turn+leg:+.2f}mm를 분해하면 "
              f"몸통 높이 {body:+.2f}mm, 몸통 회전 {turn:+.2f}mm, 관절 상대 운동 {leg:+.2f}mm다. "
              "매 틱 회전과 발 상대 좌표의 곱을 양 끝 평균과 차로 나눠 합산했다.", "",
              f"대각 뒷발 저하중은 {len(rows)}회 중 {sum(bool(r['low']) for r in rows)}회에서 나타났고, "
              f"그중 {sum(bool(r['low']) and r['stand'] for r in rows)}회는 Stand에 복귀했다. "
              "선택 당시 하중과 여유의 차이는 관측값이다. 선택을 늦출 때의 회복 여부는 확인하지 않았다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(report(cli.parse_args().base.resolve()), end="")
