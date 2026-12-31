"""Separate vertical translation and attitude on exposed, flat turn stops."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_lead_report as lead
from . import go2_gen2_deadline_tripod_cohort as cohort
from .go2_gen2_deadline_rear import center
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


def up(row):
    roll,pitch = np.deg2rad(row[4:6])
    return np.array([-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)])


def static(before, after, q):
    """Each bound uses exactly the same two rear CTS targets at +230 ms."""
    original = cohort.entry.lowest(after[3],up(after),q)
    prior = cohort.entry.lowest(before[3],up(before),q)
    dz = after[3]-before[3]
    # Translation moves the entire interval without changing its width.
    return dict(lower=1000*original[0][2:], grid=1000*original[1][2:],
                z=1000*(original[1][2:]-dz), angle=1000*(prior[1][2:]+dz),
                both=1000*prior[1][2:], dz=1000*dz)


def available(f, t):
    """Record the first 50 Hz chance with rising base and front/rear support.

    Only the current and previous 10 ms observation are used. These are
    candidate opportunities, never a success, safety or actuation rule.
    """
    require(t>0 and t+8<len(f) and f.shape[1]==52 and
            np.isfinite(f[t-1:t+9,8:16]).all(), "missing feedback")
    for k in range(t+t%2,t+9,2):
        prior = f[k-1:k+1]
        supported = (prior[:,12:16]>7.).all(0)
        if (prior[:,8]>0.).all() and supported[:2].any() and supported[2:].any():
            return 10*(k-t)
    return None


def sample(z, t):
    rows = z["rows"]
    require(t >= 8 and t+25 < len(rows) and np.allclose(
        np.diff(rows[t-8:t+25,0]),1.,atol=0.,rtol=0.), "invalid 10 ms clock")
    f = z["robust_feedback"]
    require(np.array_equal(f[t-1:t+9,8],rows[t-1:t+9,16]) and
            np.array_equal(f[t-1:t+9,12:16],rows[t-1:t+9,10:14]),
            "different delivered kinematics or loads")
    com = center(z,rows)[:,2]
    q = z["robust_targets"][t+23,26:38].reshape(3,4).T
    values = static(rows[t],rows[t+24],q)
    values["vz"] = 1000*f[t,8]
    values["available"] = available(f,t)
    for k in (-8,-3,3,8,24):
        values[k] = 1000.*(com[t+k]-com[t])
    return values


def signed(p):
    return " / ".join(f"{v:+.2f}" for v in p)


def timing(v):
    return "–" if v is None else str(240+10*v)


def replay(base, suffixes):
    contents(base/"v2-frozen1216/stage.sha256",lead.STAGE)
    jobs, _, _ = lead.pairs.frozen_jobs(base,lead.INPUTS)
    for i in sorted({s[0] for s in suffixes}):
        seed = 226100+int(i)
        control = lead.original.baseline(base,seed)
        for j,s in enumerate(sorted(s for s in suffixes if s[0]==i)):
            rows,_ = lead.checked(base,s,control,jobs)
            scores = read(base/("v2-control1216"+s)/"scores.json")["records"]["parent"]
            for scene, pair in rows.items():
                if pair["arm"] != "H" or pair["leg"] is None:
                    continue
                t = pair["release"]
                sources = (("원본","original","v2-raw1206",control[1]["parent"][scene]),
                           ("앞" if s[1]=="1" else "뒤","pulse","v2-raw1216",scores[scene]))
                for label,side,folder,row in sources[int(j>0):]:
                    with source(base/folder,row) as z:
                        require(pair["hashes"][int(side=="pulse")] == row["evidence"]["hash"]
                                and cohort.entry.leg_motion(z["robust_feedback"][t-1,:3])==pair["key"]
                                and "terrain_world" not in z, "different turn or floor")
                        check = cohort.entry.inspect(z,t)
                        history = cohort.history(z,t)
                        obs = sample(z,t)
                        np.testing.assert_allclose(check["lower"],obs["lower"],atol=1.e-8,rtol=0.)
                        gate = pair[side]["first_violation"]
                        require(not gate or (gate["reason"]=="tilt" and gate["tick"]>t+25),
                                "changed failure or insufficient window")
                        age = 10*(gate["tick"]-t) if gate else "–"
                        yield (seed,pair["key"],label,obs,check,history,age)


def report(base, suffixes):
    cohort.entry.check_model()
    cases = list(cohort.collect(base, sample))
    require(len(cases)==26 and len({r["scene"] for r in cases})==15,"incomplete cohort")
    lines = ["# 제동 요청 전후의 수직 이동과 뒷발 도달 여유", "",
             "1217 평지 15장면 26회의 추가 분석이다. 질량중심은 운반물을 포함한 링크 실측값의 "
             "질량 가중 평균이다. 구간별 끝 높이에서 시작 높이를 뺐다. 단위는 mm다. "
             "80ms는 사후 비교 시각이며 제어기 입력이나 합격 기준으로 쓰지 않는다.", "",
             "|종합|수|−80→0 상승|−30→0 상승|0→30 상승|0→80 상승|0→240 상승|",
             "|---|---|---|---|---|---|---|"]
    for ok in (True,False):
        a = [r["extra"] for r in cases if r["ok"]==ok]
        def stat(k):
            dz = np.array([r[k] for r in a])*np.sign(k)
            return f"{sum(dz>0)}/{len(dz)} ({np.median(dz):+.2f})"
        lines.append(f"|{'통과' if ok else '미달'}|{len(a)}|"+"|".join(stat(k) for k in (-8,-3,3,8,24))+"|")
    lines += ["", "괄호 안은 상승·하강을 모두 포함한 해당 집단의 높이 변화 중앙값이다.", "",
              "### 감속 0~80ms에 관측만으로 구분할 수 있는 구간", "",
              "각 20ms 갱신에서 직전과 현재의 몸통 수직속도가 모두 양수이고 동일한 앞발 하나와 "
              "뒷발 하나가 각각 두 표본 내내 7N 초과인 첫 시점을 센다. "
              "제어기에 이미 전달된 신호만 사용했다. 이 표본에서 실측 신호와 일치했다. "
              "상승 중인 성공 사례도 있으므로 신호만으로 실패를 단정하거나 자동 개입하지 않는다.", "",
              "|종합|수|기회 있음|그중 질량중심 0→80 상승|기회 없음 중 상승|",
              "|---|---|---|---|---|"]
    for ok in (True,False):
        a = [r["extra"] for r in cases if r["ok"]==ok]
        seen = [x for x in a if x["available"] is not None]
        missed = [x for x in a if x["available"] is None]
        lines.append(f"|{'통과' if ok else '미달'}|{len(a)}|{len(seen)}|{sum(x[8]>0 for x in seen)}|"
                     f"{sum(x[8]>0 for x in missed)}|")
    locked = [r for r in cases if np.all(r["extra"]["lower"]>0)]
    require(locked and all((r["clear"] is not None)==np.all(r["extra"]["lower"]>0)
                           for r in cases), "inconsistent target bound")
    lines += ["", "## 240ms에 두 뒷발 목표의 최저 하한이 모두 지면보다 높은 경우", "",
              "230ms의 CTS 목표를 유지하고 240ms의 몸통 높이, 회전 또는 둘 다 정지 요청 때 값으로 "
              "바꿔 기구학만 다시 계산했다. 아래 값은 두 뒷발 중 더 낮은 격자점의 바닥 높이다. "
              "음수이면 ±0.04rad 안에 지면까지 내려가는 정적 목표가 최소 하나 있었다. "
              "속도·토크·지면 반력·다른 발 자세를 만족하는 동작을 입증하지 않는다.", "",
              "|장면|시드|종합|몸통 상승|원래|높이 복원|회전 복원|둘 다 복원|",
              "|---|---|---|---|---|---|---|---|"]
    for r in locked:
        x = r["extra"]
        lines.append(f"|{r['scene'][:12]}|{r['seed']}|{'통과' if r['ok'] else '미달'}|{x['dz']:+.2f}|"
                     +"|".join(f"{min(x[k]):+.2f}" for k in ("grid","z","angle","both"))+"|")
    lines.append("|합계|지면 도달 격자점 수가 1개 이상인 시행|–|–|"+"|".join(
        f"{sum(min(r['extra'][k])<=0 for r in locked)}/{len(locked)}" for k in ("grid","z","angle","both"))+"|")
    lines += ["", "## 공개 1206과 1216에서 감싸기 1kg 중 처음 멈춘 장면", "",
              "앞·뒤는 앞발 목표를 앞이나 뒤로 옮긴 진단이다. 위 집단과 합치지 않는다. "
              "시각은 정지 요청 후 ms다. 저하중은 양 뒷발 모두 5N 이하로 240ms까지 이어진 구간의 시작, "
              "도달 제한은 두 뒷발 목표 하한이 양수로 이어진 구간의 시작이다. "
              "첫 진입은 위치 제어, 두 틱은 세 발 이상 5N 초과가 처음 두 틱 이어진 시작이다. "
              "미달은 최초 기울기 초과 시점이며 보호 종료와 다르다. –는 관측 구간에 해당 사건이 없었다.", "",
              "|시드|키|앞발|첫 관측 기회 ms|요청 시 몸통 mm/s|질량중심 −30→0|0→80|몸통 0→240|저하중|도달 제한|실측 왼뒤 / 오른뒤|목표 하한 왼뒤 / 오른뒤|높이만 복원 시 최저 격자점|첫 진입|두 틱|미달|",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    data = list(replay(base,suffixes))
    require(len(data)==2*(len(suffixes)+len(set(s[0] for s in suffixes))), "unexpected interventions")
    for seed,key,label,x,r,h,age in sorted(data,key=lambda d:d[:2]):
        lines.append(f"|{seed}|{key}|{label}|{x['available'] if x['available'] is not None else '–'}|"
                     f"{x['vz']:+.0f}|{-x[-3]:+.2f}|{x[8]:+.2f}|{x['dz']:+.2f}|"
                     f"{h['light'] or '–'}|{h['clear'] or '–'}|{signed(r['measured'])}|"
                     f"{signed(x['lower'])}|{signed(x['z'])}|{timing(r['first'])}|{timing(r['double'])}|{age}|")
    return "\n".join([*lines,""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--suffix",choices=lead.pairs.SUFFIXES,action="append")
    args=cli.parse_args()
    print(report(args.base.resolve(),args.suffix or lead.pairs.SUFFIXES),end="")
