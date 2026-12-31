"""Check an exploratory front-calf work sign against the other 1214 records."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_tripod_cohort as cohort
from .go2_gen2_deadline_front_effort import limits
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source


@dataclass(frozen=True)
class Work:
    total: float
    lower: float
    upper: float
    loaded: float
    flexing: float
    windows: tuple


def profile(torque, angle, load, bounds):
    """Torques sampled at the start of each interval, displacement through its end."""
    require(torque.shape == load.shape == (24,2) and angle.shape == (25,2)
            and all(np.isfinite(a).all() for a in (torque,angle,load)), "incomplete work clock")
    travel = np.diff(angle,axis=0)
    work = torque*travel
    actual,lo,hi = bounds
    mid = work[8:16]
    require(abs(mid.sum()-actual)<1.e-9 and lo-1.e-9 <= actual <= hi+1.e-9, "work mismatch")
    windows = tuple(float(work[start:start+8].sum()) for start in (0,7,8,9,16))
    return Work(actual,lo,hi,float(mid[load[8:16]>5.].sum()),
                float(mid[travel[8:16]<0.].sum()),windows)


def measure(z,t):
    bounds = limits(z,t)
    interval = slice(t,t+24)
    # The final write is leg-major, unlike the reconstructed PD motor array.
    write = z["write"][interval]
    x = z["rows"][t:t+25]
    require(len(write)==24 and not write[:,1].any()
            and (z["robust_phase"][interval]=="decel").all(), "not a full torque ramp")
    np.testing.assert_array_equal(x[:-1,28:30],z["robust_feedback"][interval,24:26])
    return profile(write[:,[9,12]],x[:,28:30],x[:-1,10:12],bounds)


def terrain(base):
    match = cohort.entry.match
    index = read(base/"v2-edge1214world/edge.json",match.PIN)["records"]
    seen = set()
    for name,pin in read(base/"v2-causes1173/pins.json",match.cohort.PINS).items():
        panel = read(base/name,pin)
        require(panel["public"] and not panel["promote"] and not panel["sealed"],name)
        for scene,row in panel["records"]["parent"].items():
            digest = row["evidence"]["hash"]
            item = index[digest]
            clock = item["clock"]
            t = match.cohort.release(clock)
            require(digest not in seen and t==item["release"] and scene==row["scene"]
                    and row["updates"]==10,"changed 1214 population")
            seen.add(digest)
            if t is None or clock["terrain"] is None:
                continue
            with source(base/"v2-work1228",row) as z:
                require(clock==match.cohort.timeline.clock(row,z),"changed stop or outcome")
                yield dict(scene=scene,seed=panel["seed"],kg=clock["payload"],
                           command=clock["last_request"],ok=row["passed"],extra=measure(z,t))
    require(seen==set(index) and len(seen)==192,"incomplete 1173 panel")


def counts(items):
    n=len(items)
    require(n>0,"empty outcome group")
    def negative(values):
        return f"{sum(x<0. for x in values)}/{n}"
    return [negative(w) for w in zip(*(v.windows for v in items),strict=True)] + [
        negative(v.loaded for v in items), f"{np.median([v.total for v in items]):+.3f}",
        f"{np.median([v.flexing for v in items]):+.3f}",
        f"{sum(v.lower<=0.<=v.upper for v in items)}/{n}"]


def report(base):
    first = list(cohort.collect(base,measure))
    other = list(terrain(base))
    scenes = {r["scene"] for r in first}
    require(len(first)==26 and len(scenes)==15 and len(other)==11 and
            scenes.isdisjoint(r["scene"] for r in other),"changed public sets")
    groups = (("평지",first),("지형",other))
    out=["# 1228 · 전진 선회 제동 때 앞다리 무릎이 한 일","",
         "1173 공개 192회 중 1214의 감싸기 전진 선회 조건을 만족한 37회다. "
         "평지 26회에서 관절과 구간을 사후 선택했다. 기존 지형 11회에는 그대로 적용했다. "
         "전체 통과와 첫 미달이 정지 중 기울기인 경우만 비교한다. 장면과 시드가 중복될 수 있다. "
         "다른 실패를 포함한 임의 주행의 성공률은 추정하지 않는다.","",
         "구간별로 두 앞다리 종아리 모터의 순일이 음수인 건수를 센다. 매 10ms 시작에 쓴 토크와 "
         "다음 기록까지의 관절각 변화량을 곱했다. 음수면 관절 움직임에 저항하는 방향이 우세했다. "
         "지면에 전달된 일이나 배터리 소비량은 알 수 없다.","",
         "|바닥|종합|0~80|70~150|80~160|90~170|160~240ms|하중 시 음수|순일 중앙값 J|접힐 때 중앙값 J|0 포함|",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label,records in groups:
        for ok in (True,False):
            items = [r["extra"] for r in records if r["ok"]==ok]
            out.append(f"|{label}|{'통과' if ok else '미달'}|"+"|".join(counts(items))+"|")
    out += ["","마지막 네 열은 80~160ms다. 하중은 각 발의 구간 시작 시 5N 초과, 접힘은 관절각 감소다. "
            "범위는 관측 경로와 CTS, 모터 한계를 고정하고 10ms마다 기존 학습 잔차 전체를 ±0.04rad 안에서 "
            "자유롭게 대체한 값이다. 변화율과 50Hz 유지를 생략했다. 0 포함은 이 범위가 0에 닿는 횟수다. "
            "실제 운동이 달라질 때의 한계는 아니다.","",
            "|바닥|장면|시드|kg|직전|종합|순일 J|하중 시 J|접힐 때 J|하한 J|상한 J|",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for label,records in groups:
        for r in sorted(records,key=lambda r:(r["scene"],r["seed"])):
            v=r["extra"]
            out.append(f"|{label}|{r['scene'][:12]}|{r['seed']}|{r['kg']}|{r['command']}|"
                       f"{'통과' if r['ok'] else '미달'}|{v.total:+.3f}|{v.loaded:+.3f}|"
                       f"{v.flexing:+.3f}|{v.lower:+.3f}|{v.upper:+.3f}|")
    return "\n".join([*out,""])


def paired(base,study,stage,inputs):
    """Only compare a first intervention after the frozen whole-run pair audit."""
    if study=="1225":
        from . import go2_gen2_deadline_retention_report as audit
    elif study=="1227":
        from . import go2_gen2_deadline_onset_report as audit
    else:
        raise ValueError("unexpected public panel")
    contents(base/f"v2-frozen{study}/stage.sha256",stage)
    jobs,_,_=audit.pairs.frozen_jobs(base,inputs)
    out=[f"# {study} · 처음 바뀐 전진 선회 제동","",
         "1206과 같은 공개 장면 및 같은 시드다. 앞다리 두 종아리의 지령 토크와 실제 관절각 변화로 "
         "정지 요청 80~160ms의 순일을 구했다. 종합은 재출발과 마지막 정지를 포함한다. "
         "범위는 원본의 운동이 고정됐을 때의 계산이다.","",
         "|시드|개입|시작|직전|원본 J|원본 하한 J|원본 상한 J|개입 J|부호 변경|종합|",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for seed in (226101,226102):
        control=audit.original.baseline(base,seed)
        for ident in sorted(jobs):
            if jobs[ident]["spec"]["seed"]!=seed:
                continue
            rows,changed=audit.checked(base,ident[4:],control,jobs,stage,inputs)
            records=read(base/f"v2-control{ident}/scores.json")["records"]["parent"]
            for scene in sorted(changed):
                row=rows[scene]
                if study=="1227":
                    t=changed[scene][0]["release"]
                    label="첫 감속 분산"
                else:
                    t=row["release"]
                    label="신전" if ident[-1]=="1" else "반대"
                old=control[1]["parent"][scene]
                new=records[scene]
                with source(base/"v2-raw1206",old) as a, source(base/f"v2-raw{study}",new) as b:
                    cmd=cohort.entry.leg_motion(a["robust_feedback"][t-1,:3])
                    require(cmd in ("WQ","WE"),"different stop")
                    before,after=measure(a,t),measure(b,t)
                different=np.sign(before.total)!=np.sign(after.total)
                result=" → ".join("통과" if score["passed"] else "미달" for score in (old,new))
                out.append(f"|{seed}|{label}|{row['arm']} {row['key']}|{cmd}|{before.total:+.3f}|"
                           f"{before.lower:+.3f}|{before.upper:+.3f}|{after.total:+.3f}|"
                           f"{'변경' if different else '유지'}|{result}|")
    return "\n".join([*out,""])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("--compare",nargs=3,metavar=("STUDY","STAGE","INPUTS"))
    args=parser.parse_args()
    base=args.base.resolve()
    print(paired(base,*args.compare) if args.compare else report(base),end="")
