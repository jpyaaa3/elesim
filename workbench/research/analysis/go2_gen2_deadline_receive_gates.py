"""Independently rescore public 1231 stops and check paired regressions against 1206."""
from argparse import ArgumentParser
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import median

import numpy as np

from . import go2_gen2_deadline_receive_report as receive
from .go2_gen2_deadline_map import score
from .go2_gen2_deadline_transfer_pairs import contents, require, source


@dataclass(frozen=True)
class Stop:
    ticks: int
    complete: bool
    functional: bool
    precise: bool
    hold: int | None
    strict_hold: int | None
    restart_ticks: int | None
    distance: float | None
    peak: float | None
    path: float | None


@dataclass(frozen=True)
class Comparison:
    phase: str
    before: Stop
    after: Stop
    common_delta: float | None
    common_peak_delta: float | None

    @property
    def comparable(self):
        return self.before.complete and self.after.complete

    @property
    def longer(self):
        return self.comparable and self.after.distance > self.before.distance


def windows(row):
    for pause in row["tracking"]["pauses"]:
        start,end = pause["release"],pause["restart"]
        fresh = pause["first_fresh_cts"]
        yield ("중간",start,end,pause,pause["precision"],None if fresh is None else fresh-end)
    stop = row["stop"]
    # Both public payloads use the registered random final window at 100 Hz.
    require(stop["profile"]=="random", "unexpected stop profile")
    yield ("최종",stop["release"],stop["release"]+300,stop["functional"],stop["strict"],None)


def trajectory(x,row,window):
    phase,start,end,functional,precise,delay = window
    n = row["ticks"]
    require(len(x)==n+1 and end-start==(220 if phase=="중간" else 300), "wrong stop clock")
    complete = n>=end if phase=="중간" else row["stop"]["complete"]
    xy = x[start:min(end,n)+1,1:3]
    radial = np.linalg.norm(xy-xy[:1],axis=1)
    reached = len(radial)>1
    key = "final_hold" if phase=="중간" else "tail"
    return Stop(max(0,len(radial)-1), complete, functional["ok"], precise["ok"],
                functional.get(key) if complete else None,precise.get(key) if complete else None,
                delay,float(radial[-1]) if reached else None,float(radial.max()) if reached else None,
                float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()) if reached else None), radial


def stops(a,b,old,new):
    """Censored stops get only a common-time diagnostic, never a distance win."""
    result = []
    for before,after in zip(windows(old),windows(new),strict=True):
        require(before[:3]==after[:3], "different schedule")
        left,x = trajectory(a,old,before)
        right,y = trajectory(b,new,after)
        common = min(left.ticks,right.ticks)
        delta = peak = None
        if common:
            delta = float(y[common]-x[common])
            peak = float(y[:common+1].max()-x[:common+1].max())
        result.append(Comparison(before[0],left,right,delta,peak))
    return result


def replay(z,stored,seed):
    case = receive.pairs.swing.check_archive(z,stored,"parent",seed)
    rescored = score(case,z)
    require(all(stored[key]==value for key,value in rescored.items()), "score replay mismatch")
    return z["rows"]


def checked(base,suffix,controls,jobs,stage,inputs):
    rows,_ = receive.checked(base,suffix,controls,jobs,stage,inputs)
    number = "1231"+suffix
    job = jobs[number]
    seed,study = job["spec"]["seed"],job["spec"]["study"]
    current,missing,_ = receive.pairs.provenance(base,number,seed,job,study=study)
    prior = controls[1]["parent"]
    require(not missing and len(rows)==16 and rows.keys()==prior.keys()==current.keys(),
            "different regression panel")
    for scene,row in rows.items():
        old,new = prior[scene],current[scene]
        with source(base/"v2-raw1206",old) as a,source(base/"v2-raw1231",new) as b:
            x,y = replay(a,old,seed),replay(b,new,seed)
            row["stops"] = stops(x,y,old,new)
            row["peak_deg"] = (old["stop"]["tilt"],new["stop"]["tilt"])
            row["excess_ticks"] = (old["stop"]["excess_ticks"],new["stop"]["excess_ticks"])
            if row["writer"]["first"] is None:
                require(row["original"]==row["pulse"]
                        and all(s.before==s.after for s in row["stops"]), "changed unedited result")
    return sorted(rows.values(),key=lambda r:(r["arm"],r["key"],r["scene"]))


def first_excess(outcome):
    event = outcome["first_violation"]
    if event and event["reason"]=="tilt":
        return Decimal(str(event["excess_deg"]))
    return Decimal(0) if outcome["passed"] else None


def medians(rows):
    """Preserve the original tilt-failure cohort and compare before formatting."""
    fixed = [(first_excess(r["original"]),first_excess(r["pulse"])) for r in rows
             if (r["original"]["first_violation"] or {}).get("reason")=="tilt"]
    if not fixed:
        return 0,None,None,False
    old,new = zip(*fixed,strict=True)
    before = median(old)
    after = None if None in new else median(new)
    return len(fixed),before,after,after is not None and 10*after<=9*before


def losses(row):
    old,new = row["original"],row["pulse"]
    flags = [title for field,title in (("passed","종합"),("balance","균형"),("stand","기능"),
                                       ("command","명령"),("observed","관측"))
             if old[field] and not new[field]]
    if not old["fault"] and new["fault"]:
        flags.append("신규 보호")
    if old["fault"] and new["fault"] and old["fault"]!=new["fault"]:
        flags.append("보호 사유 변경")
    if old["fault"] and new["fault"] and new["ticks"]<old["ticks"]:
        flags.append("보호 앞당김")
    for s in row["stops"]:
        if s.before.functional and not s.after.functional:
            flags.append(s.phase+" 기능")
        if s.before.restart_ticks is not None and s.after.restart_ticks is None:
            flags.append("재출발 소실")
        if s.longer:
            flags.append(s.phase+" 거리 증가")
    return flags


def summary(name,rows):
    won = sum(not r["original"]["passed"] and r["pulse"]["passed"] for r in rows)
    lost = sum(r["original"]["passed"] and not r["pulse"]["passed"] for r in rows)
    count,old,new,reduced = medians(rows)
    def present(value):
        return "–" if value is None else str(value)
    changed = [s for r in rows if r["writer"]["first"] is not None for s in r["stops"]]
    complete = [s for s in changed if s.comparable]
    longer = sum(s.longer for s in complete)
    strict = sum(s.before.precise and not s.after.precise for s in changed)
    issues = sum(bool(losses(r)) for r in rows)
    return (f"|{name}{won}|{lost}|{count}|{present(old)}|{present(new)}|"
            f"{'충족' if reduced else '미달' if new is not None else '비교 불가'}|"
            f"{'충족' if won>lost or reduced else '미확인' if new is None else '미달'}|"
            f"{longer}/{len(complete)}|{len(changed)-len(complete)}|{strict}|{issues}|")


def verdict(a,b):
    return ("통과" if a else "미달")+" → "+("통과" if b else "미달")


def state(row):
    fault = row["fault"]
    return f"{fault} ({row['ticks']})" if fault else "없음"


def delta(x,y):
    return "–" if x is None or y is None else f"{(y-x)*1000:+.10g}"


def scene_lines(name,row):
    old,new = row["original"],row["pulse"]
    def result(key):
        return verdict(old[key],new[key])
    def excess(outcome):
        event = outcome["first_violation"]
        if not event:
            return "통과" if outcome["passed"] else "미달"
        return str(first_excess(outcome)) if event["reason"]=="tilt" else event["reason"]
    label = name+f"{row['arm']} {row['key']} {row['scene'][:8]}|"
    changed = "변경" if row["writer"]["first"] is not None else "동일"
    flags = ", ".join(losses(row)) or "–"
    peak = receive.pair(*row["peak_deg"],".5f")
    ticks = receive.pair(*row["excess_ticks"])
    return (f"|{label}{changed}|{result('passed')}|{result('balance')}|{result('stand')}|"
            f"{result('command')}|{state(old)} → {state(new)}|{flags}|",
            f"|{label}{excess(old)}|{excess(new)}|{peak}|{ticks}|")


def stop_lines(label,s):
    a,b = s.before,s.after
    def hold(record,precise=False):
        if not record.complete:
            return "미도달" if record.ticks==0 else "중단"
        accepted = record.precise if precise else record.functional
        return ("통과" if accepted else "미달")+f" ({record.strict_hold if precise else record.hold})"
    def delay(record):
        return None if record.restart_ticks is None else record.restart_ticks*10
    def change(key):
        return delta(getattr(a,key),getattr(b,key)) if s.comparable else "–"
    result = "비교 불가" if not s.comparable else "증가" if s.longer else "유지" if a.distance==b.distance else "감소"
    return (f"|{label}{s.phase}|{receive.pair(a.ticks,b.ticks)}|{hold(a)} → {hold(b)}|"
            f"{hold(a,True)} → {hold(b,True)}|{receive.pair(delay(a),delay(b))}|",
            f"|{label}{s.phase}|{result}|{change('distance')}|{change('peak')}|{change('path')}|"
            f"{min(a.ticks,b.ticks)}|{delta(0.,s.common_delta)}|{delta(0.,s.common_peak_delta)}|")


def report(base,stage,inputs,suffixes):
    require(suffixes and set(suffixes)<=set(receive.pairs.SUFFIXES)
            and len(suffixes)==len(set(suffixes)), "invalid 1231 selection")
    contents(base/"v2-frozen1231/stage.sha256",stage)
    jobs,_,_ = receive.pairs.frozen_jobs(base,inputs)
    totals,safety,tilt,stand,travel = [],[],[],[],[]
    controls = {}
    for suffix in sorted(suffixes):
        seed = 226100+int(suffix[0])
        if seed not in controls:
            controls[seed] = receive.original.baseline(base,seed)
        rows = checked(base,suffix,controls[seed],jobs,stage,inputs)
        name = f"{seed}|"+("내림" if suffix[1]=="1" else "올림")+"|"
        totals.append(summary(name,rows))
        for row in rows:
            status,angle = scene_lines(name,row)
            safety.append(status)
            if row["writer"]["first"] is not None or (row["original"]["first_violation"] or {}).get("reason")=="tilt":
                tilt.append(angle)
            for stop in row["stops"]:
                label = name+f"{row['arm']} {row['key']} {row['scene'][:8]}|"
                pose,distance = stop_lines(label,stop)
                stand.append(pose)
                if row["writer"]["first"] is not None or stop.longer:
                    travel.append(distance)
    return "\n".join([
        "# 1231 · 장면별 기립과 거리 재검산","",
        f"공개 대조 {len(suffixes)}/4묶음. 1206 v10 원본과 변경 기록의 물리 상태에서 판정을 다시 계산했다. "
        "시드와 부호마다 같은 16장면을 따로 비교한다. 원본 → 변경 순이며 키는 시작 명령이다.","",
        "## 개선과 퇴보","",
        "회복과 상실은 종합 판정이 바뀐 수다. 개선 요건은 순복구가 양수이거나 원본에서 첫 미달이 기울기인 "
        "고정 집단의 최초 초과량 중앙값이 10% 이상 감소하는 것이다. 통과는 0으로 두고, 다른 사유로 미달하면 "
        "감소율을 판정하지 않는다. 반올림 전 자료로 비교했다.","",
        "|시드|보정|회복|상실|고정 수|원본 중앙값 °|변경 중앙값 °|10% 감소|개선 요건|거리 증가 / 완전 관측|거리 미비교|정밀 상실|퇴보·확인 장면|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",*totals,"",
        "거리와 정밀 상실 수는 모터 출력이 달라진 장면의 중간·최종 정지를 각각 센다. "
        "기존 성공 상실 또는 신규 보호 시 해당 방향 확대를 중단한다. 기립·보호 악화나 거리 증가도 채택을 막는다. "
        "개선 요건만으로 채택하지 않는다. 이 표는 잔여 시간, 미사용 환경이나 실기 안전을 판정하지 않는다.","",
        "## 전체 장면의 안전과 기능","",
        "보호 사유 옆 괄호는 시작부터 기록된 물리 틱 수다. 보호 종료만으로 전도 여부는 확정되지 않는다. "
        "확인 항목은 이전에 통과한 판정의 상실, 신규 보호, 보호 사유 변경이나 시점 앞당김, 재출발 소실, "
        "완료 구간의 거리 증가다. 보호 시점 차이는 별도 진단이다.","",
        "|시드|보정|장면|모터|종합|균형|기능 기립|명령|보호 종료|퇴보·확인 항목|",
        "|---|---|---|---|---|---|---|---|---|---|",*safety,"",
        "## 출력을 바꾼 장면과 중앙값에 포함된 장면","",
        "최초 미달이 기울기면 한도 초과량을 표시한다. 최대각은 전체 기록에서 롤과 피치 중 더 큰 절댓값이다. "
        "조기 종료로 관측 길이가 달라지면 최대각과 초과 틱도 달라질 수 있다.","",
        "|시드|보정|장면|원본 최초 미달 ° 또는 사유|변경 최초 미달 ° 또는 사유|최대각 °|초과 틱|",
        "|---|---|---|---|---|---|---|",*tilt,"",
        "## 중간 정지와 최종 정지의 기능·정밀 기립","",
        "중간은 220틱, 최종은 300틱이다. 두 판정은 각각 마지막 100틱 유지와 5틱 연속 확정 후 재이탈 금지를 "
        "확인했다. 괄호는 구간 끝까지 이어진 유지 틱 수다. 정밀은 별도 진단이다. 재출발은 요청부터 첫 새 CTS까지다.","",
        "|시드|보정|장면|정지|관측 틱|기능|정밀|재출발 ms|",
        "|---|---|---|---|---|---|---|---|",*stand,"",
        "## 출력 변경 장면의 거리 차이","",
        "거리 차이는 변경에서 원본을 뺀 값이다. 두 기록이 모두 끝까지 관측된 정지에서만 요청 원점 대비 "
        "XY 순변위 증가를 원값으로 판정한다. 최대 이탈과 경로 길이는 별도다. 중단·미도달은 완료 거리에서 제외하고 "
        "양쪽 모두 관측한 시간까지만 비교한다. –는 관측이 부족하거나 해당 구간이 없는 경우다.","",
        "|시드|보정|장면|정지|거리|순변위 차이 mm|최대 이탈 차이 mm|경로 차이 mm|공통 틱|공통 변위 차이 mm|공통 최대 차이 mm|",
        "|---|---|---|---|---|---|---|---|---|---|---|",*travel,""])


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=receive.pairs.SUFFIXES,action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or receive.pairs.SUFFIXES),end="")
