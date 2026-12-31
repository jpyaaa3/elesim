"""Offline R report. Every denominator comes from the plan, never the result directory."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from ..experiments import go2_compound_regression as replay
from .go2_compound_score import history, solver_audit


EXPECTED = dict(brake140=140,brake20=20,back5=5,lateral6=6,diagonal32=32,
                diagonal_extra32=32,pivot48=48,planted4=4)
LABEL = dict(brake140="전진 제동 보정군",brake20="전진 제동 추가군",back5="후진 제동",
             lateral6="횡보",diagonal32="대각 25 mm",diagonal_extra32="추가 대각 25 mm",
             pivot48="피봇",planted4="고정발 공통 정책",walk20="전진 순항",
             precision32="대각 10 mm",precision_extra32="추가 대각 10 mm")
# Physical protocol and original scoring data must agree across both sides of a pair.
PAIR_FIELDS = ("key","r_mode","n","tail","cmd","displacement","split","settle","mu","pose",
               "source","heading","wait","half","phase","phase_bin","reflected","r_group",
               "limits_cm","walk20","historical","historical_precision")
READ_ERRORS = (ValueError,KeyError,IndexError,TypeError,OSError,EOFError,BadZipFile)


def _diff(a,b,fields):
    return [k for k in fields if a.get(k)!=b.get(k)]


def _index(plan):
    trials = [c for c in plan if c.get("suite")=="R"]
    candidates = {c["path"] for c in trials if c["path"]!="RHome"}
    if len(candidates)!=1:
        raise ValueError("R needs one candidate path")
    pairs = {}
    for c in trials:
        token = "-"+c["path"]+"-"
        name = c["name"]
        if token not in name or Path(name).name!=name:
            raise ValueError(f"invalid R case name {name}")
        pair = pairs.setdefault(name.replace(token,"-",1),{})
        side = "home" if c["path"]=="RHome" else "candidate"
        if side in pair:
            raise ValueError(f"duplicate case {name}")
        pair[side] = c
    return pairs, candidates.pop()


def _signature(case):
    return tuple(case.get(k) for k in ("key","n","heading","source","wait","half","phase","reflected"))


def _protocol_diff(case,archive):
    original=archive.get(_signature(case))
    if original:
        return _diff(original,case,PAIR_FIELDS)
    if not archive or case["split"]!="full":
        return ["not_archived"]
    # Only identify the differing fields. Never borrow the nearest case's
    # historical score or limits to adjudicate this different start.
    diff=[_diff(c,case,PAIR_FIELDS) for c in archive.values() if c["key"]==case["key"]]
    return min(diff,key=len) if diff else ["not_archived"]


def _reference():
    try:
        cases=json.loads(json.dumps(replay.regression_cases("RHome","full")))
        source=Path(replay.__file__).resolve().parents[2]/"evidence/generated/diagonal-rear-receive/unseen-left.csv"
        with source.open(newline="") as f:
            extra={(int(r["wait"]),float(r["heading"]),r["warmup"]=="reflected",float(r["vx"])):r
                   for r in csv.DictReader(f) if r["experiment"]=="adaptive-holdout" and r["variant"]=="learned"}
        for c in cases:
            if c["r_group"]=="diagonal_extra32":
                old=extra[(c["wait"],c["heading"],c["reflected"],c["cmd"][0])]
                if (old["all_pass"]=="1")!=(c["historical"] and float(old["slip_mm"])<=10.):
                    raise ValueError("extra diagonal precision history disagrees with original table")
                c["extra_precision"]=old["all_pass"]=="1"
        return {_signature(c):c for c in cases}
    except FileNotFoundError:
        return {}


def _read(src, case):
    if not case:
        return dict(status="unplanned"),None
    path=src/(case["name"]+".npz")
    row=dict(name=case["name"],key=case["key"],path=case["path"])
    if not path.is_file():
        return dict(row,status="missing"),None
    try:
        with np.load(path,allow_pickle=False) as z:
            actual=json.loads(str(z["case"]))
            diff = _diff(case,actual,sorted((case.keys()|actual.keys())-{"boot"}))
            if "boot" in case and actual.get("boot")!=case["boot"]:
                diff.append("boot")
            if diff:
                return dict(row,status="mismatch",error=",".join(diff)),None
            rows,w=z["rows"],z["write"]
            history(z,actual,rows,w,z["ms"],str(z["fault"]))
            one,audit,solo,independent=solver_audit(z,actual,w)
            snap=np.r_[rows[0,1:56],z["mu"],z["stand"],z["arm0"]]
            if not np.isfinite(snap).all():
                raise ValueError("invalid initial state")
            row.update(status="ok",single_writer=one,audited=audit,solo=solo if audit else None,
                       independent=independent if audit else None,boot=bool(z["boot"]),
                       initial_sha256=sha256(snap.tobytes()).hexdigest(),
                       roll_deg=float(abs(rows[:,4]).max()),pitch_deg=float(abs(rows[:,5]).max()))
            row.update(replay._score(z))
            # The walking interval remains observable if the controller failed later.
            if case["key"]=="W" and len(rows)>case["n"] and "walk_pass" not in row:
                _forward_walk(z,case,rows,row)
            if case["key"]=="W" and row.get("walk_pass") is not None:
                row["walk_mirror_pass"]=bool(row["walk_pass"] and row["mirror_exact"]==row["mirror_checks"]==678)
            return {k:v.item() if isinstance(v,np.generic) else v for k,v in row.items()},snap
    except READ_ERRORS as exc:
        return dict(row,status="invalid",error=f"{type(exc).__name__} {exc}"),None


def _forward_walk(z,case,rows,row):
    """go2_forward_motor_audit starts at tick 48 (50 Hz) and ends at 726."""
    n=case["n"]
    if n!=1452 or "r_sole" not in z:
        return
    h=float(z["r_heading"])
    xy=rows[:n+1,1:3]-rows[0,1:3]
    axis=np.array([np.cos(h),np.sin(h)])
    cruise=(xy[n]-xy[96])@axis/((n-96)*.01)
    path=abs(xy@[-axis[1],axis[0]]).max()
    yaw=np.rad2deg(np.unwrap(np.deg2rad(rows[:1441:2,6]))-h)
    yaw-=360*np.round(yaw[0]/360)
    step=abs(np.diff(yaw[::24])).max()
    drift=abs(yaw[::24]-yaw[0]).max()
    center=abs(yaw[1:].reshape(30,24).mean(1)).max()
    knee=z["r_knee"][:1441].min()
    hits=(z["r_peak"][:1440]>1.).sum()
    swing=(z["r_sole"][1:1441].reshape(30,48,2).max(1).min(1)>.01).mean()
    row.update(cruise_m_s=cruise,walk_path_m=path,walk_net_deg=step,walk_mean_deg=center,
               walk_drift_deg=drift,walk_knee_m=knee,walk_swing=swing,
               walk_pass=bool(cruise>=.8 and path<=.1 and step<=.25 and drift<=1. and
                              center<=.5 and knee>=.15 and swing>=.4 and hits==0))


def _outcome(row, metric):
    if row["status"]!="ok":
        return None
    if metric in row:
        return row[metric]
    if not row["completed"]:
        return False
    return None


def _record(pair, home, candidate, metric, historical):
    a,b = _outcome(home,metric),_outcome(candidate,metric)
    if metric=="support_ok":
        b=pair.get("shared_shift_match") and b
    decision="unknown"
    if pair["comparable"] and a is not None and b is not None:
        decision = ("retained" if b else "lost") if a else ("gained" if b else "both_failed")
    return dict(home_pass=a,candidate_pass=b,historical=historical,decision=decision)


def _pair(src, pair_id, pair, archive):
    h,c=pair.get("home"),pair.get("candidate")
    case=h or c
    home,a=_read(src,h)
    trial,b=_read(src,c)
    diff = _diff(h,c,PAIR_FIELDS) if h and c else ["missing_plan_side"]
    if h and not h.get("r_home"):
        diff.append("RHome_route")
    original_diff=_protocol_diff(case,archive)
    same=None
    if a is not None and b is not None:
        same=bool(np.array_equal(a,b))
        if home["boot"]!=trial["boot"]:
            diff.append("boot")
    comparable=same is True and not diff
    key=case["key"]
    group=case.get("r_group","dev_"+key)
    summary=dict(pair=pair_id,key=key,group=group,home_status=home["status"],
                 candidate_status=trial["status"],same_start=same,comparable=comparable,
                 pair_diff=",".join(diff),archive_diff=",".join(original_diff),
                 archived_protocol=not original_diff,walk20=case.get("walk20",False))
    for k in ("wait","heading","half","source","phase","phase_bin","reflected","n"):
        summary[k]=case.get(k)
    if key in replay.DIAGONAL and original_diff:
        # A shifted warmup can retain the nominal limits in the development
        # plan. These limits belong to different release states. A slip or
        # yaw violation is still a failure, but a pass cannot be inferred.
        for row in (home,trial):
            if row.get("completed"):
                row["distance_pass"]=None
                for field,slip in (("pass","slip25"),("precision_pass","slip10")):
                    ok=row["stand_ok"] and row[slip] and row["cycle_net_deg"]<=.25
                    row[field]=None if ok else False
    if key in replay.SHIFTS and comparable:
        with np.load(src/(h["name"]+".npz")) as x,np.load(src/(c["name"]+".npz")) as y:
            summary["shared_shift_match"] = bool(np.array_equal(x["write"],y["write"])
                                                  and np.array_equal(x["rows"],y["rows"]))
    metric = "support_ok" if key in replay.SHIFTS else "brake_pass" if key in ("W","S") else "pass"
    historical=case.get("historical") if not original_diff else None
    summary.update(_record(summary,home,trial,metric,historical))
    observations=[summary]
    if case.get("walk20"):
        rec=_record(summary,home,trial,"walk_mirror_pass",True if not original_diff else None)
        summary.update({"walk_"+k:v for k,v in rec.items()})
        observations.append({**summary,**rec,"group":"walk20"})
    if key in replay.DIAGONAL:
        precision=(archive[_signature(case)].get("extra_precision",case.get("historical_precision"))
                   if not original_diff else None)
        rec=_record(summary,home,trial,"precision_pass",
                    precision)
        summary.update({"precision_"+k:v for k,v in rec.items()})
        if group in ("diagonal32","diagonal_extra32"):
            observations.append({**summary,**rec,"group":group.replace("diagonal","precision")})
    for side,row in (("home",home),("candidate",trial)):
        row.update(pair=pair_id,side=side,comparison_group=group,historical=historical,
                   recorded_protocol=not original_diff,comparable=comparable)
        for name in ("name","ticks","completed","fault","stand_ok","brake_drift_cm","slip_mm",
                     "mirror_max_rad","table_mirror_rad","walk_pass","precision_pass","error"):
            summary[side+"_"+name]=row.get(name)
    return summary,[home,trial],observations


def _aggregate(group, rows):
    decisions=Counter(x["decision"] for x in rows)
    result=dict(group=group,planned=len(rows),
                received=sum(all(x[k+"_status"]!="missing" and x[k+"_status"]!="unplanned"
                                 for k in ("home","candidate")) for x in rows),
                comparable=sum(x["comparable"] for x in rows),
                start_match=sum(x["same_start"] is True for x in rows),
                protocol_match=sum(x["archived_protocol"] for x in rows))
    for k in ("historical","home_pass","candidate_pass"):
        result[k]=sum(x[k] is True for x in rows)
        result[k+"_known"]=sum(x[k] is not None for x in rows)
    for k in ("retained","lost","gained","both_failed","unknown"):
        result[k]=decisions[k]
    result["archive_home_lost"]=sum(r["historical"] is True and r["home_pass"] is False for r in rows)
    result["archive_candidate_lost"]=sum(r["historical"] is True and r["candidate_pass"] is False for r in rows)
    return result


def _csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fields)
        if fields:
            w.writeheader()
            w.writerows(rows)


def _mirrors(src,cases):
    rows=[]
    for path in sorted({c["path"] for c in cases}):
        shifts={c["key"]:src/(c["name"]+".npz") for c in cases if c["path"]==path and c["key"] in ("PA","PD")}
        if not shifts:
            continue
        if len(shifts)<2 or not all(f.exists() for f in shifts.values()):
            rows.append(dict(path=path,status="missing"))
            continue
        try:
            result=replay.compare_planted_mirror(shifts["PA"],shifts["PD"])
            rows.append(dict(path=path,status="ok",**result))
        except READ_ERRORS as exc:
            rows.append(dict(path=path,status="invalid",error=str(exc)))
    return rows


def _markdown(plan,candidate,pairs,runs,summary,mirrors,archive_ready):
    counts=Counter(r["status"] for r in runs)
    problems=counts["invalid"]+counts["mismatch"]
    total=_aggregate("overall",pairs)
    shape=Counter(x["group"] for x in pairs)==EXPECTED and sum(x["walk20"] for x in pairs)==20
    nominal=shape and total["protocol_match"]==287
    title="정식 287쌍 조건표" if nominal else "부분 조건 또는 개발 연동 확인"
    lines=["# Go2 기존 동작 회귀", "",f"**{title}** · 후보 {candidate} · 조건표 `{plan.name}`",
           "",f"계획 {len(pairs)}쌍 중 양쪽 파일이 있는 조건은 {total['received']}쌍, "
           f"조건과 실측 시작 상태가 일치하는 조건은 {total['comparable']}쌍입니다. "
           f"실행 파일 {counts['missing']}건이 없고 계획에서 짝이 빠진 항목은 {counts['unplanned']}건입니다. "
           f"파일 손상이나 계획과의 불일치는 {problems}건입니다.",
           "",f"동일 출발에서 이번 RHome이 성공하고 후보까지 판정 가능한 {total['retained']+total['lost']}쌍 중 "
           f"후보가 {total['retained']}쌍을 유지했고 {total['lost']}쌍을 잃었습니다. "
           f"반대로 후보만 통과한 조건은 {total['gained']}쌍, 양쪽 미달은 {total['both_failed']}쌍, "
           f"비교 불가는 {total['unknown']}쌍입니다.",
           "",f"원자료의 시작·판정 조건과 일치하는 계획은 {total['protocol_match']}/{len(pairs)}쌍입니다. "
           "과거 성공이 현재 RHome에서 재현되지 않은 경우와 현재 두 제어기 사이의 회귀를 구분했습니다."]
    if not archive_ready:
        lines += ["","원자료 조건표가 없어 과거 성공 여부 대조는 미검증입니다."]
    if not nominal:
        lines += ["","정식 회귀 기준은 287쌍입니다. 이 표의 수치를 정식 회귀 성적으로 합산하지 않습니다."]
    lines += ["","## 판정별 결과","",
              "| 항목 | 계획 | 동일 출발 비교 | 과거 통과/판정 | RHome 통과/판정 | 후보 통과/판정 | 유지 | 상실 | 후보만 통과 | 비교 불가 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        label=LABEL.get(r["group"],r["group"].removeprefix("dev_"))
        def fraction(key):
            return f"{r[key]}/{r[key+'_known']}" if r[key+"_known"] else "—"
        lines.append(f"| {label} | {r['planned']} | {r['comparable']} | {fraction('historical')} | "
                     f"{fraction('home_pass')} | {fraction('candidate_pass')} | {r['retained']} | "
                     f"{r['lost']} | {r['gained']} | {r['unknown']} |")
    lines += ["","전진 순항 20건은 제동 보정군 140건 안의 10 ms 중간 출발입니다. "
              "대각 10 mm는 같은 25 mm 조건의 정밀 판정입니다. 이 세 보조 행은 총계에서 다시 세지 않습니다.",
              "전진 순항은 기존 보행 기준과 678회 거울 목표 일치를 함께 확인합니다. "
              "제동은 보행과 구분하고, 후진의 피드백 적용 뒤 거울 오차는 별도 기록합니다. "
              "피봇은 정지 명령 시점부터 최대 중심 이탈 1 cm 이내와 기존 Stand 복귀를 모두 요구합니다.",
              "고정발은 RHome의 접지·발 이탈 한도를 먼저 확인하고 두 실행의 관절 기록과 물리 궤적까지 같아야 유지로 셉니다. "
              "양쪽이 같은 고정발 정책을 공유하므로 새 CTS가 배운 변위 동작으로 세지 않습니다.",
              "원표 일치는 출발 조건과 임계값의 대조입니다. 과거 별도 실행기의 물리 궤적을 최근 RHome 재생으로 대체하지 않습니다."]
    lines += ["","## 방향별 대조","",
              "| 명령 | 계획 | 출발 일치 | 유지 | 상실 | 양쪽 미달 | 후보만 통과 | 비교 불가 | RHome / 후보 Stand 통과 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in replay.MODES:
        subset=[p for p in pairs if p["key"]==key]
        if not subset:
            continue
        s=_aggregate(key,subset)
        def stand(side):
            known=[p[side+"_stand_ok"] for p in subset if p[side+"_stand_ok"] is not None]
            return f"{sum(known)}/{len(known)}" if known else "—"
        lines.append(f"| {key} | {s['planned']} | {s['start_match']} | {s['retained']} | {s['lost']} | "
                     f"{s['both_failed']} | {s['gained']} | {s['unknown']} | {stand('home')} / {stand('candidate')} |")
    lines += ["","Stand 열은 완전한 제동 구간을 측정한 건만 표시합니다. 고장으로 끝난 실행은 주 판정의 미달에 포함했습니다.",
              "출발 일치는 0틱의 위치·자세·하중·속도·관절·발 관측과 준비 시 팔·Stand 명령, 실측 발 마찰을 비교합니다. "
              "고정발은 정지 유지가 목표이므로 Stand 열을 비웠습니다."]
    if any(r["archive_diff"] for r in pairs):
        diff=Counter(r["archive_diff"] for r in pairs if r["archive_diff"])
        lines += ["","원표와 다른 조건은 과거 성공 대조에서 제외했습니다. " +
                  ", ".join(f"`{k}` {v}건" for k,v in diff.items()),
                  "대각 보행의 두 정지 거리 대조는 원래 출발 상태에만 적용했습니다. 다른 출발에서는 "
                  "밀림·순회전·Stand의 미달을 기록하고 거리 조건을 확인할 수 없는 통과는 보류했습니다."]
    if total["historical_known"]:
        lines += ["",f"과거 통과 {total['historical']}건 중 이번 RHome에서 확인된 미달은 "
                  f"{total['archive_home_lost']}건, 후보에서 확인된 미달은 {total['archive_candidate_lost']}건입니다. "
                  "파일 누락과 미판정은 이 미달 수에 넣지 않았습니다."]
    aux = [r for r in summary if r["group"] in ("walk20","precision32","precision_extra32")]
    if aux:
        lines += ["","## 보조 판정에서 잃은 항목",""]
        for r in aux:
            lines.append(f"- {LABEL[r['group']]} 상실 {r['lost']}쌍, 비교 불가 {r['unknown']}쌍")
    if mirrors:
        lines += ["","## 좌우 고정발 대칭",""]
        for m in mirrors:
            if m.get("mirror_max_rad") is None:
                lines.append(f"- {m['path']} 좌우 비교 자료 미완료")
            else:
                lines.append(f"- {m['path']} 시작 일치 {'예' if m['same_start'] else '아니요'}, "
                             f"대칭 정지 {'예' if m['symmetric'] else '아니요'}, 거울 일치 {m['exact_ticks']}/450틱, "
                             f"최대 목표 오차 {m['mirror_max_rad']:.6g} rad, "
                             f"최대 횡변위 차이 {m['path_mirror_mm']:.4f} mm")
    lines += ["","## 검산 자료","",
              f"조건표 SHA-256 `{sha256(plan.read_bytes()).hexdigest()}`",
              "", "[조건별 비교](pairs.csv) · [제어기별 측정값](runs.csv) · [분모 및 판정 집계](summary.csv) · [거울 대조](mirror.csv)",
              "", "기동·솔버 감사의 자료 유무와 결과는 실행별 표에 별도로 기록했습니다. "
              "물리 통과만으로 기동부터의 무의존을 인정하지 않습니다."]
    return "\n".join(lines)+"\n"


def report(root,plan,out):
    root,plan,out=map(Path,(root,plan,out))
    src=root/"results" if (root/"results").is_dir() else root
    index,candidate=_index(json.loads(plan.read_text()))
    archive=_reference() if any(c.get("split")=="full" for p in index.values() for c in p.values()) else {}
    groups=defaultdict(list)
    pairs,runs=[],[]
    seen=set()
    for ident,group in index.items():
        case=group.get("home") or group["candidate"]
        signature=(case["split"],_signature(case))
        if signature in seen:
            raise ValueError(f"duplicate R physical condition {ident}")
        seen.add(signature)
        pair,both,observations=_pair(src,ident,group,archive)
        pairs.append(pair)
        runs.extend(both)
        for row in observations:
            groups[row["group"]].append(row)
    summary=[_aggregate(k,groups[k]) for k in sorted(groups,key=lambda k:
             list(LABEL).index(k) if k in LABEL else len(LABEL))]
    mirrors=_mirrors(src,[c for group in index.values() for c in group.values()])
    text=_markdown(plan,candidate,pairs,runs,summary,mirrors,bool(archive) or
                   not any(c.get("split")=="full" for p in index.values() for c in p.values()))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("runs",runs),("pairs",pairs),("summary",summary),("mirror",mirrors)):
        _csv(out/(name+".csv"),rows)
    (out/"report.md").write_text(text)
    return _aggregate("overall",pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(report(args.root,args.plan,args.out),ensure_ascii=False))
