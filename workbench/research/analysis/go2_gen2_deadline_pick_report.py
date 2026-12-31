"""Replay public 1232 lateral foot choices and the paired 1206 v10 verdicts."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_pick_pairs as pairs
from . import go2_gen2_deadline_receive_gates as gates
from . import go2_gen2_deadline_rehost_report as original
from .go2_gen2_deadline_clip_clock import FEET
from .go2_gen2_deadline_compress_report import pair
from .go2_gen2_deadline_failure_clock import leg_motion, longest
from .go2_gen2_deadline_lead_report import summarize
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source
from .go2_gen2_deadline_tripod_entry import RADIUS, check_model
from .go2_gen2_slip import bottom_motion


def loaded_motion(z, x, start, end):
    """Estimate tangential travel at the bottom of each rolling spherical toe."""
    links = z["links"].tolist()
    indices = [links.index(leg+"_foot") for leg in FEET]
    ticks = z["held_ticks"]
    a = np.searchsorted(ticks, start)
    window = slice(a, a+end-start+1)
    require(np.array_equal(ticks[window], np.arange(start, end+1)), "wrong foot clock")
    raw = z["held_samples"][window, 14:].astype(float)
    size = len(raw)
    xyz, q = np.split(raw, [3*len(links)], axis=1)
    pos = xyz.reshape(size, -1, 3)[:, indices]
    rot = q.reshape(size, -1, 4)[:, indices]
    delta = bottom_motion(pos[None], rot[None], [-.002, 0., 0.], RADIUS)[0]
    # A toe just leaving or meeting the ground is not loaded for a full interval.
    high = x[start:end+1, 10:14] > 5.
    travel = np.linalg.norm(delta, axis=2) * (high[:-1] & high[1:])
    return float(travel.sum(axis=0).max()*1000.)


def reaction(z, x, k, end, leg):
    """Compare the same original diagonal in both runs after the first changed write."""
    require(leg in (0, 1) and 0 <= k < end < len(x), "missing post-write reaction")
    later = x[k+1:end+1]
    diagonal = later[:, 10+3-leg]
    high = diagonal > 5.
    drops = int(np.count_nonzero(np.diff(np.r_[x[k, 10+3-leg] > 5., high].astype(int)) < 0))
    return dict(next_n=float(diagonal[0]), low_ms=10*longest(~high), drops=drops,
                both_ms=10*longest((later[:, 10+leg] <= 5.) & ~high),
                wx=float(later[0, 17]), peak_wx=float(abs(later[:, 17]).max()),
                roll=float(abs(later[:, 4]).max()), travel=loaded_motion(z, x, k, end))


def prior_failure(row):
    # rows[j] is observed before the first changed command at j.
    j = row["writer"]["first"]
    event = row["original"]["first_violation"]
    earlier = j is not None and event is not None and event["tick"] <= j
    if earlier:
        require(not row["pulse"]["passed"] and row["pulse"]["first_violation"] == event,
                "earlier failure cannot be repaired")
    return earlier


def observed(a, b, old, new, seed, row):
    x, y = gates.replay(a, old, seed), gates.replay(b, new, seed)
    stops = gates.stops(x, y, old, new)
    result = dict(row, stops=stops, early=prior_failure(row), response=None,
                  peak_deg=(old["stop"]["tilt"], new["stop"]["tilt"]),
                  excess_ticks=(old["stop"]["excess_ticks"], new["stop"]["excess_ticks"]))
    j = row["writer"]["first"]
    if j is None:
        require(row["original"] == row["pulse"] and np.array_equal(x, y)
                and all(s.before == s.after for s in stops), "changed unedited outcome")
    if not row["picks"]:
        require(j is None, "unexplained change")
        return result
    # Only the first pick was made on an identical state. Later decisions
    # are counted, but the original path is no longer their counterfactual.
    first = row["picks"][0]
    t, k, leg = first["release"], first["tick"], first["original_leg"]
    stop, = (s for s in row["stops"] if s["release"] == t)
    require(0 < t <= k == row["writer"]["trigger"] and k+1 < min(len(x), len(y))
            and np.array_equal(x[k], y[k]) and (j is None or k <= j < min(len(x), len(y))-1
            and np.array_equal(x[:j+1], y[:j+1])), "wrong first choice clock")
    command = leg_motion(a["robust_feedback"][t-1, :3])
    require(command in ("AQ", "AE", "DQ", "DE"), "not a lateral turn")
    diagonal = 10+3-leg
    result.update(command=command, phase="중간" if stop["restart"] is not None else "최종",
                  initial_n=x[k, 10+leg], diagonal_n=x[k, diagonal],
                  after_pick_n=(x[k+1, diagonal], y[k+1, diagonal]),
                  before_write_n=None if j is None else x[j, diagonal])
    if j is not None:
        end = min(j+17, len(x)-1, len(y)-1, stop["restart"] or len(x)-1)
        if j < end:
            result["response"] = (10*(end-j), reaction(a, x, j, end, leg),
                                  reaction(b, y, j, end, leg))
    return result


def checked(base, suffix, controls, jobs, stage, inputs):
    number = "1232"+suffix
    name = "v2-control"+number
    job = jobs[number]
    seed, study = job["spec"]["seed"], job["spec"]["study"]
    queue = base/"v2-deadline968"/name
    result = read(queue/"result.json")
    require(result["state"] == "verified" and result["code"] == 0
            and sha256(contents(queue/"job.json")).hexdigest() == result["request"]
            and read(queue/"job.json")["priority"] == job["priority"], "different admission")
    original.engine(base, number, job, False)
    launcher = contents(base/name/"run.sh").decode().splitlines()
    require(f"export GO2_REHOST_INPUTS={inputs}" in launcher
            and f'test "$(sha256sum stage.sha256 | cut -c1-64)" = {stage}' in launcher,
            "different launch pins")
    scores, missing, _ = pairs.provenance(base, number, seed, job, study=study)
    prior, baseline = controls
    contents(base/job["reference"]/"scores.json", job["reference_scores"])
    path = base/"v2-review1232"/(name+".json")
    raw = read(path)
    require(not missing and len(scores) == 16 and scores.keys() == baseline["parent"].keys()
            and raw["name"] == name and raw["reference"] == job["reference"]
            and raw["review"] == result["review"] and raw["reference_review"] == prior
            and raw["seed"] == seed and raw["study"] == study and raw["public"] is True
            and raw["promote"] is False, "unverified pick study")
    a, b = base/"v2-raw1206", base/"v2-raw1232"
    rows, samples = {}, {}
    for scene, older in baseline["parent"].items():
        newer = scores[scene]
        require(newer["evidence"]["code"] == job["code"], "different worker")
        row = pairs.compare(a, b, older, newer, seed, (study, set(scores)))
        rows[scene] = row
        with source(a, older) as left, source(b, newer) as right:
            samples[scene] = observed(left, right, older, newer, seed, row)
    changed = sum(r["writer"]["first"] is not None for r in rows.values())
    require(len(raw["rows"]) == 16 and {r["scene"]:r for r in raw["rows"]} == rows
            and contents(path.with_suffix(".log")).decode().split() ==
            [name, sha256(contents(path)).hexdigest(), str(changed)], "server audit mismatch")
    return rows, samples


def choice_lines(seed, row):
    first = row["picks"][0]
    t, k = first["release"], first["tick"]
    leg, alt = first["original_leg"], first["replacement_leg"]
    j = row["writer"]["first"]
    event = row["original"]["first_violation"]
    status = "출력 동일" if j is None else "이미 미달" if row["early"] else "기존 통과" if not event else "미달 전"
    label = f"|{seed}|{row['arm']} {row['key']} / {row['phase']} {row['command']}|"
    failure = f"{event['reason']} {(event['tick']-t)*10:+d}" if event else "–"
    load = "–" if j is None else f"{row['before_write_n']:.1f}"
    choice = (f"{label}{len(row['picks'])}|{first['done']+1}|{FEET[leg]} → {FEET[alt]}|"
              f"{(k-t)*10}|{'–' if j is None else (j-t)*10}|{failure}|{status}|"
              f"{pair(1000*first['old_margin_m'],1000*first['new_margin_m'],'+.2f')}|"
              f"{row['initial_n']:.1f}|{FEET[3-leg]} {row['diagonal_n']:.1f}|"
              f"{pair(*row['after_pick_n'],'.1f')}|{load}|")
    if row["response"] is None:
        return choice, None
    duration, old, new = row["response"]
    def values(key, fmt=""):
        return pair(old[key], new[key], fmt)
    physics = (f"{label}{duration}|{values('wx','+.3f')}|{values('peak_wx','.3f')}|"
               f"{values('roll','.3f')}|{values('next_n','.2f')}|{values('drops')}|"
               f"{values('low_ms')}|{values('both_ms')}|{values('travel','.3f')}|")
    return choice, physics


def distance_line(label, stop):
    before, after = stop.before, stop.after
    def length(field):
        if not stop.comparable:
            return "–"
        return pair(1000*getattr(before, field), 1000*getattr(after, field), ".3f")
    flag = "비교 불가" if not stop.comparable else (
        "증가" if stop.longer else "유지" if before.distance == after.distance else "감소")
    return (f"|{label}{stop.phase}|{flag}|{length('distance')}|{length('peak')}|"
            f"{min(before.ticks,after.ticks)}|{gates.delta(0.,stop.common_delta)}|"
            f"{gates.delta(0.,stop.common_peak_delta)}|")


def report(base, stage, inputs, suffixes):
    require(suffixes and set(suffixes) <= set(pairs.SUFFIXES)
            and len(set(suffixes)) == len(suffixes), "invalid 1232 selection")
    contents(base/"v2-frozen1232/stage.sha256", stage)
    jobs, _, _ = pairs.frozen_jobs(base, inputs)
    check_model()
    totals, changes, choices, responses, safety, angles, hold, travel = ([] for _ in range(8))
    for suffix in sorted(suffixes):
        seed = 226100+int(suffix[0])
        _, samples = checked(base, suffix, original.baseline(base, seed), jobs, stage, inputs)
        rows = sorted(samples.values(), key=lambda r: (r["arm"], r["key"], r["scene"]))
        written = sum(r["writer"]["first"] is not None for r in rows)
        picked = sum(bool(r["picks"]) for r in rows)
        early = sum(r["early"] for r in rows)
        for key, title in (("original", "v10"), ("pulse", "발 변경")):
            counts = "–|–|–|–|" if key == "original" else f"{picked}|{written}|{early}|{len(rows)-written}|"
            totals.append(summarize(rows, seed, key, title)
                          +f"{sum(r[key]['precise_stand'] for r in rows)}|"+counts)
        changes.append(gates.summary(f"{seed}|발 변경|", rows))
        for row in rows:
            if row["picks"]:
                action, response = choice_lines(seed, row)
                choices.append(action)
                if response:
                    responses.append(response)
            line, angle = gates.scene_lines(f"{seed}|발 변경|", row)
            safety.append(line)
            if row["picks"] or (row["original"]["first_violation"] or {}).get("reason") == "tilt":
                angles.append(angle)
            if row["picks"]:
                label = f"{seed}|{row['arm']} {row['key']} {row['scene'][:8]}|"
                for stop in row["stops"]:
                    hold.append(gates.stop_lines(label, stop)[0])
                    travel.append(distance_line(label, stop))
    return "\n".join([
        "# 1232 · 횡선회 제동 중 다음 발 선택", "",
        f"GPU1 공개 대조 {len(suffixes)}/2묶음. 시드별로 같은 16장면을 1206 v10과 비교했다. "
        "G는 그리퍼 500g, H는 감싸기 1kg이다. 원본 → 변경 순이다. 새 학습이나 승급은 없다.", "",
        "|시드|설정|종합|회복|상실|보호 종료|신규 보호|균형|기능 기립|명령|기울기 초과 중앙값 °|최종 정밀 기립|선택 변경|모터 변경|이미 미달|출력 동일|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|", *totals, "",
        "회복과 상실은 종합 판정이 바뀐 장면 수다. 출력 동일은 모든 모터 명령과 물리 궤적, 판정을 대조했다. "
        "첫 출력 차이와 같은 틱에 관측된 위반까지 이미 미달로 집계했다. 그 실패는 이후 제어로 복구할 수 없다.", "",
        "## 개선과 퇴보", "",
        "|시드|설정|회복|상실|고정 수|원본 중앙값 °|변경 중앙값 °|10% 감소|개선 요건|거리 증가 / 완전 관측|거리 미비교|정밀 상실|퇴보·확인 장면|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|", *changes, "",
        "원본에서 첫 미달이 기울기인 집단을 고정했다. 통과는 0, 다른 사유로 바뀐 미달은 비교 불가다. "
        "기존 개선 요건은 순복구 또는 최초 초과량 중앙값 10% 감소다. 거리와 정밀 상실은 모터가 바뀐 장면의 "
        "중간·최종 정지별로 집계했다. 정밀은 별도 진단이다. 신규 보호, 성공 상실, 안전 악화 또는 정지 거리 증가는 "
        "확대 중단 사유다. 조기 종료로 관측하지 못한 거리는 개선으로 세지 않았다.", "",
        "## 첫 선택과 첫 모터 차이", "",
        "시작 키와 해당 정지 직전 명령을 함께 적었다. 선택·출력·첫 미달 시각은 정지 요청 기준 ms다. "
        "원본과 같은 상태에서 바뀐 첫 선택만 비교했다. 여유는 기존 압력 중심과 나머지 세 발 지지 경계의 부호 거리다. "
        "첫 출력 전의 대각 발 하중이 이미 5N 이하면 그 지지 이탈은 변경한 명령보다 먼저 일어났다.", "",
        "|시드|시작 / 직전|선택 수|순번|발|선택 ms|출력 ms|원본 첫 미달 ms|개입 시점|여유 mm|기존 발 N|기존 대각 발 N|선택 10ms 뒤 대각 N|첫 출력 전 대각 N|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|", *choices, "",
        "첫 모터 차이 10ms 뒤부터 최대 170ms까지 두 기록에 공통인 정지 구간이다. 각속도는 몸통 x축이다. "
        "대각 발은 두 실행 모두 원래 선택의 대각 발이다. 지지 이탈은 5N 초과에서 이하로 바뀐 횟수이며, "
        "저하중은 해당 발과 기존 대각 발쌍 각각의 최장 연속 시간이다. 발끌림은 양 끝에서 모두 5N 초과인 "
        "구간에 구형 발의 회전을 반영한 밑면 수평 이동 추정치를 발별로 누적한 뒤 가장 큰 값을 표시했다.", "",
        "|시드|시작 / 직전|공통 ms|첫 각속도 rad/s|최대 절댓값 rad/s|최대 롤 절댓값 °|첫 대각 N|지지 이탈|대각 저하중 ms|동시 저하중 ms|발끌림 mm|",
        "|---|---|---|---|---|---|---|---|---|---|---|", *responses, "",
        "## 변경 장면의 정지와 재출발", "",
        "중간 220틱과 최종 300틱에서 기능·정밀 기립과 끝까지 유지한 틱 수를 대조했다. 재출발은 요청부터 첫 새 CTS까지다.", "",
        "|시드|장면|정지|관측 틱|기능|정밀|재출발 ms|", "|---|---|---|---|---|---|---|", *hold, "",
        "정지 거리는 요청 지점 대비 XY 순변위다. 완주한 두 정지만 반올림 전에 비교했다. "
        "공통 차이는 중단 여부와 관계없이 같은 관측 시점까지 변경에서 원본을 뺐다. –는 미관측 또는 해당 없음이다.", "",
        "|시드|장면|정지|거리|순변위 mm|최대 이탈 mm|공통 틱|공통 변위 차이 mm|공통 최대 차이 mm|",
        "|---|---|---|---|---|---|---|---|---|", *travel, "",
        "## 전체 장면 검산", "",
        "보호 종료 괄호는 시행 시작부터 기록한 틱 수다. 보호 종료 이후의 전도 여부는 알 수 없다.", "",
        "|시드|설정|장면|모터|종합|균형|기능 기립|명령|보호 종료|퇴보·확인 항목|",
        "|---|---|---|---|---|---|---|---|---|---|", *safety, "",
        "아래는 선택이 달라졌거나 원본의 첫 미달이 기울기인 장면이다. 최대각은 전 구간 롤·피치의 최대 절댓값이다.", "",
        "|시드|설정|장면|원본 최초 초과 ° 또는 사유|변경 최초 초과 ° 또는 사유|최대각 °|초과 틱|",
        "|---|---|---|---|---|---|---|", *angles, ""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--stage", required=True)
    cli.add_argument("--inputs", required=True)
    cli.add_argument("--suffix", choices=pairs.SUFFIXES, action="append")
    args = cli.parse_args()
    print(report(args.base.resolve(), args.stage, args.inputs, args.suffix or pairs.SUFFIXES), end="")
