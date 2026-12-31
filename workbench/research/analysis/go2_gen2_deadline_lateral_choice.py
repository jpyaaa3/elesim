"""Offline decision audit at lateral-turn lifts in the exposed 1206 panel only."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from .go2_gen2_deadline_failure_clock import leg_motion, longest
from .go2_gen2_deadline_reach_jump import STAND, STAND_FILE, geometry
from .go2_gen2_deadline_transfer_pairs import contents, read, require, source
from .go2_gen2_deadline_tripod_entry import baseline, check_archive

LEGS = ("FL", "FR", "RL", "RR")
FINISH = "af056e8933fa303be71daa79974747c1cd3f3e32da483b332de3e0a5cd68582a"


def margin(triangle, point):
    edges = np.roll(triangle, -1, axis=0)-triangle
    n = np.stack((-edges[:, 1], edges[:, 0]), axis=1)
    length = np.linalg.norm(n, axis=1)
    area = n[0]@(triangle[2]-triangle[0])
    require(np.isfinite(np.r_[triangle.ravel(),point]).all()
            and np.min(length) > .001 and abs(area) > 1.e-5, "invalid support triangle")
    return (np.sign(area)*np.sum(n*(point-triangle), axis=1)/length).min()


def choose(done, loads, points, span):
    """Reconstruct the actual pick. Compare against a no-transfer pressure calculation."""
    require(loads.shape == (4,) and points.shape == (4,2) and span.shape == (4,)
            and np.isfinite(np.r_[loads,span]).all() and (loads >= 0.).all()
            and len(set(done)) == len(done) and set(done) <= set(range(4)), "bad observations")
    available = [i for i in range(4) if i not in done and (np.delete(loads,i)>5.).all()]
    require(available, "no authorized placement")
    partner = 3-done[-1] if done else -1
    light = min(available, key=loads.__getitem__)
    first = partner if partner in available else light
    far = max(available, key=span.__getitem__)
    redirect = done and span[far] > .10 and span[far] > span[first]+.04
    pick = far if redirect else first
    reason = "거리" if redirect else "대각" if first == partner else "최소하중"
    # Preserve the pressure point of ALL four contacts. Dropping a contact
    # before forming it would always give a point inside the remaining hull.
    center = loads@points/loads.sum()
    margins = {i:margin(np.delete(points,i,axis=0),center) for i in available}
    best = max(available, key=margins.__getitem__)
    return pick, reason, margins[pick], best, margins[best]


def events(ref, z, case, row):
    f, x, phase, trace = (z[k] for k in ("robust_feedback","rows","robust_phase","trace"))
    y = z["robust_targets"]
    for t in np.flatnonzero((phase[:-1] == "walk") & (phase[1:] == "decel"))+1:
        cmd = leg_motion(f[t-1,:3])
        if cmd not in ("AQ","AE","DQ","DE"):
            continue
        require(not trace[t-1,0] and abs(trace[t-1,1]) >= case["lateral_limit"]
                and not any(case.get(n) for n in ("lateral_support","gen2_loaded_side",
                            "gen2_landing","guarded_landing")) and "landing_log" not in z,
                "unexpected brake routing")
        restart = np.flatnonzero(f[t:,:3].any(1))
        end = t+int(restart[0]) if restart.size else len(phase)
        position = np.flatnonzero(y[t:end,1])
        if not position.size:
            continue
        entry = t+int(position[0])
        physical = dict(rows=x,robust_feedback=f)
        targets = np.stack([geometry(ref,physical,entry,i)[0] for i in range(4)])
        done = []
        for k in range(entry,end):
            if not phase[k].startswith("place_") or phase[k-1] == phase[k]:
                continue
            p, loads = f[k,40:52].reshape(4,3)[:,:2], f[k,12:16]
            np.testing.assert_array_equal(loads,x[k,10:14])
            np.testing.assert_array_equal(p,x[k,44:56].reshape(4,3)[:,:2])
            span = np.linalg.norm(targets[:,:2]-p, axis=1)
            pick, why, m, best, other = choose(done,loads,p,span)
            require(phase[k] == "place_"+LEGS[pick], "did not reproduce logged lift")
            # Only this eligibility uses observed state. Future loads and roll
            # below are descriptive outcomes under the original action.
            lean = x[k,4]*(2*pick-1)
            if pick < 2 and lean > 0. and loads[pick] > loads[1-pick]:
                later = x[k+1:min(k+17,end)+1]
                require(len(later) == 17, "incomplete 170ms outcome")
                diag = 3-pick
                light = ((later[:,10+pick] <= 5.) & (later[:,10+diag] <= 5.))
                bad = row["first_violation"] or {}
                event = dict(t=t, cmd=cmd, tick=k, step=len(done)+1, leg=LEGS[pick],
                             cause=why, roll=x[k,4], load=loads[pick], opposite=loads[diag],
                             distance=span[pick]*1000., margin=m*1000., best=LEGS[best],
                             other=other*1000., alternative=span[best]*1000.,
                             next_load=later[0,10+diag], both=10*longest(light),
                             peak=np.abs(later[:,4]).max(),
                             prior=bad.get("tick",len(phase)+1)<=k,
                             final=t==row["stop"]["release"])
                yield event
            done.append(pick)


def report(base):
    summary, lines = [], []
    contents(base/"v2-focus831/go2_compound_finish.py",FINISH)
    with np.load(BytesIO(contents(STAND_FILE,STAND)), allow_pickle=False) as ref:
        for seed in (226101,226102):
            _, data = baseline(base,seed)
            for role in ("parent","off"):
                rows = []
                for scene, rec in sorted(data[role].items()):
                    job = rec["evidence"]["job"]
                    manifest = read(base/"v2-raw1206"/("jobs-"+job)/"optimized/manifest.json")
                    require(manifest["inputs"]["research"]["go2_compound_finish.py"]["sha256"]
                            == FINISH, "wrong placement source")
                    with source(base/"v2-raw1206",rec) as z:
                        case = check_archive(z,rec,role,seed)
                        for ev in events(ref,z,case,rec):
                            rows.append((scene,rec["passed"],ev))
                changed = [(s,ok,a) for s,ok,a in rows if a["margin"] < 0. < a["other"]]
                summary.append(f"|{seed}|{role}|{len(rows)}|{len(changed)}|"
                               f"{len({s for s,ok,a in changed if ok})}|"
                               f"{len({s for s,ok,a in changed if not ok and not a['prior']})}|"
                               f"{len({s for s,ok,a in changed if a['prior']})}|")
                for scene,ok,a in rows:
                    status = "통과" if ok else "이미 미달" if a["prior"] else "이후 미달"
                    stage = "끝" if a["final"] else "중간"
                    lines.append(f"|{seed}|{role}|{scene[:8]}|{stage} {a['cmd']}|{status}|"
                                 f"{10*(a['tick']-a['t'])}|{a['step']}|{a['leg']} {a['cause']}|"
                                 f"{a['roll']:+.2f}|{a['load']:.1f}|{a['opposite']:.1f} → {a['next_load']:.1f}|"
                                 f"{a['distance']:.1f}|{a['margin']:+.1f}|{a['best']} {a['other']:+.1f}|"
                                 f"{a['alternative']:.1f}|{a['both']}|{a['peak']:.2f}|")
    return "\n".join([
        "# 횡이동과 선회 후 어떤 발을 먼저 옮겼는가", "",
        "1206 공개 16장면에서 두 시드와 추가 학습 보정 끔을 따로 분석했다. 기운 쪽 앞발이 반대 앞발보다 무거운데 "
        "그 발을 옮기기 시작한 순간을 모두 집계했다. 완료한 발과 실제 다음 발의 선택 순서를 재구성했다. "
        "아래 대안은 명령하지 않았다.", "",
        "관측한 네 발 하중으로 압력 중심을 구하고, 각 후보를 빼고 남은 세 발의 삼각형까지 가장 가까운 변의 부호 있는 "
        "거리를 계산했다. 음수는 지금의 압력 중심을 그대로 유지할 수 없다는 뜻이다. 가속도와 마찰, 토크, 경사와 "
        "착지 가능성을 고려한 동역학 판정은 아니다. 이미 옮긴 발은 제외하고 남은 세 발이 각각 5N을 넘는 후보만 본다. "
        "원래 여유가 음수이고 다른 후보의 여유가 양수인 경우를 대안 있음으로 셌다. 한 정지에서 이후 발 선택은 원본에만 유효하다.", "",
        "|시드|추가 학습 보정|해당 선택 수|대안 있음|기존 성공 장면|첫 미달 전 장면|이미 미달 장면|",
        "|---|---|---|---|---|---|---|",*summary,"",
        "끝과 중간은 정지 종류다. 시각은 정지 요청 이후 ms, 거리는 몸통이 아닌 발의 목표까지 수평 거리다. "
        "대각 발은 선택 당시와 10ms 후 수직력이다. 마지막 두 열은 원본의 이후 170ms 동안 두 대각 발이 모두 5N 이하인 "
        "최장 연속시간과 롤 절댓값의 최댓값이다. 170ms는 사후 관측 구간이다.", "",
        "|시드|역할|장면|직전|종합|ms|순번|선택|롤 °|앞발 N|대각 발 N|거리 mm|여유 mm|최대 여유 mm|그 발 거리 mm|동시 ms|롤 최대 °|",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",*lines,""])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    print(report(parser.parse_args().base.resolve()),end="")
