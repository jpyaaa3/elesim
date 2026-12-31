"""Read-only 1173 cohort audit of the front-edge observation on 1206."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import go2_gen2_deadline_failure_clock as timeline
from . import go2_gen2_deadline_failure_report as report
from .go2_gen2_deadline_rear import center, geometry
from .go2_gen2_deadline_transfer_pairs import read, source, require


PINS = "cf0a32ba8f271fa470947744e6c9fb91ff822b9214234d7f51a4ec74cfcee10c"


def release(rec):
    elapsed = rec["stop_age_ticks"]
    if (rec["mode"] != "H" or rec["last_request"] not in ("WQ","WE") or elapsed is None
            or elapsed < 24 or report.cause(rec) not in ("통과","정지 중 기울기")):
        return None
    start = rec["first"].get("tick",rec["steps"])-elapsed
    require(rec["stops"][-1]["start"] == start and rec["stops"][-1]["after_ticks"] == 24
            and rec["stops"][-1]["command"] == rec["last_request"], "mismatched stop")
    return start


def distances(rows, com, k, terrain):
    feet = rows[:,44:56].reshape(-1,4,3)
    loads = rows[:,10:14]
    if min(loads[k,:2]) <= 5.:
        return None
    # A horizontal signed distance remains meaningful on a slope. Do not
    # turn the absolute world z coordinate into a pendulum length there.
    edge = feet[k,1,:2]-feet[k,0,:2]
    length = np.linalg.norm(edge)
    require(length > .001, "degenerate front edge")
    normal = edge[::-1]*[1.,-1.]/length
    require(np.min((feet[k,2:,:2]-feet[k,0,:2])@normal) > 0., "inverted footprint")
    static = 1000.*(com[k,:2]-feet[k,0,:2])@normal
    projection = {}
    if not terrain:
        for lag in (1,3,5):
            x,y = geometry(com[k-lag:k+1],feet[k-lag:k+1],loads[k-lag:k+1],lag)
            require(abs(x[-1]-static)<1.e-8 and np.isfinite(y[-1]), "invalid projection")
            projection[str(10*lag)] = float(y[-1])
    return dict(static=float(static), projection=projection)


def world_rows(z, terrain):
    raw = z["rows"]
    if not terrain:
        return raw
    # Terrain audit subtracts one body-local height from all five world z
    # readings. The held link trace stays in the original world coordinates.
    world = z["terrain_world"]
    require(world.shape == (len(raw),5,3) and np.isfinite(world).all(), "world positions")
    logged = np.concatenate((raw[:,None,1:4],raw[:,44:56].reshape(-1,4,3)),axis=1)
    require(np.array_equal(logged[:,:,:2],world[:,:,:2]), "terrain xy mismatch")
    offsets = world[:,:,2] - logged[:,:,2]
    np.testing.assert_allclose(offsets-offsets[:,:1],0.,rtol=0.,atol=1.e-6)
    result = raw.copy()
    result[:,1:4] = world[:,0]
    result[:,44:56] = world[:,1:].reshape(-1,12)
    return result


def collect(base,pins):
    ids = read(pins,PINS)
    records = {}
    for name,pin in ids.items():
        panel = read(base/name,pin)
        require(panel["public"] and not panel["promote"] and not panel["sealed"], name)
        for scene,row in panel["records"]["parent"].items():
            key = row["evidence"]["hash"]
            require(row["scene"] == scene and row["updates"] == 10 and key not in records, scene)
            with source(base.parent/"go2-gen2-v2-field413",row) as z:
                rec = timeline.clock(row,z)
                start = release(rec)
                data = dict(clock=rec,release=start,edge=None,final=row["stop"]["release"])
                if start is not None:
                    raw = world_rows(z, rec["terrain"] is not None)
                    require((z["robust_phase"][start:start+24] == "decel").all(), "different ramp")
                    data["edge"] = distances(raw,center(z,raw),start+24,rec["terrain"] is not None)
                records[key] = data
    require(len(records) == 192, "missing public controls")
    return dict(public=True, sealed=False, promote=False, pins=PINS, records=records)


def describe(records, terrain):
    valid = [r for r in records if r is not None]
    if not valid:
        return f"{len(records)}/0 · —"
    values = [r["static"] if terrain else r["projection"]["30"] for r in valid]
    return f"{len(records)}/{len(valid)} · {median(values):+.1f} · {sum(v < 0 for v in values)}"


def table(base, result):
    data = read(result)
    require(data["public"] and not data["sealed"] and not data["promote"]
            and data["pins"] == PINS and len(data["records"])==192,"changed cohort")
    groups = defaultdict(lambda:[[],[]])
    changes = count = 0
    matched = []
    for lo,hi in report.evidence(base):
        for r in (lo,hi):
            item = data["records"][r["original"]]
            require(item["clock"] == {k:v for k,v in r.items() if k not in ("seed","group")}
                    and item["release"] == release(r), "changed phase or failure")
            if item["release"] is None:
                continue
            edge = item["edge"]
            terrain = r["group"] == "terrain"
            if edge is not None:
                require(set(edge["projection"]) == (set() if terrain else {"10","30","50"}),
                        "terrain mismatch")
                if not terrain:
                    count += 1
                    changes += len({x<0 for x in edge["projection"].values()}) > 1
            when = "최종" if item["release"] == item["final"] else "중간"
            groups[r["payload"],r["group"],when,r["last_request"]][int(not r["ok"])].append(edge)
    lines = ["# 감싸기 상태 전진 선회 정지의 앞발 지지선", "",
             "1173 공개 v10 192건에서 최초 위반 또는 종료 직전의 마지막 정지만 썼다. "
             "감싸기 상태에서 전진 선회하다가 감속 240ms를 채운 전체 성공과 정지 기울기 최초 미달을 비교했다. "
             "각 칸은 대상 수/두 앞발 지지 수 · 거리 중앙값 mm · 음수 건수다. 양쪽 하중이 각각 5N을 넘은 경우만 거리를 계산했다.",
             "", "평지는 직전 30ms 속도와 질량중심 높이를 반영한 역진자 근사, 지형은 속도를 넣지 않은 "
             "정적 수평 거리다. 음수면 점이 두 앞발을 잇는 선보다 앞에 있다. "
             "같은 시드와 장면을 반복한 기록이므로 독립 환경 수로 해석하지 않는다.", "",
             "|감싸기 kg|시험군|정지|마지막 명령|전체 성공|정지 기울기 미달|", "|---|---|---|---|---|---|"]
    for (mass,group,when,key),(ok,bad) in sorted(groups.items()):
        terrain = group == "terrain"
        label = {"m2":"팔·하중", "impact":"외력", "terrain":"지형"}[group]
        lines.append(f"|{mass}|{label}|{when}|{key}|{describe(ok,terrain)}|{describe(bad,terrain)}|")
        if not terrain and any(ok) and any(bad):
            matched.append((mass,group,key))
    lines += ["",f"평지에서 양쪽 모두 거리 표본이 있는 층은 {len(matched)}개다. "
              f"속도 계산 구간을 10·30·50ms로 달리했을 때 부호가 달라지는 평지 표본은 {changes}/{count}건이다. "
              "지지선 하나와의 거리로 네 발의 안정성, 원인 또는 성공을 판정하지 않는다.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("result",type=Path)
    cli.add_argument("--collect",type=Path)
    args = cli.parse_args()
    if args.collect:
        raw = json.dumps(collect(args.base.resolve(),args.collect),sort_keys=True,allow_nan=False).encode()
        with args.result.open("xb") as stream:
            stream.write(raw)
        print(sha256(raw).hexdigest(),args.result)
    else:
        print(table(args.base,args.result),end="")
