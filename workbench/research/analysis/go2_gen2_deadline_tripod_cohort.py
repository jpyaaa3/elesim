"""Public flat-floor foreturns with a measured 240 ms stop, using the 1214 rule."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_tripod_entry as entry
from .go2_gen2_deadline_clip_clock import motor
from .go2_gen2_deadline_transfer_pairs import read, require, contents


def trailing_start(mask):
    """First 10 ms sample of an uninterrupted suffix, or no such suffix."""
    require(mask.shape == (24,) and mask.dtype == np.bool_, "invalid 240 ms mask")
    if not mask[-1]:
        return None
    return 10*(1+int(np.flatnonzero(~np.r_[False,mask])[-1]))


def history(z, t):
    """Use each post-write posture and the corresponding pre-write CTS base goal."""
    x,y = z["rows"],z["robust_targets"]
    frames = x[t+1:t+25]
    roll,pitch = np.deg2rad(frames[:,4:6]).T
    up = np.stack((-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)),axis=1)
    measured = entry.feet(frames[:,20:32].reshape(-1,3,4).transpose(0,2,1))
    height = frames[:,3,None]+np.einsum("tj,tij->ti",up,measured)
    require(np.max(abs(height-frames[:,46:56:3])) < 1.e-6, "different leg geometry")
    q = y[t:t+24,26:38].reshape(-1,3,4).transpose(0,2,1)
    bounds = np.stack([entry.lowest(row[3],axis,goal)[0][2:] for row,axis,goal in
                       zip(frames,up,q,strict=True)])
    return dict(clear=trailing_start((bounds>0).all(1)),
                light=trailing_start((frames[:,12:14]<=5).all(1)),
                bounds=bounds)


def archive(base, evidence):
    name = evidence["name"]+".npz"
    job = evidence["job"]
    require(Path(job).name == job and Path(name).name == name, "wrong trial path")
    paths = [base/folder/("jobs-"+job)/"optimized/work/trials" for folder in ("v2-match1215","v2-tripod1217")]
    def only(path):
        p, = [root/path for root in paths if (root/path).is_file()]
        return p
    receipt = read(only("receipt.json"),evidence["receipt"])
    require(receipt["accepted"] and receipt["files"][name]==evidence["hash"], "wrong receipt")
    return np.load(BytesIO(contents(only(Path("results")/name), evidence["hash"])),allow_pickle=False)


def collect(base, extra=None):
    match = entry.match
    entries = read(base/"v2-edge1214world/edge.json",match.PIN)["records"]
    submitted = set()
    for name,pin in read(base/"v2-causes1173/pins.json",match.cohort.PINS).items():
        panel = read(base/name,pin)
        require(panel["public"] and not panel["sealed"] and not panel["promote"], name)
        for scene,row in panel["records"]["parent"].items():
            ev = row["evidence"]
            item = entries[ev["hash"]]
            clock = item["clock"]
            start = match.cohort.release(clock)
            require(ev["hash"] not in submitted and start == item["release"] and
                    row["scene"] == scene and row["updates"] == 10, "duplicate or changed source")
            submitted.add(ev["hash"])
            if start is None or clock["terrain"] is not None:
                continue
            seed = panel["seed"]
            with archive(base,ev) as z:
                require(clock == match.cohort.timeline.clock(row,z), "different stop clock")
                entry.check_archive(z,row,"parent",seed)
                motor(z)
                r = entry.inspect(z,start)
                h = history(z,start)
                np.testing.assert_allclose(1000*h["bounds"][-1],r["lower"],atol=1.e-8,rtol=0.)
                failure = None if row["passed"] else clock["first"]["tick"]-start
                require(r["last_ms"] >= 250 and (failure is None or failure > 25),
                        "two-sample check is censored")
                yield dict(seed=seed,scene=scene,command=clock["last_request"],
                           kg=clock["payload"],ok=row["passed"],first=r["first"],double=r["double"],
                           failure=failure,
                           light=h["light"],clear=h["clear"],selected=start==item["final"],
                           extra=None if extra is None else extra(z, start))
    require(len(submitted)==192, "missing source")


def report(base):
    entry.check_model()
    rows = list(collect(base))
    require(len(rows)==26 and len({r["scene"] for r in rows})==15, "different 1214 population")
    lines = ["# 평지에서 전진 선회 후 감속한 감싸기 15장면 26회", "",
             "1214가 공개 192회에서 고른 감싸기 전진 선회 중 평지 자료다. "
             "전체 통과 또는 최초 미달이 정지 기울기인 경우만 포함한다. "
             "무작위 성공률을 추정하거나 다음 정책을 판정할 표본이 아니다. "
             "앞선 같은 장면 여섯 건을 포함하며 다른 집계와 합산하지 않는다.", "",
             "세 발 지지 두 틱은 사후 관찰이다. 위치 제어는 한 틱만으로도 진입한다. "
             "관측 종료까지 미진입과 최초 미달 전까지 미진입을 구분한다.", "",
             "|하중 kg|결과|수|240ms 위치 진입|240·250ms 세 발 지지|관측 종료까지 미진입|최초 미달 전 미진입|240ms 양 뒷발 목표 하한 양수|",
             "|---|---|---|---|---|---|---|---|"]
    for mass in (1.,1.5):
        for ok in (True,False):
            group = [r for r in rows if r["kg"]==mass and r["ok"]==ok]
            late = "–" if ok else sum(v["first"] is None or 24+v["first"] >= v["failure"]
                                      for v in group)
            lines.append(f"|{mass}|{'통과' if ok else '미달'}|{len(group)}|"
                         f"{sum(v['first']==0 for v in group)}|{sum(v['double']==0 for v in group)}|"
                         f"{sum(v['first'] is None for v in group)}|{late}|{sum(v['clear'] is not None for v in group)}|")
    lines += ["", "## 정지 요청 후 물리시간 ms", "",
              "저하중 시작은 양 뒷발 모두 5N 이하인 채로 240ms까지 이어진 구간의 첫 표본이다. "
              "양수 시작은 양 뒷발의 목표 높이 하한이 모두 양수인 채 이어진 구간의 첫 표본이다. "
              "각 틱에서 직전 CTS 목표와 현재 자세로 계산했으며 관절별 ±0.04rad 외 한계는 무시했다. "
              "실제 힘과 운동은 별도다. 해당 구간이 없으면 –로 썼다.", "",
              "|장면|시드|kg|명령|정지|종합|저하중 시작|양수 시작|첫 위치 진입|세 발 두 틱 시작|최초 미달|",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    def timing(v):
        return "–" if v is None else str(240+10*v)
    for r in sorted(rows,key=lambda r:(r["kg"],r["scene"],r["seed"])):
        lines.append(f"|{r['scene'][:12]}|{r['seed']}|{r['kg']}|{r['command']}|"
                     f"{'최종' if r['selected'] else '중간'}|{'통과' if r['ok'] else '미달'}|"
                     f"{r['light'] or '–'}|{r['clear'] or '–'}|{timing(r['first'])}|{timing(r['double'])}|"
                     f"{10*r['failure'] if r['failure'] is not None else '–'}|")
    return "\n".join([*lines,""])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    print(report(cli.parse_args().base.resolve()),end="")
