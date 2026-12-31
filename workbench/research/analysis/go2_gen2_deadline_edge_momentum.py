"""Retrospective link momentum about the stationary line fixed at the two forefeet."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import go2_gen2_deadline_tripod_cohort as cohort
from .go2_gen2_moving import momenta
from .go2_gen2_deadline_rear import center
from .go2_gen2_deadline_transfer_pairs import require, source


def line(left,right):
    """Horizontal axis through projected toes, towards the left, relative to ground."""
    axis = np.array([left[0]-right[0],left[1]-right[1],0.])
    require(np.linalg.norm(axis)>.01,"degenerate forefoot segment")
    axis /= np.linalg.norm(axis)
    normal = np.array([axis[1],-axis[0],0.])
    point = np.array([right[0],right[1],0.])
    return point,axis,normal


def decompose(xyz,rot,mass,tensors,left,right):
    """World-origin shift and independent midpoint decomposition at 100 Hz."""
    point,axis,normal = line(left,right)
    # Move the origin once, holding that line fixed over the short differencing interval.
    data = momenta(xyz-point,rot,mass,tensors)
    cm = np.average(xyz,axis=1,weights=mass)
    velocity = np.diff(cm,axis=0)/.01
    mid = (cm[1:]+cm[:-1])*.5
    distance = (point-mid)@normal
    forward = (velocity@normal)*mid[:,2]*mass.sum()
    vertical = distance*velocity[:,2]*mass.sum()
    total = data[:,3:]@axis
    internal = momenta(xyz-cm[:,None,:],rot,mass,tensors)[:,3:]@axis
    np.testing.assert_allclose(data[:,:3],mass.sum()*velocity,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(forward+vertical+internal,total,atol=1.e-10,rtol=0.)
    return np.stack((distance*1000,forward,vertical,internal,total),axis=1)


def link_window(z,t):
    k=t+24
    x=z["rows"]
    pulses = json.loads(str(z["g2_wrench"]))
    require(len(x)>k and t>=0 and len(pulses)==len(z["g2_applied"]) and not z["domain_force"].size
            and all(not t-3 <= event["tick"] <= k for event in pulses),
            "external force near or during stop")
    # Coordinates and inertias from the simulated links, not the solver's model.
    mass=z["g2_mass"].astype(float)
    tensors=z["held_tensors"].astype(float)
    live=z["held_live"].astype(float)
    np.testing.assert_allclose(tensors,tensors.swapaxes(1,2),atol=1.e-8,rtol=0.)
    np.testing.assert_allclose(np.linalg.eigvalsh(tensors),np.linalg.eigvalsh(live),atol=1.e-7,rtol=2.e-5)
    require(np.min(np.linalg.eigvalsh(tensors))>=-1.e-8,"negative inertia")
    require(t>=3,"insufficient pre-stop measurements")
    sl=slice(t-3,k+1)
    records=z["held_samples"][-len(x):][sl,14:].astype(float)
    split=3*len(mass)
    quat=records[:,split:].reshape(-1,4)
    rot=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix().reshape(len(records),len(mass),3,3)
    xyz=records[:,:split].reshape(len(records),len(mass),3)+(rot@z["held_centers"][...,None])[...,0]
    np.testing.assert_allclose(np.average(xyz,axis=1,weights=mass),center(z,x)[sl],atol=1.e-10,rtol=0.)
    return xyz,rot,mass,tensors


def sample(z,t):
    k=t+24
    x=z["rows"]
    xyz,rot,mass,tensors=link_window(z,t)
    if (x[k,10:12]<=5.).any():
        return None
    toes=x[k,44:56].reshape(4,3)
    point,_,normal=line(*toes[:2])
    require(np.max((toes[2:]-point)@normal)<0,"reversed edge")
    parts=decompose(xyz,rot,mass,tensors,*toes[:2])
    return {str(lag):parts[-lag:].mean(0) for lag in (1,3,5)}


def origin(base):
    for seed in (226101,226102):
        for scene,row in cohort.entry.baseline(base,seed)[1]["parent"].items():
            with source(base/"v2-raw1206",row) as z:
                cohort.entry.check_archive(z,row,"parent",seed)
                t = (row["tracking"]["pauses"] or [row["stop"]])[0]["release"]
                if t<len(z["robust_phase"]) and cohort.entry.leg_motion(
                        z["robust_feedback"][t-1,:3]) in ("WQ","WE"):
                    yield seed,scene,row["arm"]["mode"]+" "+row["key"],t,sample(z,t)


def paired(base,stage,inputs,suffixes):
    """Only use the public jobs which already passed the local pair checks."""
    from . import go2_gen2_deadline_compress_report as report
    from .go2_gen2_deadline_transfer_pairs import contents, read
    contents(base/"v2-frozen1218/stage.sha256",stage)
    jobs,_,_ = report.pairs.frozen_jobs(base,inputs)
    reference = {(s,i):(name,t,v) for s,i,name,t,v in origin(base)}
    require(len(reference)==6 and len(set(suffixes))==len(suffixes),"wrong reference")
    for suffix in sorted(suffixes):
        seed = 226100+int(suffix[0])
        controls = report.original.baseline(base,seed)
        _, changed = report.checked(base,suffix,controls,jobs,stage,inputs)
        scores = read(base/("v2-control1218"+suffix)/"scores.json")["records"]["parent"]
        for scene in sorted(changed):
            name,t,original = reference[seed,scene]
            with source(base/"v2-raw1218",scores[scene]) as z:
                now = sample(z,t) if len(z["rows"])>t+24 else None
                yield seed,name,"굽힘" if suffix[-1]=="1" else "반대",original,now


def report(base,stage,inputs,suffixes):
    records = list(cohort.collect(base,sample))
    require(len(records)==26,"missing public cohort")
    lines = ["# 정지 요청 240ms의 두 앞발을 잇는 축에 대한 각운동량", "",
             "1217에 쓴 평지 감싸기 15장면 26회다. 240ms에 두 앞발이 각각 5N을 넘을 때만 "
             "그 발 중심을 지면에 투영한 선을 고정한다. 오른쪽에서 왼쪽을 향하는 축을 쓴다. "
             "부호가 양수이면 몸통 앞쪽이 내려가는 방향이다. 단위는 kg·m²/s다.", "",
             "운반물을 포함한 링크의 위치·회전·질량·관성으로 전체 각운동량을 구했다. "
             "질량중심의 수평 이동 중 축에 수직인 성분, 수직 이동, 질량중심 주위 각운동량의 합과 검산했다. "
             "수직 성분은 몸통 높이 변화 전체의 인과 효과와 다르다. 이전 외력이 있는 장면도 포함하되 "
             "정지 직전 세 틱부터 관측 구간에는 별도 외력이 작용하지 않았음을 확인했다.", "",
             "## 기존 기록의 중앙값", "",
             "거리는 같은 축 뒤쪽을 양수로 잡은 질량중심의 수평 거리다. 각 열의 중앙값은 독립적으로 구했다. "
             "10·30·50ms는 240ms로 끝나는 평균 구간이다. 30ms를 주 관측으로 사용한다.", "",
             "|종합|두 앞발 지지|구간 ms|거리 mm|수평|수직|질량중심 주위|전체|",
             "|---|---|---|---|---|---|---|---|"]
    for passed in (True,False):
        group = [v["extra"] for v in records if v["ok"]==passed]
        valid = [v for v in group if v is not None]
        for lag in ("1","3","5"):
            mid = np.median(np.stack([v[lag] for v in valid]),axis=0)
            lines.append(f"|{'통과' if passed else '미달'}|{len(valid)}/{len(group)}|{lag}0|"
                         +"|".join(f"{v:+.3f}" for v in mid)+"|")
    lines += ["", "## 1206 원본과 1218 첫 정지", "",
              "방향별로 원본 → 변경 순서다. 각 시행에서 측정한 앞발로 축을 다시 잡는다. "
              "기준축 자체가 달라질 수 있어 전후 차이를 외부 토크가 만든 변화로 해석하지 않는다. "
              "–는 두 앞발 지지나 240ms의 기록이 없는 경우다. 사후 분석이며 성공 기준이 아니다.", "",
              "|시드|시작|방향|거리 mm|수평|수직|질량중심 주위|전체|",
              "|---|---|---|---|---|---|---|---|"]
    for seed,name,label,a,b in paired(base,stage,inputs,suffixes):
        def cell(data,k):
            return "–" if data is None else f"{data['3'][k]:+.3f}"
        lines.append(f"|{seed}|{name}|{label}|"
                     +"|".join(cell(a,k)+" → "+cell(b,k) for k in range(5))+"|")
    return "\n".join([*lines,""])


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=("11","12","21","22"),action="append")
    args=cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or ("11","12","21","22")),end="")
