"""Measure contact transfer and centroidal pitch together using a fixed release heading."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from . import go2_gen2_deadline_edge_momentum as edge
from .go2_gen2_deadline_transfer_pairs import require, source


def leverage(cm, mass, velocity, pitch):
    """Pitch impulse about the moving mass centre on a horizontal floor.

    The interval between adjacent momentum samples straddles one recorded
    centre position. Translate angular momentum using that position.
    Mean over the same three time differences used in profile().
    """
    require(velocity.shape==(27,3) and pitch.shape==(27,) and cm.shape==(28,3)
            and mass>0 and np.isfinite(mass) and np.isfinite(cm).all()
            and np.isfinite(velocity).all() and np.isfinite(pitch).all(), "invalid momentum clock")
    momentum = mass*velocity
    ground = np.diff(momentum,axis=0)
    ground[:,2] += .01*9.81*mass
    braking = -cm[1:-1,2]*ground[:,0]
    out=[]
    for start in (0,8,16):
        blocks=np.arange(start,start+3)[:,None]+np.arange(8)
        jz=ground[blocks,2].sum(1).mean()
        require(jz>0.,"nonpositive support impulse")
        drive=braking[blocks].sum(1).mean()
        before=pitch[start:start+3].mean()
        after=pitch[start+8:start+11].mean()
        moment=drive-(after-before)
        out.append([drive,moment,jz,1000.*moment/jz,1000.*(drive+before)/jz,1000.*after/jz])
    return np.stack(out)


def profile(z,t):
    xyz,rot,mass,tensors=edge.link_window(z,t)
    x=z["rows"]
    yaw=np.deg2rad(x[t,6])
    axes=np.array([[np.cos(yaw),-np.sin(yaw),0.],[np.sin(yaw),np.cos(yaw),0.],[0.,0.,1.]])
    cm=np.average(xyz,axis=1,weights=mass)
    p=edge.momenta(xyz-cm[:,None,:],rot,mass,tensors)
    v=np.diff(cm,axis=0)@axes/.01
    h=p[:,3:]@axes
    np.testing.assert_allclose(p[:,:3],0.,atol=1.e-10,rtol=0.)
    # Link velocity and momentum at a tick are trailing 30 ms averages.
    result=[]
    for k in range(0,25,4):
        speed=v[k:k+3].mean(0)
        spin=h[k:k+3].mean(0)
        loads=x[t+k,10:14]
        result.append([speed[0],speed[2],spin[0],spin[1],loads[:2].sum(),loads[2:].sum()])
    return np.stack(result),leverage(cm,mass.sum(),v,h[:,1])


def active(base,stage,inputs,suffixes):
    from . import go2_gen2_deadline_compress_report as check
    from .go2_gen2_deadline_transfer_pairs import contents, read
    contents(base/"v2-frozen1218/stage.sha256",stage)
    jobs,_,_=check.pairs.frozen_jobs(base,inputs)
    require(set(suffixes)<=set(check.pairs.SUFFIXES) and len(set(suffixes))==len(suffixes),
            "invalid public selection")
    seen=set()
    for suffix in sorted(suffixes):
        seed=226100+int(suffix[0])
        controls=check.original.baseline(base,seed)
        rows,changed=check.checked(base,suffix,controls,jobs,stage,inputs)
        scores=read(base/("v2-control1218"+suffix)/"scores.json")["records"]["parent"]
        for scene in sorted(changed):
            row=rows[scene]
            t=row["release"]
            for label,folder,score in (("원본","v2-raw1206",controls[1]["parent"][scene]),
                                       ("굽힘" if suffix[-1]=="1" else "반대","v2-raw1218",scores[scene])):
                key=(seed,scene,label)
                if key in seen:
                    continue
                seen.add(key)
                with source(base/folder,score) as z:
                    require(t+24<len(z["rows"]),"incomplete stop window")
                    yield seed,row["arm"]+" "+row["key"],label,profile(z,t)


def report(base,stage,inputs,suffixes):
    cases=list(edge.cohort.collect(base,profile))
    require(len(cases)==26,"different exposed sample")
    lines=["# 선회 제동 중 질량중심 주위 각운동량", "",
           "가로축과 세로축은 정지 요청 시 정면과 그 왼쪽으로 고정했다. 매 시각 직전 30ms의 "
           "링크별 위치·회전 차분에서 전체 질량중심에 대한 각운동량을 구했다. "
           "양의 피치는 앞쪽이 내려가는 방향이다. 단위는 kg·m²/s다. "
           "가상 하중을 포함하며 자세각·각속도와 구분한다. 앞발 지지선 위치가 달라져도 같은 축으로 비교할 수 있다.", "",
           "## 기존 평지 감싸기", "",
           "1217의 15장면 26회를 사용한다. 양쪽 앞발이 모두 딛지 않은 경우도 포함했다. "
           "각 열은 해당 집단의 중앙값이다. 하중은 표시한 틱의 발별 수직 반력 합이다. "
           "각운동량이나 속도의 평균 구간에는 정지 요청 전 기록이 포함될 수 있다.", "",
           "|종합|수|ms|전진 m/s|상승 m/s|롤 각운동량|피치 각운동량|앞 N|뒤 N|",
           "|---|---|---|---|---|---|---|---|---|"]
    for ok in (True,False):
        records=[c["extra"][0] for c in cases if c["ok"]==ok]
        for k,values in enumerate(np.median(np.stack(records),axis=0)):
            lines.append(f"|{'통과' if ok else '미달'}|{len(records)}|{40*k}|"
                         +"|".join(f"{a:+.3f}" for a in values)+"|")
    lines+=["","## 1206과 1218에서 출력이 바뀐 정지 구간의 피치 각운동량","",
            "실제 힘 전달 전부터 차이가 보인다면 다른 조건이다. "
            "동일 시드의 동일 정지 요청에서는 0ms까지 일치해야 한다. "
            "시드나 방향 간 장면을 독립 표본으로 합치지 않는다.","",
            "|시드|시작|방향|0ms|40ms|80ms|120ms|160ms|200ms|240ms|",
            "|---|---|---|---|---|---|---|---|---|---|"]
    refs={}
    selected=sorted(active(base,stage,inputs,suffixes),key=lambda x:x[:2])
    for seed,name,label,(r,_) in selected:
        key=seed,name
        if label=="원본":
            require(key not in refs,"duplicate intervention")
            refs[key]=r[0]
        np.testing.assert_array_equal(refs[key],r[0])
        lines.append(f"|{seed}|{name}|{label}|"+"|".join(f"{v:+.3f}" for v in r[:,3])+"|")
    lines+=["","## 감속 후반에 필요한 앞뒤 지지 위치의 차이", "",
            "바닥이 로봇에 가한 수평 충격량을 전체 전진 운동량의 변화로, 수직 충격량을 수직 운동량 변화와 무게 충격량의 합으로 추정했다. "
            "전진을 늦추는 수평력이 질량중심 아래에서 만들어 내는 피치 충격량을 A, 측정한 피치 각운동량 변화량을 ΔH로 두었다. "
            "A와 A−ΔH의 단위는 N·m·s다. 양수 A는 앞쪽이 내려가는 방향이다. "
            "세 번의 80ms 구간을 10ms씩 옮겨 평균했다. 표의 구간은 앞 표의 후행 30ms 평균 사이 시각이다. "
            "따라서 160~240ms 행의 힘 차분 중심은 140~230ms에 걸친다.", "",
            "등가 위치는 (A−ΔH)를 수직 충격량으로 나눈 값이다. 정지 요청 시의 정면축에서 질량중심보다 앞이면 양수다. "
            "필요 위치는 다른 운동량과 수직 충격량이 같다고 가정하고 구간 끝 피치 각운동량만 0으로 만드는 위치다. "
            "차이는 필요 위치에서 등가 위치를 뺀 값이다. 수평 바닥에 힘이 작용한다고 가정한 환산치이며 "
            "실제 발 이동 명령이나 하중 배분의 실현 가능성을 뜻하지 않는다. 자유 모멘트, 하위 물리 스텝의 접촉과 팔 자세·속도 복원의 영향을 분리하지 못한다. "
            "각 열을 따로 집계하므로 차이의 중앙값은 두 위치의 중앙값을 뺀 값과 다를 수 있다.", "",
            "|집단 또는 시드|시작|방향|ms|A|A−ΔH|수직 N·s|등가 mm|필요 mm|차이 mm|",
            "|---|---|---|---|---|---|---|---|---|---|"]
    def emit(title,k,values):
        lines.append(f"|{title}|{k*80}~{(k+1)*80}|"+"|".join(f"{a:+.3f}" for a in values)+"|")
    for ok in (True,False):
        values=np.stack([c["extra"][1] for c in cases if c["ok"]==ok])
        for k,medians in enumerate(np.median(values,axis=0)):
            emit(("통과" if ok else "미달")+" 중앙값|전체|–",k,medians)
    for seed,name,label,(_,values) in selected:
        emit(f"{seed}|{name}|{label}",2,values[2])
    return "\n".join([*lines,""])


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--stage",required=True)
    cli.add_argument("--inputs",required=True)
    cli.add_argument("--suffix",choices=("11","12","21","22"),action="append")
    args=cli.parse_args()
    print(report(args.base.resolve(),args.stage,args.inputs,args.suffix or ("11","12","21","22")),end="")
