"""Build a standalone Korean D100 trace viewer from the recorded arrays."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from .d100_gain_report import GAINS, joint_mean


def build(root):
    nominal = list(csv.DictReader((root/"attribution.csv").open()))
    with np.load(root/"input.npz") as f:
        cmd = f["commands"][:,740:981,:]
    frames = {}
    for name, gains in GAINS.items():
        with np.load(root/(name+".npz")) as f:
            assert f["points"].tolist() == [int(x["point"]) for x in nominal]
            q = f["q"][740:981].transpose(1,0,2)
        actual = joint_mean(q)
        err = np.rad2deg(actual[:,:,1:] - cmd[:,:,1:])
        table = list(csv.DictReader((root/(name+"-mesh.csv")).open()))
        frames[name] = dict(gains=gains, data=[
            dict(gap=round(min(float(r[s+"_solved_pre_mm"]) for s in "LR"),2),
                 trace=np.rint(np.column_stack((err[i],(q[i,:,13]-q[i,:,12])*1000))*1000).astype(int).tolist())
            for i,r in enumerate(table)])
    data = dict(points=[int(x['point']) for x in nominal],ticks=[int(x['tick']) for x in nominal],frames=frames)
    (root/"viewer.html").write_text(HTML.replace("__DATA__",json.dumps(data,separators=(',',':'))))


HTML = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>D100 | 관절 추종 실측</title>
<style>
body{margin:0;background:#f4f6f8;color:#162838;font:16px/1.5 system-ui}main{max-width:950px;margin:4vw auto;padding:20px}h1{font-size:30px;margin:.4em 0}small,p{color:#53697b}
section{background:white;border:1px solid #d8e1e7;padding:18px;border-radius:14px;margin:16px 0}
select{padding:8px;border-radius:6px;border:1px solid #bccbd3;margin:5px;font-size:16px}
input{width:100%;accent-color:#087c74}svg{width:100%;display:block}strong{color:#087c74}
#numbers{display:flex;gap:16px;flex-wrap:wrap;margin:10px 0}label{white-space:nowrap}
</style><main>
<small>GPU2　/　GENESIS 1.4.5　/　D100</small><h1>들어 올릴 때 관절은 얼마나 늦게 따라올까?</h1>
<p>68개 정책의 명령과 물리 계산 직후의 자세를 비교합니다. 굽힘은 각 구간의 5개 마디 평균입니다.</p>
<label>정책 <select id="point"></select></label>
<label>회전축 Kp / Kv <select id="gain"></select></label>
<section><div id="info"></div><svg viewBox="0 0 900 326" id="graph"></svg>
<input type="range" min="740" max="980" id="tick" aria-label="물리 틱"><div id="numbers"></div>
<small>관절 오차는 실측 − 명령입니다. 회색 점선은 명령상 하우징과 그리퍼가 가장 가까운 시점입니다. 그리퍼 닫힘량은 양쪽 관절의 안쪽 이동량 합계입니다.</small></section>
<p>최소 간격은 시작부터 최초 판정까지 매 10ms에 기록한 양쪽 링크 메시를 기준으로 합니다. 표본 사이의 접촉과 실물 파지는 검증하지 않았습니다.</p>
</main><script>
const d=__DATA__, el=id=>document.getElementById(id), P=el('point'),G=el('gain'),T=el('tick');
d.points.forEach((p,i)=>P.add(new Option('#'+p,i)));
Object.entries(d.frames).forEach(([n,r])=>G.add(new Option(r.gains.join(' / ')+(n=='repeat'?' 재시험':''),n)));
const col=['#315baf','#bf5b15','#008274'], X=i=>60+i*3.4, Y=v=>150-v*20;
function draw(){
 const k=+P.value,a=d.frames[G.value].data[k],n=+T.value-740;
 el('info').innerHTML='실측 링크 최소 간격　<strong>'+a.gap.toFixed(2)+' mm</strong>　·　명령상 최근접 '+d.ticks[k]+'틱';
 let s='';
 for(let i=-6;i<=6;i+=2)s+='<path stroke="'+(i?'#e1e8ee':'#8295a1')+'" d="M60 '+Y(i)+'h816"/><text x="12" y="'+(Y(i)+5)+'">'+i+'°</text>';
 for(let i=0;i<=240;i+=40)s+='<text x="'+X(i)+'" y="306" text-anchor="middle">'+((i+740)/100).toFixed(1)+'s</text>';
 s+='<path stroke="#89949a" stroke-dasharray="5 5" d="M'+X(d.ticks[k]-740)+' 10v270"/>';
 col.forEach((c,j)=>s+='<polyline fill="none" stroke="'+c+'" stroke-width="2.6" points="'+a.trace.map((r,i)=>X(i)+','+Y(r[j]/1000)).join(' ')+'"/>');
 el('graph').innerHTML=s+'<path stroke="#172636" d="M'+X(n)+' 10v270"/>';
 el('numbers').innerHTML='<b>'+T.value+'틱</b>'+['Roll','Bend 1','Bend 2','닫힘량'].map((v,j)=>'<span style="color:'+(col[j]||'#374758')+'">'+v+' '+(a.trace[n][j]/1000).toFixed(3)+(j==3?' mm':'°')+'</span>').join('');
}
P.onchange=()=>{T.value=d.ticks[+P.value];draw()};G.onchange=T.oninput=draw;P.onchange();
</script></html>"""

if __name__ == "__main__":
    build(Path(sys.argv[1]))
