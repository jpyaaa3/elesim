"""Join each D100 grid query to its exact nominal policy and both free-body replays."""
import csv
import json
from .data import OUT


def load(path):
    result, = [json.loads(s[7:]) for s in path.read_text().splitlines() if s.startswith('RESULT ')]
    return iter(result)


def report(folder):
    plain, planted = (load(folder/name) for name in ('actual.log','planted.log'))
    points = json.loads((folder/'inverse.json').read_text())
    records = []
    for p in points:
        record = dict(x_mm=p['xy'][0], y_mm=p['xy'][1], old_admitted=p['old'], policy=p['selected'])
        if p['selected'] is not None:
            a, b = next(plain), next(planted)
            for trial in (a,b):
                if trial['point'] != p['selected'] or trial['actual_xy_mm'] != p['xy']:
                    raise ValueError('Mismatched replay')
            record.update(nominal_x_mm=b['xy_mm'][0], nominal_y_mm=b['xy_mm'][1],
                          offset_mm=b['radius_mm'], margin_mm=b['capture_margin_mm'],
                          fixed_command_result=a['reason'], fixed_command_stop_tick=a['body_stop_tick'],
                          planted_result=b['reason'], planted_stop_tick=b['body_stop_tick'],
                          held_s=b['hold_s'], clearance_mm=b['clearance_mm'],
                          translation_mm=b['peak_translation_mm'], rotation_deg=b['peak_rotation_deg'],
                          drift_mm=b['peak_drift_mm'])
        records.append(record)
    if next(plain, None) or next(planted, None):
        raise ValueError('Unexpected extra lanes')
    with (folder/'results.csv').open('w',newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=max(records, key=len))
        writer.writeheader()
        writer.writerows(records)
    output = (folder/'map.html')
    output.write_text(TEMPLATE.replace('/*DATA*/',json.dumps(records)))


TEMPLATE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>D100 제자리 감싸기</title>
<style>
body{font:16px/1.6 system-ui,sans-serif;margin:3% auto;padding:0 20px;max-width:800px;color:#18324b}
main{display:flex;flex-wrap:wrap;gap:26px}section{flex:1;min-width:260px}
h1,h2{letter-spacing:-1px;margin:0}small{color:#47637b}
svg{width:min(100%,400px);font:12px system-ui;fill:#435d70}circle{cursor:pointer}
circle:focus{outline:none;stroke:#1b1c35;stroke-width:2}
article{padding:20px;background:#eff5f8;border-radius:12px;margin-top:22px}
</style><h1>D100 · 제자리 감싸기</h1><small>솔버 XY (mm) · 격자 간격 15 mm · 위치 오차와 이동 여유 합계 7 mm</small>
<main><svg viewBox="0 0 390 547" id="grid"></svg><section>
<p id="count"></p>청록은 정지 자세 피드백을 적용해 5초 유지와 몸체 감시를 모두 통과한 점입니다.
주황은 실패, 회색은 제자리 실행을 보류한 점입니다. 검은 테두리는 기존 방식에서도 허용한 위치입니다.
<article id="detail"></article><p><small>점을 선택하면 정책의 조준점을 십자로 표시합니다. 회색 위치는 재생하지 않았습니다. 격자 사이의 성공을 보장하지 않습니다.</small></p>
</section></main>
<script>
const data=/*DATA*/;
const x=u=>53+(u+190)*2.6,y=v=>25+(325-v)*2.6;
const grid=document.querySelector('svg'),detail=document.querySelector('article');
const ok=r=>r.planted_result==='success'&&r.planted_stop_tick<0;
document.querySelector('#count').textContent='총 '+data.length+'곳 · 선택 '+data.filter(r=>r.policy).length+'곳 · 통과 '+data.filter(ok).length+'곳';
let body='';
for(const r of data){
 const X=x(r.x_mm),Y=y(r.y_mm);
 if(r.x_mm===-190)body+='<text x="8" y="'+(Y+4)+'">'+r.y_mm+'</text>';
 if(r.y_mm===145)body+='<text text-anchor="middle" x="'+X+'" y="526">'+r.x_mm+'</text>';
 body+='<circle tabindex="0" cx="'+X+'" cy="'+Y+'" r="10" fill="'+(ok(r)?'#008471':r.policy?'#d36e24':'#dce5ea')+'" stroke="'+(r.old_admitted?'#102b42':'none')+'" stroke-width="3"/>';
}
grid.innerHTML=body+'<path stroke="#132b42" stroke-width="2" fill="none" pointer-events="none"/>';
function show(r){
 const mark=grid.querySelector('path');
 mark.setAttribute('d','');
 detail.innerHTML='<h2>('+r.x_mm+', '+r.y_mm+') mm</h2>';
 if(!r.policy){detail.innerHTML+='제자리 실행 보류';return}
 const X=x(r.nominal_x_mm),Y=y(r.nominal_y_mm);
 mark.setAttribute('d','M'+x(r.x_mm)+' '+y(r.y_mm)+' L'+X+' '+Y+'m-6 0h12m-6 -6v12');
 detail.innerHTML+='정책 #'+r.policy+' · '+(ok(r)?'통과':'실패')+'<br>조준점 ('+r.nominal_x_mm.toFixed(1)+', '+r.nominal_y_mm.toFixed(1)+')<br>조준점과 거리 '+r.offset_mm.toFixed(2)+' mm<br>남은 여유 '+r.margin_mm.toFixed(2)+' mm<br>유지 '+r.held_s+'초<br>최대 회전 '+r.rotation_deg.toFixed(3)+'°<br>최대 이동 '+r.translation_mm.toFixed(3)+' mm';
}
grid.querySelectorAll('circle').forEach((c,i)=>{c.onfocus=c.onclick=c.onmouseenter=()=>show(data[i])});
show(data.find(r=>r.x_mm===-130&&r.y_mm===235));
</script></html>"""


if __name__ == '__main__':
    report(OUT/'inverse-test')
