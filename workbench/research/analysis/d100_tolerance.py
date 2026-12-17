"""Audit a D100 offset batch and plot only measured points."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from workbench.research.experiments.mobile_manipulation.d100_offsets import ANGLES, RADII, placements


def load(folder, control):
    with (folder/'run.log').open() as f:
        data, = [json.loads(line[7:]) for line in f if line.startswith('RESULT ')]
    expected, _ = placements(json.loads((control/'cases.json').read_text())['cases'])
    ref = {r['point']: r for r in json.loads((control/'results.json').read_text()) if not r['rank']}
    deltas = []
    for r, e in zip(data, expected, strict=True):
        if any(r[k] != v for k,v in e.items()) or not 0 <= r['placement_error_mm'] < .001:
            raise ValueError(f"Unexpected offset or command source at {e}")
        if r['reason'] == 'success' and not (
                r['grasp'] and r['hold_s'] >= 5 and r['contact_fraction'] >= .8 and
                r['slip_mm'] <= 10 and r['clearance_mm'] >= 20 and not r['joint_fault']):
            raise ValueError('Invalid loaded hold')
        if not r['radius_mm']:
            ctrl = ref[r['point']]
            deltas.append((ctrl['reason'] != r['reason'], abs(ctrl['tick']-r['tick'])))
    print('Controls: verdict changes, identical ticks, max tick delta',
          sum(d[0] for d in deltas), sum(d[1] == 0 for d in deltas), max(d[1] for d in deltas))
    return data


def prefix(results):
    """Stop at the first miss even if a more distant trial succeeds."""
    radius = 0
    for r, passed in zip(RADII, results, strict=True):
        if not passed:
            break
        radius = r
    return radius


def aggregate(rows):
    points = {}
    for row in rows:
        p = points.setdefault(row['point'], dict(id=row['point'], xy=row['xy_mm'], q=row['q_deg'],
                                                  w=row['weights'], mu=row['mu_min'], trials={}))
        key = (row['radius_mm'], row['angle_deg'])
        if key in p['trials']:
            raise ValueError('Duplicate case')
        p['trials'][key] = row
    for p in points.values():
        d = p.pop('trials')
        p['zero'] = d[0,0]['reason'] == 'success'
        p['cells'] = [[d[r,a]['reason'] for a in ANGLES] for r in RADII]
        p['counts'] = [line.count('success') for line in p['cells']]
        p['safe'] = prefix([n == len(ANGLES) for n in p['counts']]) if p['zero'] else None
        p['total'] = sum(p['counts'])
        p['direction'] = [prefix([v == 'success' for v in col]) if p['zero'] else None
                          for col in zip(*p['cells'])]
    return list(points.values())


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(folder, rows, points):
    detail = []
    for r in rows:
        record = dict(r)
        for key, names in [('xy_mm', ('x_mm','y_mm')), ('actual_xy_mm', ('actual_x_mm','actual_y_mm')),
                           ('q_deg',('q3_deg','q4_deg')), ('weights',('wA','wB','wC'))]:
            record.update(zip(names,record.pop(key)))
        detail.append(record)
    write_csv(folder/'trials.csv', detail)
    summary = []
    for p in points:
        summary.append(dict(point=p['id'], x_mm=p['xy'][0], y_mm=p['xy'][1],
                            q3_deg=p['q'][0], q4_deg=p['q'][1], mu_min=p['mu'],
                            all_direction_prefix_mm=p['safe'], success_of_96=p['total'],
                            **{f'pass_{r}mm_of_16':n for r,n in zip(RADII,p['counts'])},
                            **{f'prefix_{a:g}deg_mm':n for a,n in zip(ANGLES,p['direction'])}))
    write_csv(folder/'summary.csv', summary)
    for r in (0,*RADII):
        trials = [x for x in rows if x['radius_mm'] == r]
        print(r,Counter(x['reason'] for x in trials), 'prefix', sum(p['zero'] and p['safe']>=r for p in points),
              'grasp', sum(x['grasp'] for x in trials))
    print('all directions', Counter(p['safe'] for p in points))
    print('best', sorted([(p['safe'],p['total'],p['id']) for p in points if p['zero']],reverse=True)[:12])
    print('nonmonotone',sum(any(y == 'success' and x != 'success' for x,y in zip(col,col[1:]))
                            for p in points for col in zip(*p['cells'])))


def color(f):
    stops = [(36,78,163), (55,162,206), (233,234,225), (242,150,80), (182,40,54)]
    i = min(3,int(4*f))
    return '#%02x%02x%02x' % tuple(round(a+(b-a)*(4*f-i)) for a,b in zip(stops[i],stops[i+1]))


def figure(points, overview=True):
    width, height = (1260,740) if overview else (1460,990)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
             '<rect width="100%" height="100%" fill="#f8fafc"/>']
    def text(x,y,s,size=16,align='middle',bold=False,ink='#172f48'):
        weight = 'bold' if bold else 'normal'
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-family="DejaVu Sans" fill="{ink}" font-weight="{weight}" text-anchor="{align}">{s}</text>')
    def dot(p,x,y,rad,value,frac):
        fill = color(frac)
        parts.append(f'<g data-id="{p["id"]}"><circle cx="{x}" cy="{y}" r="{rad}" fill="{fill}" stroke="#fff" stroke-width="1.2"/>')
        if value is not None:
            text(x,y+5,value,15,bold=True,ink='#fff' if frac < .25 or frac > .8 else '#142f48')
        parts.append('</g>')
    levels = sorted({p['safe'] for p in points}, key=lambda v: -1 if v is None else v)
    def scale(value):
        return levels.index(value)/max(1, len(levels)-1)

    def triangle(x,y,side,mode):
        for p in points:
            a,b,c = p['w']
            value = p['safe'] if mode is None else p['counts'][mode]
            frac = scale(value) if mode is None else max(0,(value-12)/4)
            dot(p,x+(b+c*.5)*side,y+(1-c)*side*.866,24 if overview else 20,'X' if value is None else value,frac)
    text(38,50,'D100    /    '+('All-direction tolerance' if overview else 'Successful directions out of 16'),30,'start',True)
    if overview:
        text(40,85,'Largest tested radius passed in every direction, including all smaller tested radii.',18,'start')
        text(342,139,'Interpolation weights   /   mm',20,bold=True)
        text(1134,205,'Observed',16,bold=True)
        triangle(80,204,524,None)
        for x,y,v in [(342,172,'C'),(80,704,'A'),(604,704,'B')]:
            text(x,y,v,17,bold=True)
        text(900,139,'Cylinder center   /   solver XY (mm)',20,bold=True)
        for y in range(160,321,20):
            sy = 656-(y-160)*3
            parts.append(f'<path d="M726 {sy}h306" stroke="#dde5ed"/>')
            text(712,sy+5,y,14,'end')
        for x in range(-170,-79,15):
            sx = 740+(x+170)*3
            parts.append(f'<path d="M{sx} 162v508" stroke="#dde5ed"/>')
            text(sx,695,x,14)
        for p in points:
            x,y = p['xy']
            dot(p,740+(x+170)*3,656-(y-160)*3,4.1,None,scale(p['safe']))
        for i,r in enumerate(levels):
            y = 228+i*55
            parts.append(f'<rect x="1090" y="{y}" width="34" height="30" rx="5" fill="{color(scale(r))}"/>')
            text(1137,y+21,'X: failed at 0' if r is None else f'{r} mm',16,'start')
    else:
        text(40,84,'Each circle is one nominal command. A value of 16 means every direction passed. Color scale: 12 or less to 16.',18,'start')
        for i,r in enumerate(RADII):
            x,y = 243+485*(i%3),134+435*(i//3)
            text(x,y,f'{r} mm     /     {sum(p["counts"][i] for p in points)} of 720',20,bold=True)
            triangle(x-192,y+42,384,i)
    return ''.join(parts)+'</svg>'


def render(folder, points):
    overview, rings = figure(points), figure(points, False)
    (folder/'tolerance.svg').write_text(overview)
    (folder/'rings.svg').write_text(rings)
    page = """<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>D100 · 위치 오차 허용도</title><style>
body{max-width:1150px;margin:24px auto;padding:12px;font:16px/1.65 system-ui;color:#163149}
svg{width:100%;height:auto}g[data-id]{cursor:pointer}g.active circle,g[data-id]:hover circle{stroke:#152437;stroke-width:3}
td,th{text-align:center;padding:6px;font-size:14px}table{width:100%;border-spacing:3px}td{background:#daf3ed;border-radius:4px}
.bad{background:#f9cebb}section{overflow:auto}select{font:inherit;padding:4px}h2{margin-bottom:6px}
</style><h1>D100 · 감싸기 위치 오차 허용도</h1>
<p>선택한 45개 명목 자세에서 원기둥만 이동했습니다. 숫자는 그 반경까지 모든 시험 방향과 작은 반경에서 감싸기·들기·5초 유지가 성공한 최대 시험 반경(mm)입니다. 0은 2 mm부터 실패가 있었다는 뜻입니다. 30은 시험 상한입니다. 점 사이의 성능은 추정하지 않았습니다.</p>
OVERVIEW
<h2>지점별 결과　<select id="sel"></select></h2><p id="desc"></p>
<section><table id="grid"></table></section>
<p>각도는 솔버 +x에서 +y 방향으로 증가합니다. ✓ 성공 · P 물리 오류 · T 추종오차 · H 시간 내 유지 미완료. 각도별 반경은 첫 실패 직전까지 집계합니다.</p>
<h2>각 반경에서 성공한 방향 수</h2><p>숫자는 16방향 중 성공한 개수입니다. 위·아래 그림 모두 점을 누르면 해당 지점이 선택됩니다.</p>RINGS
<script>
const data=POINTS,rs=[2,5,10,15,20,30],sel=document.querySelector('#sel');
for(let p of data)sel.add(new Option('#'+p.id,p.id));
function pick(id){
let p=data.find(o=>o.id==id);sel.value=id;
document.querySelectorAll('g[data-id]').forEach(g=>g.classList.toggle('active',g.dataset.id==id));
document.querySelector('#desc').textContent='(x, y) = ('+p.xy.map(x=>x.toFixed(2)).join(', ')+') mm　(q3, q4) = ('+p.q.join(', ')+')°　전 방향 '+(p.zero?p.safe+' mm':'0 mm 실패')+'　성공 '+p.total+'/96';
let html='<tr><th>mm</th>'+p.direction.map((_,i)=>'<th>'+i*22.5+'°</th>').join('')+'</tr>';
p.cells.forEach((line,i)=>html+='<tr><th>'+rs[i]+'</th>'+line.map(v=>v=='success'?'<td>✓</td>':'<td class="bad">'+({physical_fault:'P',tracking_error:'T',timeout:'H'})[v]+'</td>').join('')+'</tr>');
document.querySelector('#grid').innerHTML=html+'<tr><th>반경</th>'+p.direction.map(x=>'<th>'+(x??'X')+'</th>').join('')+'</tr>'}
sel.onchange=()=>pick(sel.value);
document.querySelectorAll('g[data-id]').forEach(g=>g.onclick=()=>pick(g.dataset.id));
pick(data.slice().sort((a,b)=>b.safe-a.safe||b.total-a.total)[0].id)
</script></html>"""
    (folder/'map.html').write_text(page.replace('OVERVIEW',overview).replace('RINGS',rings)
                                    .replace('POINTS',json.dumps(points)))


def compare_body(folder, rows):
    """Leave the physical verdict intact alongside the first shadow stop."""
    buckets = []
    for radius in (0, *RADII):
        trials = [r for r in rows if r['radius_mm'] == radius]
        counts = Counter()
        for r in trials:
            t = r['body_stop_tick']
            if not -1 <= t <= r['tick']:
                raise ValueError('Out-of-window body stop')
            counts['stop_' + r['reason'] if t >= 0 else 'clear_' + r['reason']] += 1
            if t >= 0:
                for key, limit in [('translation_mm',3), ('rotation_deg',.5), ('drift_mm',4)]:
                    if r['stop_'+key] > limit:
                        counts[key] += 1
        buckets.append(dict(radius_mm=radius, n=len(trials),
                            **{kind+reason: counts[kind+reason] for kind in ('clear_', 'stop_')
                               for reason in ('success','physical_fault','tracking_error','timeout')},
                            **{k:counts[k] for k in ('translation_mm','rotation_deg','drift_mm')}))
        print(radius, counts)
    write_csv(folder/'body.csv', buckets)
    path = folder/'map.html'
    path.write_text(path.read_text().replace('<h1>D100', '<h1>자유 몸체 D100').replace(
        '</h1>', '</h1><p>몸체 기준을 넘겨도 재생을 계속한 물리 결과입니다. X는 오차 0 mm 실패입니다.</p>'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('control',type=Path)
    args = parser.parse_args()
    rows = load(args.folder, args.control)
    points = aggregate(rows)
    export(args.folder, rows, points)
    render(args.folder, points)
    if 'body_stop_tick' in rows[0]:
        compare_body(args.folder, rows)
