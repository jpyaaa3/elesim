'use strict';
const $ = id => document.getElementById(id);
const unique = a => [...new Set(a)];
const numbers = a => unique(a).sort((x,y) => x-y);
const clamp = (x,a,b) => Math.max(a,Math.min(b,x));
const fmt = (x,p=2) => Number.isFinite(x) ? String(+x.toFixed(p)) : '—';
// Probes on opposite sides of the D83.42418 contact transition need more than two decimals.
const diameterLabel = d => fmt(d,4);
const escapeHTML = s => String(s ?? '—').replace(/[&<>"']/g,c=>({
  '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'
})[c]);
const datum = (keys,row) => Object.fromEntries(keys.map((k,i)=>[k,row[i]]));
const svgText = (p,s,fill='#526e73',size=12,align='middle') =>
  `<text x="${p[0]}" y="${p[1]}" text-anchor="${align}" font-size="${size}" fill="${fill}">${escapeHTML(s)}</text>`;
const line = (a,b,color,width=1) =>
  `<path d="M${a}L${b}" fill="none" stroke="${color}" stroke-width="${width}"/>`;
const circle = (p,r,fill,stroke,width=1.2) =>
  `<circle cx="${p[0]}" cy="${p[1]}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"/>`;
const palette = {ok:'#007a66',bad:'#c7442a',abort:'#a45b00',overlap:'#7842ab',blank:'#86999c'};
const names = {nominal:'명목 시험',boundary:'1 mm 경계 시험',control:'고정 몸체 대조',development:'개발 대조',
  blind:'별도 검증',tolerance:'오차 시험',geometry:'기하 표본'};
const bodies = {fixed:'고정',free:'자유 · 피드백 끔',planted:'자유 · 피드백 켬'};
const body = r => !r.free ? 'fixed' : r.planted ? 'planted' : 'free';
const trialD = r => r.split === 'tolerance' ? r.estimated_diameter_mm : r.diameter_mm;
const tag = r => r.success == null ? 'blank' : r.initial_overlap ? 'overlap' :
  r.would_abort ? 'abort' : r.capture ? 'ok' : 'bad';
const reason = r => r.success == null ? ('미측정 · '+(r.reason || '—')) :
  (r.capture ? '성공' : r.success ? '5초 유지' : r.reason || '실패')+
  (r.would_abort ? ' · 몸체 기준 초과':'')+(r.initial_overlap ? ' · 초기 투영 겹침':'');
const matchRank = (r,mode) => mode === 'all' || (mode === '1') === ((r.rank ?? 0)>0);
const xyLabel = (p,n=2) => p ? p.map(x => fmt(x,n)).join(', ') : '—';
const labelPoint = r => String(r.point ?? '—') + (r.rank ? '+'+r.rank : '');
const targetKey = r => [r.point,...(r.measured_xy_mm ?? []),r.rank ?? 0].join('|');
function counts(rows) {
  const n = {measured:0,held:0,abort:0,overlap:0,ok:0,missing:0};
  for(const row of rows) {
    if(row.success == null){n.missing++;continue;}
    n.measured++;
    if(row.success) n.held++;
    if(row.would_abort) n.abort++;
    if(row.initial_overlap) n.overlap++;
    if(tag(row)==='ok') n.ok++;
  }
  return n;
}
function ticks(a,b,pixels,space=64) {
  const target = (b-a)*space/pixels, base = 10**Math.floor(Math.log10(target));
  const step = [1,2,2.5,5,10].map(x=>base*x).find(x=>x>=target);
  const result=[];
  for(let j=Math.ceil(a/step);j<=Math.floor(b/step);j++) result.push(+(j*step).toFixed(6));
  return result;
}
function plane(points,width,height,symmetric=false) {
  // A millimetre has the same screen length on both axes.
  const left=58, top=22, right=width-23, bottom=height-43;
  const min=[Infinity,Infinity],max=[-Infinity,-Infinity];
  for(const p of points){
    for(let i=0;i<2;i++){ min[i]=Math.min(p[i],min[i]); max[i]=Math.max(p[i],max[i]); }
  }
  if(!points.length){min.fill(-1);max.fill(1);}
  if(symmetric){const span=Math.max(1,...min.map(Math.abs),...max.map(Math.abs));min.fill(-span);max.fill(span);}
  const scale=.9*Math.min((right-left)/Math.max(1,max[0]-min[0]),(bottom-top)/Math.max(1,max[1]-min[1]));
  const cx=(min[0]+max[0])/2,cy=(min[1]+max[1])/2;
  const dy=(bottom-top)/scale/2,dx=(right-left)/scale/2;
  const project=([x,y])=>[(left+right)/2+(x-cx)*scale,(bottom+top)/2-(y-cy)*scale];
  const origin=project([0,0]);
  let axes='';
  for(const x of ticks(cx-dx,cx+dx,right-left)){
    const px=project([x,0])[0];
    axes+=line([px,top],[px,bottom],x===0?'#718f94':'#e1e9e8')+svgText([px,bottom+17],x);
  }
  for(const y of ticks(cy-dy,cy+dy,bottom-top,46)){
    const py=project([0,y])[1];
    axes+=line([left,py],[right,py],y===0?'#718f94':'#e1e9e8')+svgText([left-7,py+4],y,'#526e73',12,'end');
  }
  axes+=svgText([left-3,13],symmetric?'ΔY · mm':'X · mm');
  axes+=svgText([(left+right)/2,height-4],symmetric?'ΔX · mm':'Y · mm');
  return {axes, project, scale, origin};
}
function xyChart(cut, contacts, rows, selected, error=false) {
  const bars=cut?.spans ?? [], step=cut?.step ?? 1;
  const points=[], screen=([x,y])=>[y,x];
  for(const [i,j,n] of bars) points.push([j*step,i*step],[(j+1)*step,(i+n)*step]);
  for(const r of [...contacts,...rows]) if(r.xy_mm) points.push(screen(r.xy_mm));
  if(error) for(const r of rows) points.push(screen(r.measured_xy_mm));
  const {axes,project,scale}=plane(points,620,412);
  const paths=['',''];
  for(const [i,j,n,k] of bars){
    const [x,y]=project([j*step,(i+n)*step]);
    const w=scale*step;
    paths[k]+=`M${x.toFixed(3)},${y.toFixed(3)}h${w.toFixed(3)}v${(w*n).toFixed(3)}h-${w.toFixed(3)}Z`;
  }
  let svg=axes+paths.map((p,i)=>p ? `<path d="${p}" shape-rendering="crispEdges" fill="${i?'#84b5d3':'#d3e0e1'}"/>`:'').join('');
  const hit=[];
  const radius=clamp((cut?.spacing ?? 4)*scale*.36,2.3,4.8);
  for(const c of contacts){
    const p=project(screen(c.xy_mm));
    svg+=circle(p,radius*.76,'#fff','#516f79',1.1);
    hit.push({p,r:c});
  }
  if(error && rows.length){
    const p=project(screen(rows[0].measured_xy_mm));
    svg+=circle(p,8,'none','#203e84',2);
  }
  for(const r of rows){
    if(!r.xy_mm) continue;
    const p=project(screen(r.xy_mm));
    svg+=circle(p,error?4.6:radius,palette[tag(r)],'#fff',1.1);
    hit.push({p,r});
  }
  if(selected?.xy_mm){
    const p=project(screen(selected.xy_mm));
    svg+=circle(p,8.2,'none','#153435',1.8);
  }
  if(!points.length) svg+=svgText([335,196],'—','#4e7476',22);
  return {svg,hit};
}
function cloud(cuts) {
  return cuts.filter(c=>c.d%5===0).map(c=>{
    const stride=Math.max(1,Math.ceil(c.q.length/320));
    return {d:c.d,q:c.q.filter((_,i)=>i%stride===0)};
  });
}
function spaceChart(background,cut,d,selection,view) {
  if(view.slice && cut){
    const q=cut.q.map(([x,y])=>[x+.5,y+.5]);
    const {axes,project}=plane([...q,...cut.v],590,412);
    let out=axes.replaceAll('#e1e9e8','#2c5059').replaceAll('#526e73','#b8d6df')
      .replace('X · mm','q₄ · °').replace('Y · mm','q₃ · °');
    out+=q.map(p=>circle(project(p),1.7,'#61e0cf','none')).join('');
    out+=`<polygon points="${cut.v.map(project).join(' ')}" fill="#f7c66f" fill-opacity=".08" stroke="#f7c66f" stroke-width="2"/>`;
    for(const c of cut.contact) if(c.rank===0) out+=circle(project(c.q_deg),2.6,'#f7c66f','#14343b',.8);
    if(selection?.q_deg) out+=circle(project(selection.q_deg),5,'white','#052e36',1.5);
    return out;
  }
  const {yaw,pitch,zoom}=view;
  const ca=Math.cos(yaw),sa=Math.sin(yaw),cb=Math.cos(pitch),sb=Math.sin(pitch);
  const project=(x,y,z)=>{
    const u=(x+55)*2.02,v=(y+145)*2.35,w=(z-150)*1.24;
    return [295+zoom*(ca*u-sa*v),206+zoom*(sb*(sa*u+ca*v)-cb*w)];
  };
  const p=([x,y],z=d)=>project(x,y,z);
  const box=[[-110,-180],[0,-180],[0,-110],[-110,-110]];
  let out='';
  for(const z of [50,100,150,200,250]){
    box.forEach((a,i)=>{out+=line(p(a,z),p(box[(i+1)%4],z),'#294952');});
  }
  for(const a of box) out+=line(p(a,50),p(a,250),'#355b62');
  const scatter=(c,active)=>{
    const path=c.q.map(([x,y])=>{
      const t=project(x+.5,y+.5,c.d);
      return 'M'+t[0].toFixed(1)+','+t[1].toFixed(1)+'h.1';
    }).join('');
    return `<path d="${path}" fill="none" stroke="${active?'#61e0cf':'#82b2c9'}" stroke-opacity="${active?1:.39}" stroke-width="${active?2.8:1.75}" stroke-linecap="round"/>`;
  };
  for(const c of background) if(c.d!==d) out+=scatter(c,false);
  if(cut) {
    out+=`<polygon points="${box.map(q=>p(q)).join(' ')}" fill="#056f70" fill-opacity=".14" stroke="#45aaab"/>`;
    out+=scatter(cut,true);
    const a=cut.v.map(q=>p(q));
    out+=`<polygon points="${a.join(' ')}" fill="none" stroke="#f7c66f" stroke-width="1.8"/>`;
    for(const q of a) out+=circle(q,3,'#fbd082','#4f472c');
  }
  if(selection?.q_deg) out+=circle(p(selection.q_deg),5,'#fff','#052e36',1.5);
  const origin=box[0],label='#cbe5e9';
  for(const [corner,z,name] of [[box[1],50,'q₃ 0°'],[box[3],50,'q₄ −110°'],[origin,250,'D 250']]) {
    const a=p(corner,z);
    out+=line(p(origin,50),a,'#9fc3ca',1.2);
    if(z!==250 || d<238){
      const side=a[0]>=295?1:-1;
      out+=svgText([a[0]+side*12,a[1]+(a[1]>295?15:-9)],name,label,13,side>0?'start':'end');
    }
  }
  const base=p(origin,50);
  out+=svgText([base[0]-6,base[1]+20],'−110° / −180° / 50',label,12,'end');
  const marker=p(origin,d);
  out+=circle(marker,4,'#61e0cf','#193a40',1.1)+svgText([marker[0]-9,marker[1]+4],'D '+diameterLabel(d),'#93f8e2',13,'end');
  return out;
}
function captureChart(rows,selected) {
  const {axes,project}=plane(rows.map(r=>[r.dx,r.dy]),520,350,true);
  let svg=axes;
  const hit=[];
  for(const r of rows) {
    const p=project([r.dx,r.dy]);
    svg+=circle(p,5,palette[tag(r)],'#fff');
    hit.push({p,r});
  }
  if(selected && rows.includes(selected)) svg+=circle(project([selected.dx,selected.dy]),8,'none','#103436',2);
  return {svg,hit};
}
function start(data) {
  const cuts=data.cuts, byD=new Map(cuts.map(c=>[c.d,c]));
  const background=cloud(cuts);
  const rows=data.rows.map(r=>datum(data.fields,r));
  for(const [index,method] of data.controlViews??[]){
    const source=rows[index];
    rows.push({...source,split:'control',method,aliasOf:source.method});
  }
  for(const c of cuts) c.contact=c.contact.map(row=>datum(data.contactFields,row));
  const viewDefaults={yaw:-.72,pitch:.49,zoom:1.01,slice:false};
  const view={...viewDefaults};
  const state={d:100,ds:[],selected:null,rows:[],contacts:[],cut:null,xy:[],capture:[],page:0};
  function options(id, keys, label=String, value=$(id).value){
    const c=$(id);
    c.replaceChildren(...keys.map(k=>new Option(label(k),String(k))));
    if(keys.some(k=>String(k)===String(value))) c.value=String(value);
    c.disabled=keys.length<2;
  }
  const at=id=>$(id).value;
  const tolerance=()=>at('split')==='tolerance';
  const pageSize=12;
  const splits=unique(['nominal','boundary','blind','tolerance','control','development',...rows.map(r=>r.split)]).filter(s=>rows.some(r=>r.split===s));
  options('split',[...splits,'geometry'],k=>names[k]??k);
  $('meta').textContent=`${cuts.length}개 정수 직경 · 입력 ${data.rows.length.toLocaleString()}건`;
  $('hashes').innerHTML=Object.entries(data.hashes).filter(([,v])=>v)
    .map(([k,v])=>`<div>${escapeHTML(k)} <code>${escapeHTML(v)}</code></div>`).join('');
  function filtered() {
    return rows.filter(r=>r.split===at('split') && body(r)===at('body') && matchRank(r,at('rank')));
  }
  function filterMethods(){
    const methods=unique(filtered().map(r=>r.method));
    options('method',methods.length?methods:[''],m=>m||'—');
  }
  function filterBody(){
    const group=rows.filter(r=>r.split===at('split'));
    const choices=unique(group.map(body));
    options('body',choices.length?choices:[''],k=>bodies[k]??'—');
    const extra=group.some(r=>r.rank>0);
    $('rank').value=at('split')==='blind'&&extra?'all':'0';
    $('rank').disabled=at('split')!=='geometry'&&!extra;
    filterMethods();
  }
  function updateSliders(nearest) {
    const measured=numbers(filtered().filter(r=>r.method===at('method')).map(trialD));
    $('tested').disabled=!measured.length;
    if(!measured.length) $('tested').checked=false;
    const ds=$('tested').checked?measured:numbers([...measured,...byD.keys()]);
    state.ds=ds;
    const close=nearest && measured.length ? measured : ds;
    if(!close.includes(state.d)) state.d=close.reduce((a,b)=>Math.abs(b-state.d)<Math.abs(a-state.d)?b:a);
    $('slider').max=ds.length-1;
    $('slider').disabled=ds.length<2;
    options('jump',ds,d=>'D'+diameterLabel(d),state.d);
    const ticks=unique(Array.from({length:5},(_,i)=>ds[Math.round(i*(ds.length-1)/4)]));
    $('ticks').replaceChildren(...ticks.map(d=>{const e=document.createElement('span');e.textContent=diameterLabel(d);return e;}));
    updateDiameter();
    matrix();
  }
  function updateDiameter() {
    const d=state.d,i=state.ds.indexOf(d);
    $('dLabel').textContent=tolerance()?'추정 직경':'원기둥 직경';
    $('diameter').textContent=diameterLabel(d);$('slider').value=i;$('jump').value=d;
    $('slider').setAttribute('aria-valuetext',diameterLabel(d)+' mm');
    $('prevD').disabled=i===0;$('nextD').disabled=i===state.ds.length-1;
    const cut=byD.get(d);
    state.cut=cut;
    $('slice').disabled=!cut;
    state.contacts=(cut?.contact ?? []).filter(c=>matchRank(c,at('rank')));
    const chosen=filtered().filter(r=>r.method===at('method') && trialD(r)===d);
    if(at('split')==='control') chosen.sort((a,b)=>a.point-b.point);
    $('tolerance').hidden=!tolerance();
    if(tolerance()){
      const choices=new Map(chosen.map(r=>[targetKey(r),'#'+labelPoint(r)+' · '+xyLabel(r.measured_xy_mm,1)]));
      options('target',[...choices.keys()],k=>choices.get(k));
      const deltas=numbers(chosen.filter(r=>targetKey(r)===at('target')).map(r=>r.dD));
      options('errorD',deltas,k=>(k>0?'+':'')+fmt(k)+' mm',at('errorD')||'0');
    }
    state.rows=chosen.filter(r=>!tolerance() || (targetKey(r)===at('target') && r.dD===Number(at('errorD'))));
    state.selected=state.rows[0] ?? state.contacts[0] ?? null;
    state.page=0;
    const count=counts(state.rows);
    const stat=(name,value,sub)=>`<div class="stat"><small>${name}</small><b>${value}</b><small>${sub}</small></div>`;
    const area=(value)=>fmt(value,4)+'<small>mm²</small>';
    const fraction=cut?fmt(cut.covered/cut.area*100,1)+'%':'—';
    $('stats').innerHTML=stat('기하 유효 면적',cut?area(cut.area):'—',cut?'유효 q 셀 '+cut.qArea+' deg²':'해당 직경의 래스터 없음')+
      stat('삼각형 내부 XY',cut?area(cut.covered):'—',cut?'검출 면적의 '+fraction:'기하 추정 생략')+
      stat('5초 유지 / 측정',count.measured?count.held+' / '+count.measured:'—',
           count.missing?'미측정 '+count.missing+'건 별도':state.rows.length?(tolerance()?'선택한 오차 시험':'선택한 시험 조건'):'물리 측정 없음')+
      stat('유지·몸체·시작 간격 충족',count.measured?count.ok+' / '+count.measured:'—',
           count.measured?'몸체 초과 '+count.abort+'건 · 초기 겹침 '+count.overlap+'건':'선택 조건에 해당하는 결과 없음');
    $('resolution').textContent=cut?fmt(cut.step)+' mm 격자':'물리 좌표만 표시';
    $('spaceLabel').textContent=cut?'명목 최소 간격 '+fmt(cut.spacing,3)+' mm':'해당 단면 미측정';
    $('records').hidden=!state.rows.length;
    $('heat').hidden=at('split')==='geometry';
    for(const button of $('matrix').querySelectorAll('button')) {
      button.classList.toggle('chosen',Number(button.dataset.d)===d && button.dataset.method===at('method'));
    }
    renderCurrent();
  }
  function renderCurrent() {
    const {rows,selected,cut,contacts,d}=state;
    const xy=xyChart(cut,contacts,rows,selected,tolerance());
    $('xy').innerHTML=xy.svg;
    state.xy=xy.hit;
    $('space').innerHTML=spaceChart(background,cut,d,selected,view);
    $('slice').textContent=view.slice && cut?'3D 보기':'선택 단면 확대';
    if(tolerance()){
      const frame=captureChart(rows,selected);
      $('capture').innerHTML=frame.svg;
      state.capture=frame.hit;
      const n=counts(rows);
      $('captureInfo').textContent=rows.length?
        `추정 중심 (${xyLabel(rows[0].measured_xy_mm)}) mm · 실제 D${diameterLabel(rows[0].diameter_mm)} · 전체 기준 충족 ${n.ok}/${n.measured} · 초기 투영 겹침 ${n.overlap}건 · 미측정 ${n.missing}건`:'이 조건의 오차 측정이 없습니다.';
    }
    const isReplay=rows.includes(selected);
    const contact=isReplay?contacts.find(c=>selected.q_deg && c.point===selected.point &&
       c.rank===(selected.rank??0) && Math.hypot(...c.q_deg.map((x,i)=>x-selected.q_deg[i]))<1e-6):selected;
    $('focusTitle').textContent=selected?(isReplay?'물리 입력 ':'기하 표본 ')+'#'+labelPoint(selected):'선택한 접촉해';
    $('backPoint').disabled=$('nextPoint').disabled=(isReplay?rows:contacts).length<2;
    const field=(a,b)=>`<div><small>${a}</small><b>${escapeHTML(b)}</b></div>`;
    $('focusBody').innerHTML=selected?(
      field('판정',isReplay?reason(selected):'기하 표본만 선택됨')+
      (isReplay && selected.aliasOf?field('같은 명령의 재생 출처',selected.aliasOf):'')+
      (isReplay && selected.initial_gap_mm!=null?field('초기 투영 간격 (mm)',fmt(selected.initial_gap_mm,3)):'')+
      field('실제 X, Y (mm)',xyLabel(selected.xy_mm,3))+
      field('목표 q₃, q₄ (°)',xyLabel(selected.q_deg,3))+
      field('접촉 분기',(selected.feature??contact?.feature??'—')+' '+(selected.root??contact?.root??''))+
      field('요구 μ',fmt(contact?.mu_min,4))+field('q₄ 조임 여유 (°)',fmt(contact?.q4_room_deg,3))+
      field('준비 여유 (mm)',fmt(contact?.preparation_margin_mm,3))+
      field('회전 여유 (mm)',fmt(contact?.protected_gap_bound_mm,3))+
      (cut?.step<1?field('1 mm 격자 내부 / 전체',cut.coarse[1]+' / '+cut.coarse[0]+' mm²'):'')
    ):'이 조건에서 선택할 기하 표본이나 시험점이 없습니다.';
    table();
  }
  function matrix(){
    const all=filtered(), cols=numbers(all.map(trialD));
    const groups=new Map();
    for(const r of all){
      if(!groups.has(r.method)) groups.set(r.method,new Map());
      const a=groups.get(r.method),d=trialD(r);
      if(!a.has(d)) a.set(d,[]);
      a.get(d).push(r);
    }
    $('matrixNote').textContent=(tolerance()?'전체 추정 위치와 모든 오차를 합친 추정 직경별 결과입니다. ':'')+
      (at('split')==='control'?'같은 명령은 한 번 재생해 각 방법에 표시했습니다. 방법별 수를 합산하지 마세요. ':'')+
      '5초 유지·몸체·시작 간격 기준 충족 수 / 실제 측정 수입니다. 회색 칸은 결과가 없습니다. 셀을 선택하면 위 지도에 반영됩니다.';
    let html='<table><thead><tr><th>동작</th>'+cols.map(d=>'<th>D'+diameterLabel(d)+'</th>').join('')+'</tr></thead><tbody>';
    for(const [method,m] of groups) {
      html+='<tr><th>'+escapeHTML(method)+'</th>';
      for(const d of cols) {
        const n=counts(m.get(d)??[]),frac=n.ok/n.measured;
        const color=!n.measured?'#edf1f1':frac===1?'#b2e6d5':frac===0?'#fcc8bb':frac>=.8?'#d8ebe5':'#fae6c3';
        const label=!n.measured?'—':n.ok+'/'+n.measured;
        const chosen=state.d===d && method===at('method')?'chosen':'';
        html+=`<td><button class="${chosen}" data-method="${escapeHTML(method)}" data-d="${d}" style="background:${color}" title="유지 ${n.held} · 몸체 기준 초과 ${n.abort} · 초기 겹침 ${n.overlap} · 미측정 ${n.missing}" ${m.has(d)?'':'disabled'}>${label}</button></td>`;
      }
      html+='</tr>';
    }
    $('matrix').innerHTML=html+'</tbody></table>';
  }
  function table(){
    const r=state.rows,i=state.page*pageSize;
    $('list').innerHTML=r.slice(i,i+pageSize).map((a,j)=>{
      const values=[a.diameter_mm,...(a.xy_mm??[null,null]),...(a.q_deg??[null,null]),a.dx,a.dy,a.dD,a.hold_s,a.slip_mm];
      return `<tr class="${state.selected===a?'chosen':''}" data-index="${j+i}"><td><button>#${escapeHTML(labelPoint(a))}</button></td>`+
        values.map((v,k)=>'<td>'+fmt(v,k===0?4:3)+'</td>').join('')+`<td class="${tag(a)}">${escapeHTML(reason(a))}</td></tr>`;
    }).join('');
    $('back').disabled=state.page<=0;$('more').disabled=i+pageSize>=r.length;
    $('range').textContent=`${i+1}–${Math.min(i+pageSize,r.length)} / ${r.length}건`;
    const why=new Map();
    for(const a of r) if(tag(a)!=='ok') why.set(reason(a),(why.get(reason(a))??0)+1);
    $('reasons').textContent=[...why].map(([k,v])=>k+' '+v+'건').join(' · ');
  }
  function select(r){
    state.selected=r;
    if(state.rows.includes(r)) state.page=Math.floor(state.rows.indexOf(r)/pageSize);
    renderCurrent();
  }
  function nextPoint(step){
    const visible=state.rows.includes(state.selected)?state.rows:state.contacts;
    if(visible.length) select(visible[(visible.indexOf(state.selected)+step+visible.length)%visible.length]);
  }
  function nearest(id,e){
    const p=new DOMPoint(e.clientX,e.clientY).matrixTransform($(id).getScreenCTM().inverse());
    let min=14, hit;
    for(const a of state[id]) {
      const dist=Math.hypot(p.x-a.p[0],p.y-a.p[1]);
      if(dist<=min){min=dist;hit=a.r;}
    }
    if(hit)select(hit);
  }
  $('split').onchange=()=>{filterBody();updateSliders(true);};
  $('body').onchange=$('rank').onchange=()=>{filterMethods();updateSliders(true);};
  $('method').onchange=()=>updateSliders(true);
  $('tested').onchange=()=>updateSliders(false);
  $('jump').onchange=()=>{state.d=Number(at('jump'));updateDiameter();};
  $('target').onchange=$('errorD').onchange=updateDiameter;
  $('slider').oninput=()=>{state.d=state.ds[Number(at('slider'))];updateDiameter();};
  for(const [id,step] of [['prevD',-1],['nextD',1]]){
    $(id).onclick=()=>{state.d=state.ds[clamp(state.ds.indexOf(state.d)+step,0,state.ds.length-1)];updateDiameter();};
  }
  $('matrix').onclick=e=>{
    const cell=e.target.closest('button');
    if(!cell || cell.disabled)return;
    $('method').value=cell.dataset.method;state.d=Number(cell.dataset.d);updateSliders(false);
    $('stats').scrollIntoView({block:'start'});
  };
  $('back').onclick=()=>{state.page--;table();};
  $('more').onclick=()=>{state.page++;table();};
  $('list').onclick=e=>{
    const tr=e.target.closest('tr');if(tr)select(state.rows[Number(tr.dataset.index)]);
  };
  $('backPoint').onclick=()=>nextPoint(-1);
  $('nextPoint').onclick=()=>nextPoint(1);
  for(const id of ['xy','capture']){
    $(id).onclick=e=>nearest(id,e);
    $(id).onkeydown=e=>{
      if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();nextPoint(e.key==='ArrowLeft'?-1:1);}
    };
  }
  const space=$('space');
  let drag=null,pending=false;
  function orbit(x=0,y=0,zoom=1){
    if(view.slice) return;
    view.yaw+=x;view.pitch=clamp(view.pitch+y,.08,1.52);view.zoom=clamp(view.zoom*zoom,.65,3);
    if(!pending)requestAnimationFrame(()=>{
      pending=false;space.innerHTML=spaceChart(background,state.cut,state.d,state.selected,view);
    });
    pending=true;
  }
  space.onpointerdown=e=>{space.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];};
  space.onpointermove=e=>{
    if(drag){orbit((e.clientX-drag[0])*.009,(e.clientY-drag[1])*.009);drag=[e.clientX,e.clientY];}
  };
  space.onpointerup=space.onpointercancel=space.onlostpointercapture=()=>{drag=null;};
  space.addEventListener('wheel',e=>{e.preventDefault();orbit(0,0,Math.exp(-.001*e.deltaY));},{passive:false});
  space.onkeydown=e=>{
    const keys={ArrowLeft:[-.15],ArrowRight:[.15],ArrowDown:[0,.1],ArrowUp:[0,-.1],'+':[0,0,1.1],'-':[0,0,.9]};
    if(Object.hasOwn(keys,e.key)){e.preventDefault();orbit(...keys[e.key]);}
  };
  $('slice').onclick=()=>{view.slice=!view.slice;renderCurrent();};
  $('reset').onclick=()=>{Object.assign(view,viewDefaults);renderCurrent();};
  filterBody();
  updateSliders(true);
}
if(typeof document!=='undefined') start(JSON.parse($('data').textContent));
