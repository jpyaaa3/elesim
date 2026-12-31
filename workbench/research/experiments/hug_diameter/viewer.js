'use strict';
const el = id => document.getElementById(id);
const {cuts, anchors, rows, layers, qStep, mu} = JSON.parse(el('data').textContent);
const unique = values => [...new Set(values)];
const numeric = values => unique(values).sort((a,b) => a-b);
const diameters = cuts.map(c => c.d);
const options = (id, keys, label, selected = el(id).value) => {
  const control = el(id);
  control.replaceChildren(...keys.map(k => new Option(label(k), k)));
  if (keys.some(k => String(k) === selected)) control.value = selected;
};
const methods = {
  fixed_xy:'동일 XY · D100 고정', nearest:'최근접 직경', d100:'D100 재사용',
  same_q:'동일 q 보간', chart:'변형 좌표 · 절대 시간', phase:'변형 좌표 · 이벤트 정렬',
  steady:'유지 중 롤·q₃ 안정화', square:'접촉 시 롤 정렬', brace:'들기 중 q₃ 보정', q3_only:'유지 중 q₃만 안정화',
  roll_only:'유지 중 롤만 안정화', tie_upper:'최근접 동률 · 상한 선택', d150:'D150 재사용',
  cap:'q₄ 제한', offset:'배치 오차', D100:'D100 원본', raw:'D100 원본',
  relief:'D100 · 굽힘 완화', open:'D100 · 더 열기', soft:'D100 · 약한 조임',
  shallow:'D100 · 더 열고 약한 조임', tight:'D100 · 강한 조임'
};
const splits = {A:'A · 재사용', closure:'q₄ 제한 대조', development:'개발', dev:'개발 대조',
                test:'1차 시험', blind:'추가 블라인드', followup:'유지 보정 후속', corrected:'접촉 보정 개발',
                deflection:'들기 보정 개발', confirmation:'접촉 보정 별도 시험', braceCheck:'들기 보정 별도 시험',
                extension:'D150 확장 시험', tolerance:'오차 허용도'};
const regions = {tight:'100–150', extended:'150–200', direct:'100–200 직결'};
// Two successive confirmation studies share the raw split and directory.
// Keep the controls with the correction that was evaluated at that diameter.
const braceDiameters = new Set(rows.filter(r => r.cohort === 'confirmation' && r.method === 'brace')
  .map(r => r.diameter_mm));
const splitOf = r => {
  const key = r.cohort === 'confirmation' && braceDiameters.has(r.diameter_mm)
    ? 'braceCheck' : r.cohort ?? r.split;
  return key + (r.region ? '/' + r.region : '');
};
const splitLabel = key => {
  const [split,region] = key.split('/');
  return (splits[split] ?? split) + (region ? ' · ' + regions[region] : '');
};
const reasons = {
  no_contact_solution:'유효 접촉해 없음', preparation:'준비 동작 제외',
  'Missing or disconnected q4 support at a vertex':'꼭짓점 q₄ 구간이 없거나 분리됨',
  outside_lower_triangle:'하한 직경의 삼각형 밖', outside_upper_triangle:'상한 직경의 삼각형 밖',
  outside_chart_triangle:'평가 삼각형 밖', outside_diameter_interval:'직경 범위 밖',
  tracking_error:'추종 오차', physical_fault:'물리 오류', timeout:'시간 초과', success:'성공',
  missing_replay:'결과 누락'
};
const layerLabels = {
  d100:'D100 삼각형', study:'평가 삼각형 · 구간별', direct:'100–200 직결 후보',
  maximum:'직경별 면적 최적화', transported:'초기 선형 후보'
};
function nameOf(key) {
  if (key === 'same_q' && el('split').value === 'A') return '동일 q · XY 재계산';
  const transfer = /^d150-q([\d.]+)-p([\d.]+)$/.exec(key);
  if (transfer) return 'D150 · q₃ −' + transfer[1] + '° · 조임 ' + transfer[2] + '°';
  const match = /^upper-(\d+)-(\d+)$/.exec(key);
  if (match) return '롤 지연 · ' + (Number(match[1])/100).toFixed(2) + '°/mm · ' + Number(match[2]) + '%';
  return methods[key] ?? key;
}
const reasonOf = r => reasons[r.reason] ?? r.reason ?? '—';
const rankOf = r => r.rank > 0 ? '추가해' : '기본';
const bodyOf = r => r.free ? '자유' : '고정';
const layerOf = c => c.layers[el('layer').value];
const poseD = r => r.method === 'fixed_xy' || r.split === 'closure' ? 100 :
  r.estimated_diameter_mm ?? r.diameter_mm;
const foldName = key => ({train:'모델 학습', holdout:'모델 검증', all:'전체'})[key] ?? key;
const offsetOf = r => r.radius_mm == null && r.diameter_error_mm == null ? '명목'
  : 'r ' + (r.radius_mm ?? 0) + ' · ΔD ' + (r.diameter_error_mm ?? 0);
const offsets = list => unique([...list].sort((a,b) =>
  (a.diameter_error_mm ?? 0)-(b.diameter_error_mm ?? 0) ||
  (a.radius_mm ?? 0)-(b.radius_mm ?? 0)).map(offsetOf));
const current = () => cuts[el('slider').valueAsNumber];
const pct = v => (100*v).toFixed(1) + '%';
const pair = values => values?.map(v => v.toFixed(2)).join(', ') ?? '—';
const sec = v => v == null ? '—' : v.toFixed(2) + ' s';
const tones = {ok:'#43dfb7', fail:'#ff806c', skip:'#f9c260', missing:'#e9f0f6'};
const statusOf = r => r.success == null ? (r.reason === 'missing_replay' ? 'missing' : 'skip')
                                       : r.success ? 'ok' : 'fail';

// Show two earlier controls beside the follow-up conditions. These references
// are matched by actual target and recorded only once in the study.
const targetOf = r => JSON.stringify([r.region,r.free,r.diameter_mm,r.point,r.rank ?? 0,r.q_deg,r.xy_mm]);
const followup = new Set(rows.filter(r => r.split === 'followup').map(targetOf));
const controls = rows.filter(r => r.split === 'test' && ['phase','nearest'].includes(r.method) &&
  followup.has(targetOf(r)));

function counts(list) {
  const c = {ok:0, fail:0, skip:0, missing:0, abort:0, monitored:0};
  for (const r of list) {
    c[statusOf(r)]++;
    if (r.free && r.success != null && r.would_abort != null) {
      c.monitored++;
      if (r.would_abort) c.abort++;
    }
  }
  c.replayed = c.ok + c.fail;
  c.rate = c.replayed ? pct(c.ok/c.replayed) : '—';
  return c;
}

function summary(list) {
  const c = counts(list);
  return '대상 ' + list.length + ' · 성공 ' + c.ok + ' / 재생 ' + c.replayed +
    ' (' + c.rate + ')\n물리 실패 ' + c.fail + ' · 미지원 ' + c.skip + ' · 누락 ' + c.missing +
    (c.monitored ? '\nPilot 중단 기준 초과 ' + c.abort + ' / 감시 ' + c.monitored : '');
}

function contact(r) {
  return (r.feature ?? '') + (r.root != null ? ' (' + r.root + ')' : '') +
    (r.mu_min != null ? ' μ ' + r.mu_min.toFixed(3) : '');
}

function describe(r) {
  return 'D' + r.diameter_mm + ' · #' + r.point + ' · ' + nameOf(r.method) + '\n' +
    reasonOf(r) + (r.fault ? ' · ' + r.fault : '') + (r.would_abort ? ' · Pilot 중단 기준 초과' : '') +
    '\n실제 XY  ' + pair(r.xy_mm) + ' mm' +
    (r.estimated_diameter_mm != null ? '\n추정 D' + poseD(r) + ' · XY ' + pair(r.measured_xy_mm) + ' mm' : '') +
    '\nD' + poseD(r) + ' · q₃, q₄  ' + pair(r.q_deg) + ' °  ' + contact(r) +
    (r.grasp == null ? '' : '\n감싸기 ' + (r.grasp ? '성공' : '실패') + ' · 들어올림 ' + (r.lift ? '성공' : '미달')) +
    (r.duration_s != null ? '\n재생 ' + sec(r.duration_s) + ' · 최장 유지 ' + sec(r.best_hold_s) : '') +
    (offsetOf(r) === '명목' ? '' : '\n' + offsetOf(r) + ' mm · ' + angleOf(r)) +
    (r.model_split ? ' · ' + foldName(r.model_split) : '');
}

const tip = el('tip');
function tooltip(event, text) {
  tip.hidden = !text;
  if (!text) return;
  tip.textContent = text;
  tip.style.left = Math.max(4, Math.min(event.clientX + 12, innerWidth - tip.offsetWidth - 8)) + 'px';
  tip.style.top = Math.max(4, Math.min(event.clientY + 12, innerHeight - tip.offsetHeight - 8)) + 'px';
}
document.addEventListener('scroll', () => tip.hidden = true, true);

const node = (parent, tag, text = '') => {
  const child = document.createElement(tag);
  child.textContent = text;
  parent.append(child);
  return child;
};

function addControl(id, title) {
  const label = node(document.querySelector('nav'),'label',title);
  node(label,'select').id = id;
  return label;
}
const foldLabel = addControl('fold','오차 모델 표본');
const directionLabel = addControl('direction','XY 오차 방향');
const pairsPanel = node(el('comparison').parentElement,'div');
const pairTitle = node(pairsPanel,'p');
const pairGrid = node(pairsPanel,'div');
pairGrid.id = 'paired';
pairGrid.className = 'scroll';

function table(id, columns) {
  el(id).replaceChildren();
  const t = node(el(id), 'table');
  const header = node(node(t, 'thead'), 'tr');
  for (const text of columns) node(header, 'th', text).scope = 'col';
  return node(t, 'tbody');
}

function heatColor(c) {
  if (!c.replayed) return c.skip ? '#754d18' : '#36445a';
  return ['#a33b42','#934539','#605368','#366163','#096857'][Math.floor(4*c.ok/c.replayed)];
}

// A blank cell has no requested samples, a brown cell has unsupported cases.
// The reported fraction is conditional on replay, so retain both counts.
function heatmap(id, list, columns, group, keys, keyOf, title, label, select, reasonMode = false) {
  const headings = columns.map(c => id !== 'tolerance' && anchors[c] ? c + ' (학습)' : c);
  const body = table(id, [title, ...headings]);
  const buckets = new Map(keys.map(k => [k,new Map()]));
  for (const r of list) {
    const line = buckets.get(keyOf(r)), column = group(r);
    if (!line.has(column)) line.set(column, []);
    line.get(column).push(r);
  }
  for (const key of keys) {
    const tr = node(body,'tr');
    node(tr,'th',label(key)).scope = 'row';
    for (const column of columns) {
      const cell = node(tr,'td');
      const bin = buckets.get(key).get(column);
      if (!bin) { cell.textContent = '—'; continue; }
      const c = counts(bin);
      const text = label(key) + ' · ' + column + '\n' + summary(bin);
      const button = node(cell,'button', reasonMode ? bin.length :
        c.replayed ? c.ok + '/' + c.replayed : c.skip ? '미지원' : '누락');
      if (!reasonMode) {
        node(button,'br');
        node(button,'small', (c.replayed ? c.rate + ' · ' : '') + '미지원 ' + c.skip +
          (c.missing ? ' · 누락 ' + c.missing : ''));
        if (c.monitored) {
          node(button,'br');
          node(button,'small','중단 기준 초과 ' + c.abort + '/' + c.monitored);
        }
      }
      button.style.background = heatColor(c);
      button.setAttribute('aria-label',text);
      button.onpointermove = e => tooltip(e,text);
      button.onpointerleave = () => tip.hidden = true;
      button.onclick = () => {
        tip.hidden = true;
        select(key,column);
        document.querySelector('nav').scrollIntoView({block:'start'});
      };
      button.classList.toggle('selected', id === 'comparison' && key === el('method').value && column === current().d);
    }
  }
}

let visible = [], selectedPoint;
const angleOf = r => r.angle_deg == null ? '—' : r.angle_deg + '°';
const directions = list => numeric(list.map(r => r.angle_deg).filter(a => a != null)).map(a => a + '°');

// Plot exact paired records only. One point number may have several roots in
// a run and the same number on another lattice need not have the same XY.
function paired(list) {
  pairsPanel.hidden = true;
  const sample = list.filter(r => r.diameter_mm === current().d);
  const keys = unique(sample.map(r => r.method));
  if (keys.length < 2 || sample.some(r => offsetOf(r) !== '명목')) return;
  const coordinates = new Map(), groups = new Map(keys.map(k => [k,new Map()]));
  for (const r of sample) {
    const key = r.point, pos = JSON.stringify([r.xy_mm,r.q_deg,r.rank ?? 0]);
    if (groups.get(r.method).has(key) || (coordinates.has(key) && coordinates.get(key) !== pos)) return;
    coordinates.set(key,pos);
    groups.get(r.method).set(key,r);
  }
  const points = numeric([...coordinates.keys()]);
  if (!points.length) return;
  pairsPanel.hidden = false;
  pairTitle.textContent = 'D' + current().d + ' · 동일 격자점별 판정 · 칸을 선택하면 지도에서 해당 지점을 강조합니다.';
  const body = table('paired',['방법 / 지점',...points]);
  for (const [method,group] of groups) {
    const tr = node(body,'tr');
    node(tr,'th',nameOf(method)).scope = 'row';
    for (const point of points) {
      const cell = node(tr,'td'), r = group.get(point);
      if (!r) { cell.textContent = '—'; continue; }
      const key = statusOf(r);
      const button = node(cell,'button',({ok:'●',fail:'✕',skip:'△',missing:'○'})[key]);
      button.style.minWidth = '22px';
      button.style.padding = '6px 2px';
      button.style.color = tones[key];
      button.style.background = {ok:'#113e3d',fail:'#542833',skip:'#47351f',missing:'#36445a'}[key];
      button.setAttribute('aria-label',describe(r));
      button.onpointermove = e => tooltip(e,describe(r));
      button.onpointerleave = () => tip.hidden = true;
      button.onclick = () => {
        tip.hidden = true;
        zoom = undefined;
        el('method').value = method;
        refresh(point);
        document.querySelector('nav').scrollIntoView({block:'start'});
      };
    }
  }
}

function maps(cohort, method) {
  const ds = numeric(cohort.map(r => r.diameter_mm));
  heatmap('comparison', cohort, ds, r => r.diameter_mm, unique(cohort.map(r => r.method)), r => r.method,
    '방법 / D (mm)', nameOf, (key,d) => { el('method').value = key; selectD(d); });
  paired(cohort);
  const failures = method.filter(r => !r.success);
  el('why').textContent = nameOf(el('method').value) + ' · ' +
    (failures.length ? '같은 사유의 표본 수입니다. 물리 실패와 미지원, 누락을 분리했습니다.' : '선택한 조건에 기록된 실패와 미지원이 없습니다.');
  heatmap('reasons', failures, ds, r => r.diameter_mm, unique(failures.map(reasonOf)), reasonOf,
    '사유 / D (mm)', k => k, (_,d) => selectD(d), true);
  el('reasons').hidden = !failures.length;
  const trials = method.filter(r => r.diameter_mm === current().d && offsetOf(r) !== '명목');
  const angles = directions(trials);
  if (trials.some(r => r.angle_deg == null)) angles.unshift('—');
  el('tolerance').hidden = !trials.length;
  el('condition').hidden = !trials.length;
  el('tolNote').textContent = 'D' + current().d + ' · ' + nameOf(el('method').value) + ' · ' +
    (trials.length ? '실제 직경 기준입니다. ΔD는 실제값에서 추정값을 뺀 직경 오차입니다. r는 XY 오차 반경이며 단위는 mm입니다. 방향은 +x에서 반시계 방향입니다. —는 미측정 또는 중심입니다. 경계 표본을 집중 측정해 전체 성공률로 일반화할 수 없습니다.'
                   : '해당 조건의 오차 실험이 없습니다. 빈 칸은 미측정입니다.');
  heatmap('tolerance', trials, angles, angleOf, offsets(trials), offsetOf,
    'r · ΔD / 방향', k => k, (key,angle) => {
      el('offset').value = key;
      refresh(undefined,angle);
    });
}

function details() {
  const c = counts(visible);
  el('metric').textContent = 'D' + current().d + ' · 5초 유지';
  el('rate').textContent = !visible.length ? '미측정' : c.rate;
  el('rate').className = 'hero ' + (c.fail ? 'fail' : c.ok ? 'ok' : '');
  el('ratio').textContent = '성공 ' + c.ok + ' / 물리 재생 ' + c.replayed;
  const stats = el('counts');
  stats.replaceChildren();
  function stat(k,v,style) {
    node(stats,'dt',k);
    node(stats,'dd',v).className = style ?? '';
  }
  stat('성공 / 전체 표본',c.ok + ' / ' + visible.length);
  if (c.replayed && visible.every(r => r.success == null || (r.grasp != null && r.lift != null))) {
    stat('감싸기 / 들어올림',visible.filter(r => r.grasp).length + ' / ' + visible.filter(r => r.lift).length);
  }
  stat('물리 실패',c.fail,'fail');
  stat('미지원',c.skip,'skip');
  stat('결과 누락',c.missing);
  if (el('body').value === '자유') {
    if (c.monitored) stat('중단 기준 내 성공',visible.filter(r => r.success && r.would_abort === false).length);
    stat('중단 기준 초과 / 감시',c.abort + ' / ' + c.monitored);
  }
  const cut = current(), bit = 1 << layers.indexOf(el('layer').value);
  let all = 0, hit = 0;
  for (const [a,b,,mask] of cut.runs) {
    all += b-a;
    if (mask & bit) hit += b-a;
  }
  const area = n => (n * cut.step**2).toLocaleString('ko-KR',{maximumFractionDigits:2});
  const valid = all && layerOf(cut);
  el('area').textContent = valid ? pct(hit/all) : all ? '삼각형 없음' : '면적 미측정';
  el('fraction').textContent = all ? (valid ? area(hit) + ' / ' : '유효 ') + area(all) + ' mm²' : '';
  el('resolution').textContent = (all ? cut.step + ' mm 격자' : '면적 격자 없음') + ' · 클릭 또는 Enter로 확대 / 복원';
  const missingXY = visible.filter(r => !r.xy_mm).length;
  const focus = visible.find(r => r.point === selectedPoint);
  const estimate = visible[0]?.estimated_diameter_mm;
  el('note').textContent = (missingXY ? 'XY 미정 ' + missingXY + '건은 위치 지도에서 제외했습니다. ' : '') +
    (el('split').value.startsWith('followup') ? '이벤트 정렬과 최근접 직경은 같은 좌표의 1차 시험 대조군입니다. ' : '') +
    (el('split').value.startsWith('corrected') ? '접촉 보정 개발에 사용한 별도 재생입니다. ' : '') +
    (el('split').value.startsWith('confirmation') ? '접촉 보정 후 별도로 시험한 직경입니다. ' : '') +
    (el('split').value.startsWith('deflection') ? '들기 보정 개발에 사용한 별도 재생입니다. ' : '') +
    (el('split').value.startsWith('braceCheck') ? '들기 보정 후 별도로 시험한 직경입니다. ' : '') +
    (el('split').value.startsWith('extension') ? 'D165 개발 결과로 선택한 D150 보정법을 더 촘촘한 격자에서 평가했습니다. ' : '') +
    (anchors[cut.d] ? '학습 직경 D' + cut.d + '입니다. ' : '') +
    (el('method').value === 'fixed_xy' || el('split').value === 'closure' ? '동일 XY 대조의 q는 D100의 원래 각도입니다. ' : '') +
    (estimate != null ? 'q는 추정 D' + estimate + '의 명령 기준이며 XY 지도에는 실제 배치점을 표시합니다. ' +
      offsetOf(visible[0]) + ' mm · ' + (el('direction').value === 'all' ? '모든 방향' : el('direction').value) + '. ' : '') +
    (focus ? '선택 지점 #' + focus.point + ' · XY ' + pair(focus.xy_mm) + ' mm · ' + reasonOf(focus) + '. ' : '') +
    (el('method').value.startsWith('upper-') ? '롤 지연의 수치는 q₃ 조정 기울기와 q₄ 추가 조임 비율입니다. ' : '') +
    (el('method').value.startsWith('d150-q') ? '방법에 표시된 각도는 들어올릴 때의 q₃ 목표와 q₄ 추가 조임량입니다. ' : '') +
    (el('body').value === '자유' ? '주황색 고리는 Pilot 중단 기준 초과입니다. 이후 재생한 물리 성공도 포함합니다. ' : '') +
    '점에 포인터를 올리면 좌표와 판정을 볼 수 있습니다. 기하 면적은 선택한 삼각형 기준이며 보간 지원 여부는 방법별로 다릅니다.';
  el('recordTitle').textContent = 'D' + cut.d + ' · 표본별 상세 결과 (' + visible.length + ')';
  const body = table('records',['번호','순위','실제 XY (mm)','참조 D','q₃, q₄ (°)','접촉해','오차 (mm)','방향','판정','최장 유지','재생','중단 초과','추정 XY (mm)','오차 모델']);
  for (const r of visible) {
    const tr = node(body,'tr');
    const values = [r.point, r.rank ?? '—', pair(r.xy_mm), poseD(r), pair(r.q_deg), contact(r), offsetOf(r),
      angleOf(r), reasonOf(r) + (r.fault ? ' · ' + r.fault : ''), sec(r.best_hold_s), sec(r.duration_s),
      !r.free || r.would_abort == null ? '—' : r.would_abort ? '예' : '아니요',
      pair(r.measured_xy_mm), foldName(r.model_split ?? '—')];
    for (const v of values) node(tr,'td',v);
  }
}

// Both views use the same markers. Order by outcome so a failed replay
// remains visible even if several reference paths share a projected point.
function canvas(id) {
  const target = el(id), width = target.clientWidth, height = target.clientHeight;
  target.width = width * devicePixelRatio;
  target.height = height * devicePixelRatio;
  const ctx = target.getContext('2d');
  ctx.scale(devicePixelRatio,devicePixelRatio);
  ctx.font = '12px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';
  const marks = [];
  function path(points, color, line = 1, fill) {
    ctx.beginPath();
    points.forEach(([x,y],i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    if (fill) {
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = line;
    ctx.stroke();
  }
  function text(label,[x,y],color = '#adc0d6') {
    const padding = ctx.measureText(label).width/2 + 1;
    ctx.fillStyle = color;
    ctx.fillText(label,Math.max(padding,Math.min(width-padding,x)),Math.max(7,Math.min(height-7,y)));
  }
  function samples(key, project) {
    const order = {missing:0, skip:1, ok:2, fail:3};
    const ordered = visible.filter(r => r[key]).sort((a,b) => order[statusOf(a)] - order[statusOf(b)]);
    for (const r of ordered) {
      const [x,y] = project(...r[key]), status = statusOf(r), color = tones[status];
      marks.push({x,y,hint:() => describe(r)});
      if (r.point === selectedPoint || r.would_abort) {
        ctx.beginPath();
        ctx.arc(x,y,r.would_abort ? 6 : 10,0,2*Math.PI);
        ctx.strokeStyle = r.would_abort ? '#ffab46' : '#fff';
        ctx.lineWidth = r.would_abort ? 1.5 : 2;
        ctx.stroke();
      }
      if (status === 'skip') {
        path([[x-4,y+3],[x+4,y+3],[x,y-4]],color,1.5,'#242f3f');
      } else if (status === 'fail') {
        for (const s of [-1,1]) {
          const slash = [[x-4,y-s*4],[x+4,y+s*4]];
          path(slash,'#131d2c',4);
          path(slash,color,2.3);
        }
      } else {
        ctx.beginPath();
        ctx.arc(x,y,3.8,0,2*Math.PI);
        ctx.strokeStyle = status === 'ok' ? '#0e2e33' : color;
        ctx.fillStyle = status === 'ok' ? color : '#17253b';
        ctx.lineWidth = 1.35;
        ctx.fill();
        ctx.stroke();
      }
    }
  }
  return {width,height,ctx,path,text,marks,samples};
}

function extent(points, axis, unit) {
  const min = Math.floor(points.reduce((v,p) => Math.min(v,p[axis]),Infinity)/unit)*unit;
  const max = Math.ceil(points.reduce((v,p) => Math.max(v,p[axis]),-Infinity)/unit)*unit;
  return [min,Math.max(min+unit,max)];
}

const xyBounds = cuts.flatMap(c => c.runs.flatMap(([a,b,y]) =>
  [[a*c.step,y*c.step],[b*c.step,(y+1)*c.step]])).concat(rows.flatMap(r => r.xy_mm ? [r.xy_mm] : []));
const xRange = extent(xyBounds,0,20), yRange = extent(xyBounds,1,20);
const [q3Range,q4Range] = [0,1].map(i => extent(cuts.flatMap(c => c.q.concat(Object.values(c.layers).flat()))
  .concat(rows.flatMap(r => r.q_deg ? [r.q_deg] : [])),i,10));
let lookupXY, lookupSpace, zoom;

function drawXY() {
  const {width:w,height:h,ctx,path,text,marks,samples} = canvas('xy');
  const cut = current(), step = cut.step;
  const [xmin,xmax] = zoom ? [zoom.x-30,zoom.x+30] : xRange;
  const [ymin,ymax] = zoom ? [zoom.y-40,zoom.y+40] : yRange;
  const scale = Math.min((w-56)/(xmax-xmin),(h-66)/(ymax-ymin));
  const left = (w-scale*(xmax-xmin))/2+10, bottom = (h+scale*(ymax-ymin))/2-3;
  const project = (x,y) => [left+(x-xmin)*scale,bottom-(y-ymin)*scale];
  const [right,top] = project(xmax,ymax);
  ctx.save();
  ctx.beginPath();
  ctx.rect(left,top,right-left,bottom-top);
  ctx.clip();
  const bit = 1 << layers.indexOf(el('layer').value);
  for (const [a,b,j,m] of cut.runs) {
    const [x,y] = project(a*step,(j+1)*step);
    ctx.fillStyle = m & bit ? '#9184f0' : '#466483';
    ctx.fillRect(Math.round(x),Math.round(y),Math.round(x+(b-a)*scale*step)-Math.round(x),
                 Math.round(y+scale*step)-Math.round(y));
  }
  for (const r of visible) {
    if (r.radius_mm && r.measured_xy_mm && r.xy_mm)
      path([project(...r.measured_xy_mm),project(...r.xy_mm)],'#edf2ff75');
  }
  samples('xy_mm',project);
  ctx.restore();
  for (let x = xmin; x <= xmax; x += scale < 1.7 ? 40 : 20) {
    const [u] = project(x,0);
    path([[u,top],[u,bottom]],'#93b2ca38');
    text(x,[u,bottom+14]);
  }
  for (let y = ymin; y <= ymax; y += zoom ? 10 : 40) {
    const [,v] = project(0,y);
    path([[left,v],[right,v]],'#93b2ca38');
    text(y,[left-21,v]);
  }
  text('x (mm)',[(left+right)/2,bottom+31]);
  text('y (mm)',[left,top-15]);
  el('xy').onclick = event => {
    if (zoom) zoom = undefined;
    else if (left <= event.offsetX && event.offsetX <= right && top <= event.offsetY && event.offsetY <= bottom) {
      zoom = {x:xmin+10*Math.round((event.offsetX-left)/(scale*10)),
              y:ymin+10*Math.round((bottom-event.offsetY)/(scale*10))};
    }
    tip.hidden = true;
    drawXY();
  };
  el('xy').onkeydown = e => {
    if (e.key === 'Enter') el('xy').onclick({offsetX:(left+right)/2,offsetY:(top+bottom)/2});
  };
  lookupXY = (x,y) => {
    if (x < left || x > right || y < top || y > bottom) return;
    const hint = nearest(marks,x,y);
    if (hint || !step) return hint;
    const i = Math.floor((xmin+(x-left)/scale)/step), j = Math.floor((ymin+(bottom-y)/scale)/step);
    const run = cut.runs.find(([a,b,k]) => k === j && a <= i && i < b);
    if (run) return '기하 유효 · XY ' + pair([(i+.5)*step,(j+.5)*step]) + ' mm' +
      (layerOf(cut) ? (run[3] & bit ? '\n삼각형 내부 해 있음' : '\n삼각형 외부') : '');
  };
}

const initial = {yaw:-.38,pitch:.79};
let view = {...initial}, drag;
function drawSpace() {
  const {width:w,height:h,ctx,path,text,marks,samples} = canvas('space');
  const requested = visible.length ? poseD(visible[0]) : current().d;
  const active = cuts.find(c => c.d === requested) ?? current(), planar = view.pitch === Math.PI/2;
  const local = active.q.concat(layerOf(active) ?? [],visible.flatMap(r => r.q_deg ? [r.q_deg] : []));
  const [q3lo,q3hi] = q3Range, [q4lo,q4hi] = planar && local.length ? extent(local,1,5) : q4Range;
  const d0 = diameters[0], d1 = diameters.at(-1);
  const {yaw,pitch} = view;
  const co = Math.cos(yaw), si = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  // Orthographic axes. The absolute rotation coefficients give exact
  // bounds of the projected box, keeping tick labels inside the canvas.
  const a = planar ? 2.1 : 2.55, b = 1.18, c = 1.10;
  const scale = Math.min((w-90)/(a*Math.abs(co)+b*Math.abs(si)),
    (h-68)/((a*Math.abs(si)+b*Math.abs(co))*sp+c*cp));
  const project = (u,v,d = active.d) => {
    const x = ((u-q3lo)/(q3hi-q3lo)-.5)*a;
    const y = ((v-q4lo)/(q4hi-q4lo)-.5)*b;
    const z = ((d-d0)/Math.max(d1-d0,1)-.5)*c;
    return [w/2 + scale*(co*x-si*y),h/2 + 3 - scale*((si*x+co*y)*sp+cp*z)];
  };
  const corners = d => [[q3lo,q4lo],[q3hi,q4lo],[q3hi,q4hi],[q3lo,q4hi]].map(q => project(...q,d));
  const floor = corners(d0), roof = corners(d1);
  if (!planar) {
    for (const [i,p] of floor.entries()) path([p,roof[i]],'#415772');
    path(roof,'#334760',1,'#0000');
  }
  path(floor,'#45617f',1,'#24385370');
  const ticks = (lo,hi,count) => {
    const step = 10*Math.ceil((hi-lo)/count/10);
    return Array.from({length:Math.floor((hi-lo)/step)+1},(_,i) => lo+i*step);
  };
  const left = co >= 0 ? q3lo : q3hi, right = co >= 0 ? q3hi : q3lo;
  const front = co >= 0 ? q4lo : q4hi;
  for (const q3 of ticks(q3lo,q3hi,4)) {
    path([project(q3,q4lo,d0),project(q3,q4hi,d0)],'#405675');
    const [x,y] = project(q3,front,d0);
    text(q3,[x,y+15]);
  }
  for (const q4 of ticks(q4lo,q4hi,3)) {
    path([project(q3lo,q4,d0),project(q3hi,q4,d0)],'#405675');
    const [x,y] = project(right,q4,d0);
    text(q4,[x+19,y]);
  }
  const [xa,ya] = project((q3lo+q3hi)/2,front,d0);
  const [xb,yb] = project(right,(q4lo+q4hi)/2,d0);
  text('q₃ (°)',[xa,ya+30],'#ecf3ff');
  text('q₄ (°)',[xb+57,yb-11],'#ecf3ff');
  if (!planar) {
    const back = si > 0 ? q4hi : q4lo;
    const [x,y] = project(left,back,d1);
    text('D (mm)',[x,y-18],'#ecf3ff');
    for (const d of ticks(d0,d1,5).slice(1)) {
      const [u,v] = project(left,back,d);
      text(d,[u-18,v]);
    }
    // Only the audited charts establish correspondence between vertex indices.
    if (['study','direct'].includes(el('layer').value)) {
      const slices = cuts.filter(layerOf);
      for (let i=0;i<3;i++)
        path(slices.map(c => project(...layerOf(c)[i],c.d)),'#afa4ffac',1.35);
    }
    for (const cut of cuts) {
      if (cut === active) continue;
      ctx.fillStyle = '#7da3ce24';
      for (const [u,v] of cut.q) {
        const [px,py] = project(u,v,cut.d);
        ctx.fillRect(px-1,py-1,2,2);
      }
      const tri = layerOf(cut);
      if (tri) path(tri.map(q => project(...q,cut.d)),'#b19bffb0',1,'#9f8eef27');
    }
  }
  path(corners(active.d),'#8aa4c5',1,'#4463902e');
  const band = [];
  ctx.fillStyle = '#7eaccd';
  for (const [u,v] of active.q) {
    const [x,y] = project(u,v);
    ctx.fillRect(x-1.15,y-1.15,2.3,2.3);
    band.push({x,y,hint:() => '기하 유효 · q₃, q₄  ' + pair([u,v]) + ' °'});
  }
  const tri = layerOf(active);
  if (tri) path(tri.map(q => project(...q)),'#c4baff',2,'#a58fff70');
  samples('q_deg',project);
  for (const [d,vertices] of Object.entries(anchors)) {
    if (planar && Number(d) !== active.d) continue;
    for (const q of vertices) {
      const [x,y] = project(...q,Number(d));
      path([[x,y-7],[x+7,y],[x,y+7],[x-7,y]],'#fff',1.5,'#0b152439');
      if (Number(d) !== active.d) marks.unshift({x,y,hint:() => '학습 대표점 · D' + d + '\n' + pair(q) + ' °'});
    }
  }
  text((active === current() ? 'D' : '참조 D') + active.d,[w-40,16],'#43dfb7');
  lookupSpace = (x,y) => nearest(marks,x,y) ?? nearest(band,x,y,5);
}

function nearest(marks,u,v,limit = 9) {
  let best;
  for (const m of marks) {
    const dist = Math.hypot(u-m.x,v-m.y);
    if (dist <= limit) { best = m; limit = dist; }
  }
  return best?.hint();
}

function refresh(point, angle) {
  selectedPoint = typeof point === 'number' ? point : undefined;
  let group = rows;
  for (const [id,key] of [['split',splitOf],['body',bodyOf],['rank',rankOf]]) {
    const keys = unique(group.map(key));
    if (id === 'rank') keys.sort();
    options(id,keys,v => id === 'split' ? splitLabel(v) : v);
    group = group.filter(r => key(r) === el(id).value);
    if (id === 'split' && group[0]?.split === 'followup')
      group = group.concat(controls.filter(r => r.region === group[0].region));
  }
  const folds = unique(group.map(r => r.model_split).filter(Boolean));
  foldLabel.hidden = !folds.length;
  options('fold',['all',...folds],foldName);
  if (el('fold').value !== 'all') group = group.filter(r => r.model_split === el('fold').value);
  const methods = unique(group.map(r => r.method));
  options('method',methods,nameOf);
  const method = group.filter(r => r.method === el('method').value);
  const chosen = method.filter(r => r.diameter_mm === current().d);
  options('offset',offsets(chosen),v => v);
  const matching = chosen.filter(r => offsetOf(r) === el('offset').value);
  const angles = directions(matching);
  directionLabel.hidden = !angles.length;
  options('direction',['all',...angles],a => a === 'all' ? '모든 방향' : a, angle);
  visible = matching.filter(r => el('direction').value === 'all' || angleOf(r) === el('direction').value);
  el('slider').setAttribute('aria-valuetext', current().d + ' mm');
  el('diameter').value = current().d;
  el('prev').disabled = current() === cuts[0];
  el('next').disabled = current() === cuts.at(-1);
  details();
  maps(group,method);
  drawXY();
  drawSpace();
}

function selectD(d) {
  el('slider').value = diameters.indexOf(d);
  refresh();
}
el('slider').max = diameters.length-1;
el('slider').oninput = refresh;
el('diameter').onchange = event => selectD(Number(event.target.value));
el('prev').onclick = () => { el('slider').stepDown(); refresh(); };
el('next').onclick = () => { el('slider').stepUp(); refresh(); };
for (const id of ['body','rank','method','layer','offset','direction','fold']) el(id).onchange = refresh;
el('split').onchange = () => {
  zoom = undefined;
  const cohort = rows.filter(r => splitOf(r) === el('split').value);
  const region = cohort[0]?.region;
  if (region) el('layer').value = region === 'direct' ? 'direct' : 'study';
  if (cohort.some(r => r.diameter_mm === current().d)) refresh();
  else selectD(cohort[0].diameter_mm);
};
options('diameter',diameters,d => d + ' mm');
options('layer',layers.filter(k => cuts.some(c => c.layers[k])),k => layerLabels[k],
  rows.some(r => r.split !== 'A') ? 'study' : 'transported');
for (const i of unique([0,1,2,3,4,5].map(k => Math.round((diameters.length-1)*k/5)))) {
  const tick = node(el('ticks'),'span',diameters[i]);
  tick.style.left = 100*i/Math.max(diameters.length-1,1) + '%';
  if (i === 0 || i === diameters.length-1) tick.className = 'major';
}
function rotate(yaw,pitch) {
  view = {yaw, pitch:Math.max(.12,Math.min(Math.PI/2,pitch))};
  drawSpace();
}
el('reset').onclick = () => rotate(initial.yaw,initial.pitch);
el('top').onclick = () => rotate(0,Math.PI/2);
el('space').onkeydown = e => {
  const move = {ArrowUp:[0,.12],ArrowDown:[0,-.12],ArrowLeft:[-.12,0],ArrowRight:[.12,0]}[e.key];
  if (move) { e.preventDefault(); rotate(view.yaw+move[0],view.pitch+move[1]); }
};
el('space').onpointerdown = e => {
  el('space').setPointerCapture(e.pointerId);
  drag = {x:e.clientX,y:e.clientY,...view};
};
el('space').onlostpointercapture = () => drag = undefined;
for (const id of ['space','xy']) {
  el(id).onpointerleave = () => tip.hidden = true;
  el(id).onpointermove = e => {
    if (drag && id === 'space') {
      tip.hidden = true;
      rotate(drag.yaw+(e.clientX-drag.x)/125,drag.pitch+(drag.y-e.clientY)/125);
    } else {
      tooltip(e,(id === 'space' ? lookupSpace : lookupXY)(e.offsetX,e.offsetY));
    }
  };
}
el('scope').textContent = diameters[0] + '–' + diameters.at(-1) + ' mm · ' +
  cuts.filter(c => c.q.length).length + '개 기하 단면 · 학습 ' + Object.keys(anchors).map(d => 'D'+d).join(', ');
el('bounds').textContent = '기하 필터 · μ 최소 요구값 ≤ ' + mu + ' · Home에서 전개까지 · q 격자 ' +
  qStep + '° · XY 면적은 각 물체 중심을 한 번만 셉니다.';
const first = rows.find(r => r.split === 'test' && r.method === 'phase' && r.diameter_mm === 125 && r.success != null) ??
  rows.find(r => r.split === 'test' && r.success != null && r.diameter_mm === 125) ??
  rows.find(r => r.split === 'test' && r.success != null) ??
  rows.find(r => r.split === 'blind' && r.success != null) ??
  rows.find(r => r.split !== 'A' && r.success != null) ?? rows.find(r => r.diameter_mm === 100) ?? rows[0];
if (first) {
  options('split',[splitOf(first)],splitLabel);
  options('body',[bodyOf(first)],v => v);
  options('method',[first.method],v => v);
  if (first.region === 'direct') el('layer').value = 'direct';
}
selectD(first?.diameter_mm ?? diameters[0]);
new ResizeObserver(() => { drawXY(); drawSpace(); }).observe(document.querySelector('.grid'));
