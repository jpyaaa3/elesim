// Run the checked-in view with the small fixture from test_viewer.py.
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const drawn = [];
const context = new Proxy({measureText:() => ({width:20})}, {
  get:(ctx,k) => ctx[k] ?? ((...args) => { if (k === 'fillRect') drawn.push(args); })
});
class Element {
  constructor(text, value='') {
    this.textContent = text;
    this.value = value;
    this.children = [];
    this.clientWidth = 480;
    this.clientHeight = 300;
    this.classList = {toggle(){}};
    this.style = {};
  }
  replaceChildren(...kids) { this.children = kids; this.value = kids[0]?.value ?? ''; }
  append(child) { this.children.push(child); }
  setAttribute(name,value) { this[name] = value; }
  getContext() { return context; }
  get valueAsNumber() { return Number(this.value); }
  set id(value) { elements.set(value,this); }
  scrollIntoView() {}
}
const elements = new Map();
function get(id) {
  if (!elements.has(id)) elements.set(id,new Element());
  return elements.get(id);
}
get('data').textContent = fs.readFileSync(0,'utf8');
get('comparison').parentElement = new Element();
const document = {addEventListener(){},createElement:() => new Element(),getElementById:get,querySelector:get};
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'), {
  document, Option:Element, devicePixelRatio:1, ResizeObserver:class { observe(){} }
});
const change = (id,k) => { get(id).value = k; get(id).onchange(); };
assert.equal(get('split').value,'test/tight');
assert.equal(get('rate').textContent,'0.0%');
assert.match(get('scope').textContent,/학습 D100$/);
assert.match(get('note').textContent,/학습 직경 D100/);
change('split','confirmation/tight');
assert.equal(get('method').value,'square');
assert.equal(get('area').textContent,'면적 미측정');
change('split','followup/tight');
assert.deepEqual(get('method').children.map(c => c.value),['steady','phase']);
change('method','steady');
assert.equal(get('rate').textContent,'100.0%');
change('split','tolerance');
assert.equal(get('rate').textContent,'50.0%');
assert.equal(get('area').textContent,'면적 미측정');
assert.equal(get('tolerance').hidden,false);
assert.match(get('counts').children.at(-1).textContent,/1 \/ 1/);
const cell = (id,i,j) => get(id).children[0].children[1].children[i].children[j].children[0];
assert.equal(cell('comparison',0,1).children.at(-1).textContent,'중단 기준 초과 1/1');
cell('tolerance',0,2).onclick();
assert.equal(get('direction').value,'180°');
assert.equal(get('rate').textContent,'0.0%');
change('direction','all');
change('fold','train');
assert.equal(get('rate').textContent,'100.0%');
change('fold','all');
change('method','other');
assert.equal(get('rate').textContent,'—');
change('split','development/tight');
assert.equal(get('diameter').value,100);
assert.equal(get('rate').textContent,'100.0%');
cell('paired',1,1).onclick();
assert.equal(get('method').value,'same_q');
assert.equal(get('rate').textContent,'—');
assert.match(get('note').textContent,/선택 지점 #1/);
change('split','development/direct');
assert.equal(get('layer').value,'direct');
assert.equal(get('rate').textContent,'0.0%');
change('layer','study');
change('split','A');
get('slider').value = '1';
get('slider').oninput();
assert.equal(get('rate').textContent,'미측정');
get('slider').value = '0';
get('slider').oninput();
assert.equal(get('rate').textContent,'100.0%');
assert.equal(get('area').textContent,'66.7%');
assert.match(get('note').textContent,/XY 미정 1/);
change('rank','추가해');
assert.equal(get('rate').textContent,'0.0%');
get('top').onclick();
get('space').onkeydown({key:'ArrowLeft',preventDefault(){}});
get('reset').onclick();
get('xy').onclick({offsetX:240,offsetY:150});
assert.ok(drawn.length > 10 && drawn.flat().every(Number.isFinite));
