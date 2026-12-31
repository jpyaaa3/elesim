const assert=require('node:assert/strict'),fs=require('fs'),vm=require('vm');
const {contains,query,prepare,raster,X,Y,W}=require('../../../research/experiments/hugcapture/inverse.js');
const dir=process.argv[2],pts=prepare(JSON.parse(fs.readFileSync(dir+'/map.json')).points);
assert.equal(new Set(pts.map(p=>p.key)).size,323);
const test=prepare([{xy:[0,0],w:[1,0,0],d:[2,...Array(15).fill(30)],g:[0]}])[0];
assert(contains(test,2,0));assert(!contains(test,2.01,0));
assert(contains(test,0,29));assert(!contains(test,0,29,true));
assert(!contains(test,15,1));assert(!contains(test,15,-1));
assert.equal(query([test,test],0,0).length,1);
const counts=raster(pts);
for(let i=0;i<counts.length;i+=103)assert.equal(counts[i],query(pts,X+i%W+.5,Y-Math.floor(i/W)-.5).length);
const full=pts.filter(p=>p.full);
for(const group of [full,pts]){
 const base=raster(group),drop=raster(group.filter(p=>p.key!==pts[211].key));
 console.log(group.length,'lost',base.filter((a,i)=>a&&!drop[i]).length,'#212 covers',base.filter((a,i)=>a>drop[i]).length);
}
const html=fs.readFileSync(dir+'/inverse.html','utf8');
const mock={},context=new Proxy({},{get:()=>()=>{}});
const document={getElementById:id=>mock[id]??={getContext:()=>context,valueAsNumber:id==='x'?-130:235},querySelectorAll:()=>[]};
vm.runInNewContext(html.split('<script>')[1].split('</script>')[0],{document});
assert.match(mock.title.textContent,/56개/);
mock.source.value='full';mock.source.onchange();assert.match(mock.title.textContent,/7개/);
mock.method.value='disc';mock.omit.checked=true;mock.omit.onchange();
mock.x.valueAsNumber=0;mock.go.onclick();assert.match(mock.title.textContent,/없음/);
