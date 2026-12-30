// Offline Goal Position experiment. No changes to PID loop, motor current or trajectory state.
"use strict";
const {Rig,rad,tip}=require("./model");
const {Drive,normal,unit,ratios,pos,read}=require("./xm540");
const {gravity,soft}=require("./gravity_study");
const round=x=>+x.toFixed(3);
const nominal=[1,1,1,1], straight=gravity(0);
const heavy=[1,1,1.732/Math.abs(straight[2]),.737/Math.abs(straight[3])];
function trial({roll=0,load="nominal",mode="fixed",force=5,estimate=1,scale=1,trace=false}={}){
  const factors=load==="heavy"?heavy:nominal;
  const a=new Rig("straight",roll),d=new Drive(a.q,normal,{scale});
  a.drive=d;
  const target=a.q.slice(), servo=d.step.bind(d);
  // Fixed world direction in the initial bend plane, positive down at Roll 0.
  const sy=Math.sin(roll*rad),cz=Math.cos(roll*rad);
  const projection=()=>{const p=tip(a.q,0);return 1000*(p.y*sy+p.z*cz);};
  const series=[],peaks=[0,0,0,0];
  let press=0,point,clipped=0,updates=0;
  d.step=(i,q,v,g,f,...args)=>{
    const c=Math.cos(a.q[1]),s=Math.sin(a.q[1]);
    const ext=[0,point.r*(sy*c-cz*s),point.ra*(sy*s+cz*c),point.rb*(sy*s+cz*c)][i]*press;
    const out=servo(i,q,v,g,f*factors[i]+ext,...args);
    peaks[i]=Math.max(peaks[i],Math.abs(d.motors[i].current));
    if(Math.abs(d.motors[i].requested)>=d.caps[i])clipped++;
    return out;
  };
  function setOffset(pose){
    const amps=gravity(...pose.slice(1).map(x=>x/rad));
    for(const i of [2,3]){
      // Controller assumes scale=1. Reference always anchored to operator's goal.
      const ticks=Math.round(amps[i]*(estimate==="urdf"?1:factors[i]*estimate)*128/(unit*soft[i][0]));
      const raw=pos(i,target[i])+ticks;
      if(raw<0||raw>4095)throw Error("goal outside single turn");
      if(pos(i,a.goal[i])!==raw)updates++;
      a.goal[i]=read(i,raw);
    }
  }
  let delayed=target,offset,prev=0,base,loaded,transitionPeak=0,maxSpeed=0;
  const release=[],tail=[],baseline=[];
  d.caps.fill(Math.floor(4.4/unit));
  for(let t=-2500;t<12500;t++){
    if(t===0){
      if(mode!=="normal"){d.profile=soft;d.caps.fill(Math.floor(4/unit));}
      if(mode==="fixed")setOffset(target);
      peaks.fill(0);clipped=0;
    }
    if(t>=0 && mode==="tracking" && t%100===0){
      setOffset(delayed);delayed=d.measure(a.q);
    }
    if(t===0)offset=a.goal.slice(2).map(x=>round(x/rad));
    if(t===5000)base=prev;
    if(t===7500)loaded=prev;
    press=t>=5000&&t<7500?force:0;
    point=tip(a.q,0);
    a.step();
    if(a.wall||a.end||d.biasA.some(Boolean))throw Error("unexpected tube or bias");
    const x=projection();
    if(t>=0&&t<5000)transitionPeak=Math.max(transitionPeak,Math.abs(x));
    if(t>=4500&&t<5000)baseline.push(x);
    if(t>=7500){
      release.push(x);
      maxSpeed=Math.max(maxSpeed,Math.abs(x-prev)*1000);
    }
    if(t>=12000)tail.push(x);
    if(trace&&t>=-100&&t%10===0)series.push([t,round(x)]);
    prev=x;
  }
  let last=-1,over=0;
  release.forEach((x,i)=>{
    if(Math.abs(x-base)>.1*Math.abs(loaded-base))last=i;
    over=Math.max(over,(base-x)*Math.sign(loaded-base));
  });
  const span=a=>round(Math.max(...a)-Math.min(...a));
  return {roll,load,mode,force,estimate,scale,offset,updates,transitionPeak:round(transitionPeak),
    base:round(base),baseSpan:span(baseline),deflection:round(loaded-base),
    residual:round(prev-base),final:round(prev),t90ms:last===4999?null:last+2,
    overshoot:round(over),peakSpeed:round(maxSpeed),tailSpan:span(tail),peakA:peaks.map(round),clipped,series};
}
const rows=[];
for(const load of ["nominal","heavy"]){
  for(const roll of [0,45,90])for(const mode of ["normal","off","fixed","tracking"])
    for(const force of [-5,5])rows.push(trial({load,roll,mode,force,trace:roll===0&&force===5}));
  for(const force of [2,10])rows.push(trial({load,force}));
  if(load==="heavy")rows.push(trial({load,estimate:"urdf"}));
  for(const estimate of [.8,1.2])rows.push(trial({load,estimate}));
  for(const scale of [.8,1.2])rows.push(trial({load,scale}));
}
console.log(JSON.stringify(rows));
