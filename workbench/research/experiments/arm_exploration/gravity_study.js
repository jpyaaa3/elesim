// Run in Node. Loads act in the bend plane. No tube, base motion or hardware I/O.
"use strict";
const {Rig,rad,tip,chain}=require("./model");
const {Drive,normal,unit}=require("./xm540");
const soft=[[110,8],[950,55],[240,260],[180,150]];
const round=x=>+x.toFixed(4);

// Recover gravity from the same reduced model by sampling its joint loads
// at zero speed, without integrating. Report signed shaft current, not supply current.
function gravity(roll,b1=0,b2=0){
  const a=new Rig("straight",roll), d=new Drive(a.q,soft), amps=[];
  a.q[2]=b1*rad;a.q[3]=b2*rad;
  a.drive={measure:q=>q,step(i,q,v,g,f){
    const m=d.motors[i];
    amps.push(-f/(m.k*m.ratio));
    return [q,0,0];
  }};
  a.step();
  if(a.wall||a.end)throw Error("unexpected contact");
  return amps;
}
function run(roll,limit,ff=0,scale=1,loadFactor=[1,1,1,1],tipN=0){
  const a=new Rig("straight",roll), d=new Drive(a.q,normal,{scale});
  a.drive=d;
  const servo=d.step.bind(d), peak=[0,0,0,0], clipped=[0,0,0,0];
  let elapsed=-1;
  d.step=(i,q,v,g,f,...args)=>{
    const m=d.motors[i];
    const gravityLoad=f*loadFactor[i];
    d.biasA[i]=elapsed<0?0:-ff*gravityLoad/(m.k*m.ratio);
    if(elapsed>=0 && limit==="variable")
      d.caps[i]=Math.floor(Math.min(4,Math.abs(gravityLoad/(m.k*m.ratio))+1)/unit);
    const p=tipN?chain(a.q,a.base)[10]:{ra:0,rb:0};
    const external=(i===2?p.ra:i===3?p.rb:0)*tipN;
    const out=servo(i,q,v,g,gravityLoad+external,...args);
    if(elapsed>=0){
      peak[i]=Math.max(peak[i],Math.abs(m.current));
      if(Math.abs(m.requested)===d.caps[i])clipped[i]++;
    }
    return out;
  };
  d.caps.fill(Math.floor(4.4/unit));
  for(let t=0;t<2500;t++)a.step();
  const z=()=>tip(a.q,a.base).z*1000;
  const start=z(), trace=[];
  d.profile=soft;
  if(limit!=="variable")d.caps.fill(Math.floor(limit/unit));
  for(elapsed=0;elapsed<6000;elapsed++){
    a.step();
    if(a.wall||a.end)throw Error("unexpected contact");
    if(elapsed%10===9)trace.push(z());
  }
  const tail=trace.slice(-50);
  return {roll,limit,ff,scale,loadFactor,tipN,start:round(start),end:round(z()),
    bendDeg:a.q.slice(2).map(x=>round(x/rad)),peak:peak.map(round),clipped,
    span:round(Math.max(...tail)-Math.min(...tail)),z1s:round(trace[99])};
}
// Stress proxy: same torque ratios as a heavier arm, matched only at zero bend.
// The historical trace does not establish posture or the source of that load.
module.exports={gravity,soft};
if(require.main===module){
const reference=gravity(0);
const heavy=[1,1,1.732/Math.abs(reference[2]),.737/Math.abs(reference[3])];
const rows=[];
for(const roll of [0,30,45,60,75,90]){
  const gravityAt=gravity(roll);
  const trials=[[4],[4.4],["variable"],[4,1],[4,.8],[4,0,.5],[4,0,2],
                [4,0,1,undefined,5],[4.4,0,1,undefined,5],[4,1,1,undefined,5],
                [4,0,1,heavy],[4.4,0,1,heavy],[4,1,1,heavy],["variable",0,1,heavy],
                [4,0,1,heavy,5],[4.4,0,1,heavy,5],["variable",0,1,heavy,5]];
  rows.push({roll,straight:gravityAt.map(round),curved:gravity(roll,45,45).map(round),
    trials:trials.map(args=>run(roll,...args))});
}
console.log(JSON.stringify(rows));
}
