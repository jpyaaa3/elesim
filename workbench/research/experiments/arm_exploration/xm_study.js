"use strict";
const {Rig,tip,rad,scenes,dt}=require("./model");
const {Drive,profiles,cap,unit,pos}=require("./xm540");
const round=x=>+x.toFixed(4);
function release(profile,load,drag=1,options={},pose=false){
  const a=new Rig("straight",90,drag);
  a.drive=new Drive(a.q,profile,options);
  let peak=0,back=0,outside=-1,peakA=0,loaded,tailMin=Infinity,tailMax=-Infinity;
  // Compare both equal external force and equal initial deformation.
  // Start a pose release at rest with an empty filter, no target update.
  if(pose){
    a.q[2]=4*rad;a.q[3]=10*rad;
    for(const i of [2,3])a.drive.motors[i].encoder=pos(i,a.q[i]);
  }
  let prev=tip(a.q,0);
  for(let n=pose?0:-1500;n<2000;n++){
    if(n===0)loaded=a.q.slice(2).map(q=>round(q/rad));
    a.tipLoadY=n>=-1000&&n<0?load:0;
    a.step();
    const p=tip(a.q,0);
    peakA=Math.max(peakA,...a.amps.map(Math.abs));
    if(n>=0){
      peak=Math.max(peak,Math.hypot(p.x-prev.x,p.y-prev.y,p.z-prev.z)/dt);
      back=Math.max(back,-p.y);
      if(Math.max(Math.abs(a.q[2]),Math.abs(a.q[3]))>rad)outside=n;
      if(n>=1500){tailMin=Math.min(tailMin,p.y);tailMax=Math.max(tailMax,p.y);}
    }
    prev=p;
  }
  return {load,drag,pose,options,loaded,speed:round(peak),overshootMm:round(back*1000),
    settleMs:outside>=1900?null:outside+1,tailPPmm:round((tailMax-tailMin)*1000),
    residual:a.q.slice(2).map(q=>round(q/rad)),peakA:round(peakA)};
}
function pipe(profile,scene,roll,drag,wallK){
  const a=new Rig(scene,roll,drag,wallK);
  a.drive=new Drive(a.q,profile);
  let depth=0,side=0,front=0,first=null,stop=null,amps=[0,0,0,0];
  for(let n=0;n<7000;n++){
    a.step(1,1);
    depth=Math.max(depth,tip(a.q,a.base).x);
    side=Math.max(side,a.wall);front=Math.max(front,a.end);
    a.amps.forEach((v,i)=>{amps[i]=Math.max(amps[i],Math.abs(v));});
    if(first===null&&a.end>0)first=n;
    if(stop===null&&a.guard.blocked)stop=n;
    if(stop!==null&&n>=stop+500)break;
  }
  return {scene,roll,drag,wallK,depthMm:round(depth*1000),side:round(side),front:round(front),
    first,stop,amps:amps.map(round)};
}
function study(){
  const result={limitA:cap*unit,profiles:{}};
  for(const [name,p] of Object.entries(profiles)){
    const tests=[],pipes=[];
    for(const f of [.5,1,3]){
      for(const load of [2,5,10,0])tests.push(release(p,load,f,{},!load));
      for(const k of [1600,16000])for(const r of [0,45,90])for(const scene of scenes)
        pipes.push(pipe(p,scene,r,f,k));
    }
    const sensitivity=[];
    for(const scale of [.5,1,2])for(const dScale of [.015633, .5,1,2])
      for(const lag of [.001,.004])sensitivity.push(release(p,5,1,{scale,dScale,lag}));
    result.profiles[name]={p,tests,pipes,sensitivity};
  }
  return result;
}
module.exports={release,pipe,study};
if(require.main===module)console.log(JSON.stringify(study(),null,2));
