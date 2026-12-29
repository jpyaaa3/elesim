// Hold the same two section angles against the original zero goals, then let go.
"use strict";
const {Rig,rad,dt,tip}=require("./model");
const {Drive,probe,pos,unit,cap}=require("./xm540");
const round=v=>+v.toFixed(5);
function held(angles,profile,drag,options={},warm=true){
  const a=new Rig("straight",90,drag);
  a.drive=new Drive(a.q,profile,options);
  angles.forEach((angle,j)=>{
    const i=j+2,m=a.drive.motors[i];
    a.q[i]=angle*rad;
    m.encoder=pos(i,a.q[i]);
    if(warm){
      // At rest, steady state has no derivative and the current loop has settled.
      const raw=Math.round(a.drive.scale*profile[i][0]*(m.ref-m.encoder)/128);
      m.current=Math.max(-cap,Math.min(raw,cap))*unit;
    }
  });
  return a;
}
function sweep(i,start,ps,ds){
 const rows=[];
 for(const p of ps)for(const d of ds){
   const profile=probe.slice();profile[i]=[p,d];
   const a=held([start,start],profile,1);
   let q=start*rad,v=0,peak=0,over=0,initial=0,tail=0,away=0,last=0,half=0;
   for(let t=1;t<=3000;t++){
     [q,v]=a.drive.step(i,q,v,0,0,1,1,i===2?.085:.018,i===2?.06:.035,[-Math.PI,Math.PI]);
     const x=q/rad;
     if(Math.abs(x)>1)last=t;
     if(x>start/2)half=t;
     if(t===100)initial=1-x/start;
     if(t>2000)tail=Math.max(tail,Math.abs(v/rad));
     peak=Math.max(peak,Math.abs(v/rad));
     away+=Math.max(0,v*dt/rad);
     over=Math.max(over,-x);
   }
   rows.push({p,d,initial,peak,over,last,half,res:q/rad,tail,away});
 }
 return rows;
}
if(process.argv[2]==="grid"){
 const seq=(n,k)=>Array.from({length:n},(_,j)=>(j+1)*k);
 console.log(JSON.stringify([sweep(2,4,seq(50,10),seq(100,10)),sweep(3,10,seq(51,5),seq(125,4))]));
}
module.exports={held,sweep};
function trial(profile,drag=1,angles=[4,10],options={}){
 const a=held(angles,profile,drag,options);
 const origin=tip(a.goal,a.base);
 const distance=(u,v)=>1000*Math.hypot(u.x-v.x,u.y-v.y,u.z-v.z);
 let prev=tip(a.q,a.base),start=distance(prev,origin);
 let peak=0,tPeak=0,settled=0,t90=0,over=0,tail=0;
 const trace=[],initialNm=a.drive.motors.slice(2).map(m=>round(Math.abs(m.k*m.current)));
 for(let t=0;t<=4000;t++){
   if(t)a.step(0,0);
   const now=tip(a.q,a.base),err=distance(now,origin),speed=distance(now,prev)/dt;
   if(speed>peak){peak=speed;tPeak=t;}
   if(t>=2000)tail=Math.max(tail,speed);
   if(err>start*.1)t90=t+1;
   const q=a.q.slice(2).map(x=>x/rad);
   if(q.some(x=>Math.abs(x)>1))settled=t+1;
   over=Math.max(over,-now.y*Math.sign(angles[0])*1000);
   if(t%10===0)trace.push([t,...q,err,speed].map(round));
   prev=now;
 }
 return {profile,drag,angles,initialNm,peak:round(peak),tPeak,settled,t90,over:round(over),tail:round(tail),trace};
}
module.exports.trial=trial;
if(process.argv[2]==="final"){
 const slow=[...probe.slice(0,2),[240,260],[180,150]];
 // Trace columns: ms, section angles (degrees), 3D tip error (mm), speed (mm/s).
 // 4001 denotes failure to settle within the four-second observation window.
 console.log(JSON.stringify([trial(probe),trial(slow),trial(slow,.5),trial(slow,1.25),
   trial(slow,2),trial(slow,1,[-4,-10]),trial(slow,1,[10,10]),trial(slow,1,[4,4])]));
}
