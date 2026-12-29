// Reproducible, headless counterpart to the manual exploration panel.
"use strict";
const {Rig,axis,dt,rad,normal,soft,tip,scenes}=require("./model");
const round=x=>x===null?null:+x.toFixed(4);
function pulse(i,gains,drag){
  const scale=i?1/rad:1000,unit=i?"deg":"mm";
  const goal=i?0:.065;
  const load=[11,.65,1.8,.7][i];
  // Approximate unloaded horizontal reach moments and off-axis Roll load.
  const gravity=[0,.04,2.5,.78][i];
  let [q,v]=[goal,0],sag=0,peak=0,over=0,lastBad=null,maxA=0;
  for(let n=0;n<4000;n++){
    let a;
    [q,v,a]=axis(i,q,v,goal,gravity+(n>=1500&&n<2000?load:0),gains,drag);
    maxA=Math.max(maxA,Math.abs(a));
    if(n===1499)sag=q-goal;
    const error=(q-goal-sag)*scale;
    if(n>=1500&&n<2000)peak=Math.max(peak,error);
    if(n>=2000){
      over=Math.max(over,-error);
      if(Math.abs(error)>(i?1:2))lastBad=n-2000;
    }
  }
  return {axis:["Linear","Roll","Bend1","Bend2"][i],unit,gains,drag,gravity,load,
    sag:round(sag*scale),deflection:round(peak),overshoot:round(over),
    residual:round((q-goal-sag)*scale),maxA:round(maxA),
    settlingMs:lastBad===null?0:lastBad>=1900?null:lastBad+1};
}
function run(scene,roll,drag,drive="both",profile="soft",baseline=false,wallK=16000){
  const a=new Rig(scene,roll,drag,wallK);
  if(profile==="normal")a.mix=0;
  if(baseline)a.guard.sample=()=>{}; // Counterfactual reference only in offline sweeps.
  let hit=null,stop=null,wall=0,end=0,post=0,entry=0,maxBase=0;
  const b=+(drive!=="linear"),l=+(drive!=="base");
  // Start linear-only trials with the tip just short of the closed end.
  if(!b)a.base=.12;
  for(let i=0;i<7000;i++){
    a.step(b,l);
    const x=tip(a.q,a.base).x;
    if(hit===null && a.end>0)hit={i,base:a.base,x};
    if(hit!==null){
      post=Math.max(post,x-hit.x);maxBase=Math.max(maxBase,a.base-hit.base);
    }
    wall=Math.max(wall,a.wall);end=Math.max(end,a.end);
    entry=Math.max(entry,x);
    if(a.guard.blocked&&stop===null)stop=i;
    if(stop!==null&&i-stop>=500)break;
  }
  const contact=hit!==null;
  const detected=contact&&stop!==null&&stop>=hit.i;
  return {wallK,scene,roll,drag,drive,profile,contact,blocked:stop!==null,
    delayMs:detected?stop-hit.i:null,extraTipMm:round(post*1000),extraBaseMm:round(maxBase*1000),
    depthMm:round(entry*1000),reached:entry>=.2,peakSideN:round(wall),peakEndN:round(end)};
}
function study(){
  const axes=[],pipes=[];
  for(let i=0;i<4;i++){
    const [p,d,a]=soft[i];
    for(const drag of [.5,1,3])
      for(const g of [normal[i],soft[i],[p*.6,d,a],[p,d*1.6,a],[p,d,a*.5]])
        axes.push(pulse(i,g,drag));
  }
  for(const wallK of [1600,16000])for(const scene of scenes)for(const roll of [0,45,90])for(const drag of [.5,1,3])
    for(const profile of ["soft","normal"])pipes.push(run(scene,roll,drag,"both",profile,false,wallK));
  for(const drive of ["linear","base"])for(const drag of [.5,1,3,9])
    for(const scene of ["straight","blocked"])pipes.push(run(scene,90,drag,drive));
  for(const p of pipes){
    if(!p.blocked || p.contact)continue;
    const control=run(p.scene,p.roll,p.drag,p.drive,p.profile,true,p.wallK);
    p.unrestrictedDepthMm=control.depthMm;
    p.lostProgressMm=round(Math.max(0,control.depthMm-p.depthMm));
  }
  const positives=pipes.filter(p=>p.contact),negatives=pipes.filter(p=>!p.contact);
  const missed=positives.filter(p=>p.delayMs===null),falseStops=negatives.filter(p=>p.blocked);
  return {simulationOnly:true,dt,axes,pipes,frontContact:{cases:positives.length,
    misses:missed.length,fnr:missed.length/positives.length,other:negatives.length,
    otherStops:falseStops.length,
    lostMoreThan10mm:falseStops.filter(p=>p.lostProgressMm>10).length,fpr:falseStops.length/negatives.length,
    worstDelayMs:Math.max(...positives.map(p=>p.delayMs||0)),
    worstExtraBaseMm:Math.max(...positives.map(p=>p.extraBaseMm))}};
}
if(require.main===module)console.log(JSON.stringify(study(),null,2));
module.exports={study,run,pulse};
