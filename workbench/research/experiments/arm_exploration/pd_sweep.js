// Run in a separate process. The sweep never changes the interactive model defaults.
"use strict";
const {soft,scenes,Rig,rad}=require('./model');
const {run,pulse}=require('./study');
const base=soft.map(([p,d])=>[p,d,4]);
function apply(profile){
  profile.forEach((g,i)=>{if(g[2]!==4)throw Error("expected 4 A");soft[i]=g.slice();});
}
function screen(){
  const candidates=[];
  for(const [pl,dl] of [[1300,75],[1800,85],[2300,105]])
  for(const [pr,dr] of [[95,4],[130,6]])
  for(const [p1,d1] of [[20,1.8],[24,2.2],[32,2.5],[36,3],[42,3.2]])
  for(const [p2,d2] of [[4,.42],[5,.5],[6,.55],[7,.6],[8,.68],[9,.72],[11,.78]]){
    const profile=[[pl,dl,4],[pr,dr,4],[p1,d1,4],[p2,d2,4]];
    apply(profile);
    const [curve,offset,blocked]=['curve','offset','blocked'].map(s=>run(s,90,1));
    candidates.push({profile,depth:curve.depthMm,side:curve.peakSideN,offset:offset.peakSideN,
      front:blocked.peakEndN,delay:blocked.delayMs});
  }
  return candidates;
}
if(process.argv[2]==='screen')console.log(JSON.stringify(screen()));
// Straighten after extracting the tip from a curved tube. Measure the final
// clearance event, then the residual while the arm is stationary in free space.
function extract(drag){
  const a=new Rig("curve",90,drag);
  let last=-1,atClear,peak=[0,0],overshoot=[0,0],outside=-1;
  for(let n=0;n<15500;n++){
    const u=n<6200?1:n<13300?-1:0;
    a.step(u,u);
    if(a.wall||a.end){
      last=n;atClear=a.q.slice(2).map(x=>x/rad);
      outside=n;overshoot=[0,0];
    }
    for(let j=0;j<2;j++){
      const angle=a.q[j+2]/rad;
      peak[j]=Math.max(peak[j],Math.abs(angle));
      if(n>last&&atClear){
        overshoot[j]=Math.max(overshoot[j],-angle*Math.sign(atClear[j]));
        if(Math.abs(angle)>1)outside=n;
      }
    }
  }
  return {drag,last,atClear,peak,overshoot,settleMs:outside>15399?null:outside-last,
    residual:a.q.slice(2).map(x=>x/rad),tipX:require('./model').tip(a.q,a.base).x};
}
function verify(profile){
  apply(profile);
  const pipes=[],axes=[],release=[];
  for(const drag of [.5,1,3]){
    release.push(extract(drag));
    profile.forEach((g,i)=>axes.push(pulse(i,g,drag)));
    for(const k of [1600,16000])for(const s of scenes)for(const roll of [0,45,90])
      pipes.push(run(s,roll,drag,"both","soft",false,k));
  }
  return {profile,axes,pipes,release};
}
if(process.argv[2]==="verify"){
  const profiles={base,firm:[[1800,85,4],[130,6,4],[42,3.2,4],[6,.55,4]],
    middle:[[1800,85,4],[130,6,4],[42,3.2,4],[5,.5,4]],
    flexible:[[1300,75,4],[95,4,4],[42,3.2,4],[4,.42,4]],
    balanced:[[1800,85,4],[95,4,4],[32,2.5,4],[5,.5,4]],
    damped:[[1800,85,4],[95,4,4],[42,3.2,4],[5,.42,4]]};
  const report={};
  for(const [name,p] of Object.entries(profiles))report[name]=verify(p);
  console.log(JSON.stringify(report,null,2));
}
if(process.argv[2]==="refine"){
  const grids=[
    [[1800,2300,2600,2800,3000,3200],[70,85,95,110,130,145]],
    [[95,110,130],[4,5,6,7]],
    [[32,36,42,48,54],[2.2,2.6,2.8,3,3.2,3.6]],
    [[5,6,6.5,7,7.5,8,9],[.36,.4,.42,.44,.46,.48,.52,.56,.6]]
  ];
  const pulses=grids.map(([ps,ds],i)=>ps.flatMap(p=>ds.map(d=>[.5,1,3].map(f=>pulse(i,[p,d,4],f)))));
  const trials=[];
  for(const [p,d] of [[2300,105],[2800,110],[3000,110]])
    for(const p1 of [36,42,48,54])
      for(const [p2,d2] of [[6.5,.4],[7,.44],[7.5,.46],[8,.48],[9,.52]]){
        const profile=[[p,d,4],[110,5,4],[p1,2.8,4],[p2,d2,4]];
        apply(profile);
        const cases=['curve','offset','blocked'].map(s=>run(s,90,1));
        trials.push({profile,cases});
      }
  console.log(JSON.stringify({pulses,trials}));
}
if(process.argv[2]==="final"){
  const profiles={base,chosen:[[2800,110,4],[110,5,4],[48,2.8,4],[7,.44,4]],
    lowerLinear:[[1800,85,4],[110,5,4],[48,2.8,4],[7,.44,4]],
    lowerBend:[[2800,110,4],[110,5,4],[42,2.8,4],[6.5,.4,4]]};
  const result={};
  for(const [name,profile] of Object.entries(profiles)){
    const report=verify(profile);
    report.freeSagMm=[0,45,90].map(roll=>{
      const a=new Rig('straight',roll);
      for(let t=0;t<2500;t++)a.step();
      return require('./model').tip(a.q,a.base).z*1000;
    });
    report.peakA=[0,0,0,0];
    for(const p of report.pipes){
      const a=new Rig(p.scene,p.roll,p.drag,p.wallK);
      for(let t=0;t<7000;t++){
        a.step(1,1);
        a.amps.forEach((v,i)=>{report.peakA[i]=Math.max(report.peakA[i],Math.abs(v))});
        if(a.guard.blocked)break;
      }
    }
    result[name]=report;
  }
  console.log(JSON.stringify(result,null,2));
}
