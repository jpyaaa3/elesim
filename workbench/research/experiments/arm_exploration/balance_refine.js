const study=require('./balance'),trial=require('./slow_return').trial;
const rows=[];
for(const p of [360,400,440,480,520,560,600,640])
for(const d of [280,320,360,400])
for(const q of [95,100,105,110,115,120])
for(const e of [70,80,90,100,110]){
 const g=[p,d,q,e];
 const {trace,...r}=trial([[110,8],[950,55],[p,d],[q,e]]);
 if(r.t90>2000||r.settled>2000||r.t90<1000||r.over>.5)continue;
 const x=study(g);
 if(x.ms<1000||x.ms>2000||x.wall>12.5||x.maxN>15.54||x.speed>235||x.overshoot>1)continue;
 const score=Math.max(...['hold','mean','press','cycle'].map(k=>2*Math.abs(x[k][0]-x[k][1])/(x[k][0]+x[k][1])));
 rows.push({...x,score,small:r});
}
console.log(JSON.stringify(rows.sort((a,b)=>a.score-b.score)));
