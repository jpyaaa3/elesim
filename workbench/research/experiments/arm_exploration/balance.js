"use strict";
const wallPress=require("./wall_press");
function study(g,{mu=.04,advance=60,drag=1,release=true}={}){
  const pd=[g.slice(0,2),g.slice(2)],sum=()=>[0,0],peak=sum(),press=sum(),hold=sum(),avg=sum(),cycle=sum(),full=sum();
  let a=0,b=0,wall=0,maxN=0,y0,dist,last=-1,end=0,overshoot=0,speed=0,prev=0;
  const ref=wallPress(20,advance,mu,{pd,drag,release,observe(t,p,q,N,m){
    if(t===0)y0=p.y;
    if(t<1500)return;
    maxN=Math.max(maxN,N);
    if(t<7000&&t>=6000){wall+=N;a+=q[2];b+=q[3];}
    for(let j=0;j<2;j++){
      const i=m[j+2].current;
      if(t<7000){
        peak[j]=Math.max(peak[j],Math.abs(i));
        press[j]+=i*i;
        if(t>=6000){hold[j]+=i*i;avg[j]+=i;}
      }
      if(t<11000)cycle[j]+=i*i;
      if(t<14000)full[j]+=i*i;
    }
    const x=(p.y-y0)*1000;
    if(t===7000)dist=x;
    if(t>=7000){
      if(Math.abs(x)>dist*.1)last=t-7000;
      overshoot=Math.max(overshoot,-x);
      if(t>7000)speed=Math.max(speed,Math.abs(x-prev)*1000);
      end=x;
    }
    prev=x;
  }});
  const rms=(arr,n)=>arr.map(x=>Math.sqrt(x/n)*1000);
  return {g,hold:rms(hold,1000),mean:avg.map(Math.abs),press:rms(press,5500),peak:peak.map(x=>x*1000),
    cycle:rms(release?cycle:full,release?9500:12500),wall:wall/1000,maxN,a:a*.18/Math.PI,b:b*.18/Math.PI,
    dist,end,ms:last+1,speed,overshoot};
}
module.exports=study;
if(require.main===module){
 const rows=[];
 for(const a of [180,240,300,360,480,600,800,960])
 for(const b of [60,80,100,120,140,160,180,200])
 for(const d of [80,150,220,260,320])
 for(const e of [50,80,110,150,190,230])
 rows.push(study([a,d,b,e]));
 console.log(JSON.stringify(rows));
}
