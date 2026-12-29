// SI units, radians per *section*. Research simulator only, no device transport.
"use strict";
const Exploration = (() => {
  const dt = .001, clamp = (x,a,b) => Math.max(a,Math.min(x,b));
  const rad = Math.PI/180;
  const scenes = ["straight","offset","curve","blocked"];
  // Equivalent gains in N/m or Nm/rad, viscous gains and virtual current caps (A).
  // These are hypotheses, not XM register conversions.
  const normal = [[4800,145,4.4],[95,4,4.4],[75,1.7,4.4],[60,1.2,4.4]];
  const soft = [[1800,85,1.4],[95,4,4.4],[32,1.4,3],[11,.65,1.4]];
  const inertia = [2.168,.16,.085,.018], effortPerAmp = [12,1,1.5,1];
  const friction = [2,.11,.06,.035];
  const bounds = [[0,.13],[-Math.PI/2,Math.PI/2],[-Math.PI,Math.PI],[-Math.PI,Math.PI]];
  // Tube axis x. y is horizontal and z points down. Clearance already
  // excludes the assumed circular arm cross section.
  function tube(scene,x) {
    const t=clamp(x/.05,0,1);
    return {y:scene==="offset"?.027:scene==="curve"?1.5*x*x:0,
            slope:scene==="curve"?3*x:0, gap:.014+.034*(1-t),
            taper:x>=0&&x<.05?-.68:0};
  }
  function chain(q,base) {
    const c=Math.cos(q[1]), s=Math.sin(q[1]);
    let x=base+q[0]-.63, r=0, xa=0, xb=0, ra=0, rb=0;
    const points=[{x,y:0,z:0}];
    for(let i=1;i<=10;i++){
      const a=Math.min(i,5)/5, b=Math.max(0,i-5)/5;
      const angle=a*q[2]+b*q[3], dx=.05*Math.cos(angle), dr=.05*Math.sin(angle);
      x+=dx; r+=dr; xa-=a*dr; xb-=b*dr; ra+=a*dx; rb+=b*dx;
      points.push({x,y:r*s,z:r*c,xa,xb,ra,rb,r});
    }
    return points;
  }
  function tip(q,base){return chain(q,base)[10];}
  // Only measurements, reference and requested directions reach the breaker.
  class Breaker {
    constructor(){this.reset();}
    reset(){this.blocked=false;this.history=[];this.reason="";}
    sample(b,l,measurement,forwardHeld=b>0||l>0){
      if(!measurement || ![...measurement.q,...measurement.amps,measurement.base,
                           measurement.goal,b,l].every(Number.isFinite)){
        this.blocked=true;this.reason="feedback";this.history=[];return;
      }
      if(!forwardHeld){this.reset();return;}
      if(this.blocked)return;
      const {q,amps,base,goal}=measurement;
      if(b<0||l<0){this.history=[];return;}
      const pushing=b>0 || (l>0 && q[0]<.1298);
      if(!pushing){this.history=[];return;}
      const x=tip(q,base).x;
      this.history.push({x,base,q:q.slice(),loaded:Math.abs(amps[0])>.9 || goal-q[0]>.006});
      if(this.history.length<5)return; // 5 scans at 50 ms, spanning 200 ms
      const old=this.history.shift();
      const stuck=x-old.x<.0015;
      const loaded=this.history.every(v=>v.loaded);
      const suppressed=b>0 && base-old.base<.0015;
      const axialYield=base-old.base>.002 && old.q[0]-q[0]>.002;
      if(stuck && (loaded||suppressed||axialYield)){
        this.blocked=true;this.reason="stall";
      }
    }
    allow(b,l){
      if(this.reason==="feedback")return [0,0];
      if(this.blocked||b<0||l<0)return [Math.min(0,b),Math.min(0,l)];
      return [b,l];
    }
  }
  class Rig {
    constructor(scene="straight",roll=90,drag=1,wallK=16000){
      if(!scenes.includes(scene))throw Error("unknown tube");
      this.wallK=wallK;this.scene=scene;this.drag=drag;this.n=0;this.base=0;this.vx=0;
      this.q=[.09,roll*rad,0,0];this.goal=this.q.slice();this.v=[0,0,0,0];
      this.amps=[0,0,0,0];this.guard=new Breaker();this.mode="explore";
      this.mix=1;this.wall=0;this.end=0;this.lastL=0;this.drive=null;this.tipLoadY=0;
    }
    enter(){
      if(this.mode!=="normal")return;
      this.goal=this.q.slice();this.guard.reset();this.mode="softening";
    }
    exit(){
      if(this.mode!=="explore")return;
      this.mode="stopping";this.goal[0]=this.q[0];
    }
    step(b=0,l=0,forwardHeld=b>0||l>0){
      if(this.mode!=="explore")b=l=0;
      if(!forwardHeld && this.guard.reason!=="feedback")this.guard.reset();
      if(this.n++%50===0){
        const q=this.drive?this.drive.measure(this.q):this.q.map((v,i)=>{
          const tick=i===0?.0005*360/4096:2*Math.PI/4096;
          return Math.round(v/tick)*tick;
        });
        const held=this.guard.blocked;
        this.guard.sample(b,l,{q,amps:this.amps,base:this.base,goal:this.goal[0]},forwardHeld);
        if(!held && this.guard.blocked){this.goal[0]=this.q[0];if(this.drive)this.drive.rebase(this.q);}
      }
      [b,l]=this.guard.allow(b,l);
      if(this.mode==="stopping" && Math.abs(this.vx)<.001 && Math.abs(this.v[0])<.002){
        this.goal=this.q.slice();if(this.drive)this.drive.rebase(this.q);this.mode="restoring";
      }
      if(this.mode==="softening"){
        this.mix=Math.min(1,this.mix+dt/.6);
        if(this.mix===1)this.mode="explore";
      }
      if(this.mode==="restoring"){
        this.mix=Math.max(0,this.mix-dt/.6);
        if(!this.mix)this.mode="normal";
      }
      if(this.mode==="explore"){
        // Jog has no queued travel after a stop or release.
        if((!l && this.lastL) || (l<0 && this.lastL>=0))this.goal[0]=this.q[0];
        this.goal[0]=clamp(this.goal[0]+l*.035*dt,0,.13);
      }
      this.lastL=l;
      const force=[0,0,0,0], c=Math.cos(this.q[1]),s=Math.sin(this.q[1]);
      const pts=chain(this.q,this.base);
      this.wall=this.end=0;
      for(let i=1;i<=10;i++){
        const p=pts[i], prev=pts[i-1];
        // Lump node mass at link midpoint; claw, base and camera at the tip.
        const weight=.0866233367*9.81, extra=i===10?.2036377018*9.81:0;
        force[1]-=s*(weight*(p.r+(prev.r||0))/2+extra*p.r);
        force[2]+=c*(weight*(p.ra+(prev.ra||0))/2+extra*p.ra);
        force[3]+=c*(weight*(p.rb+(prev.rb||0))/2+extra*p.rb);
        if(i===10 && this.tipLoadY){
          force[1]+=p.r*c*this.tipLoadY;
          force[2]+=p.ra*s*this.tipLoadY;
          force[3]+=p.rb*s*this.tipLoadY;
        }
        if(p.x<0)continue;
        const t=tube(this.scene,p.x), dy=p.y-t.y, d=Math.hypot(dy,p.z);
        const lip=d>t.gap && p.x<.05 && d>.048;
        const side=lip?0:Math.max(0,d-t.gap)*this.wallK;
        const fy=-side*dy/(d||1), fz=-side*p.z/(d||1);
        const end=(this.scene==="blocked"?Math.max(0,p.x-.105):0)+(lip?p.x:0);
        const fx=-5500*end+side*t.taper-fy*t.slope
          -.14*side*Math.tanh((this.vx+this.v[0])/.004);
        this.wall+=side;this.end+=5500*end;
        force[0]+=fx;force[1]+=p.r*(fy*c-fz*s);
        force[2]+=p.xa*fx+p.ra*(fy*s+fz*c);
        force[3]+=p.xb*fx+p.rb*(fy*s+fz*c);
      }
      // Reduced-order base velocity servo with finite traction and braking.
      const ax=clamp((b*.045-this.vx)*30,-.8,.8)+force[0]/22;
      this.vx+=ax*dt;this.base+=this.vx*dt;
      for(let i=0;i<4;i++){
        const load=force[i]-(i?0:ax*inertia[0]);
        const out=this.drive
          ? this.drive.step(i,this.q[i],this.v[i],this.goal[i],load,this.drag,this.mix,
                            inertia[i],friction[i],bounds[i])
          : axis(i,this.q[i],this.v[i],this.goal[i],load,
                 normal[i].map((g,j)=>g+(soft[i][j]-g)*this.mix),this.drag);
        [this.q[i],this.v[i],this.amps[i]]=out;
      }
    }
  }
  function axis(i,q,v,goal,load,[k,d,limit],drag){
    const ratio=effortPerAmp[i];
    const amps=clamp((k*(goal-q)-d*v)/ratio,-limit,limit);
    const dv=dt/inertia[i];
    v+=(amps*ratio+load)*dv;
    v=Math.sign(v)*Math.max(0,Math.abs(v)-friction[i]*drag*dv);
    const next=q+v*dt, clipped=clamp(next,...bounds[i]);
    return [clipped,next===clipped?v:0,amps];
  }
  return {dt,rad,normal,soft,axis,chain,tip,tube,scenes,Breaker,Rig};
})();
if(typeof module!=="undefined")module.exports=Exploration;
