// Offline 12 V current-based position servo. No SDK or device access.
// Register units are public. The velocity estimator, loop dynamics, torque
// slopes and mapping of the position controller output to current are hypotheses.
"use strict";
const XM540 = (()=>{
  const tau=2*Math.PI, tick=tau/4096, unit=.00269, speedUnit=.229*tau/60;
  const dt=.001, cap=Math.floor(4/unit), clip=(x,a,b)=>Math.max(a,Math.min(b,x));
  // Shaft angle per metre or per radian of total section angle. Each section
  // contains five equal joint angles; multiplying by five again is incorrect.
  const ratios=[-2000*tau/360,2,1,-1], zeros=[260*tau/360,Math.PI,Math.PI,Math.PI];
  const normal=[[1200,0],[1200,0],[1200,4],[1200,2]];
  const probe=[[110,8],[950,55],[1050,145],[260,34]];
  const profiles={normal,lowerP:probe.map(([p],i)=>[p,normal[i][1]]),probe};
  const pos=(i,q)=>clip(Math.round((zeros[i]+q*ratios[i])/tick),0,4095);
  const read=(i,x)=>(x*tick-zeros[i])/ratios[i];
  class Drive{
    constructor(q,profile=probe,options={}){
      if(profile.length!==4 || !profile.every(pair=>pair.length===2 &&
          pair.every(n=>Number.isInteger(n)&&n>=0&&n<=16383)))throw Error("invalid virtual PD");
      this.profile=profile.map(pair=>pair.slice());
      this.caps=q.map(()=>cap); // raw units, adjustable for offline load studies
      this.biasA=q.map(()=>0); // ideal current feedforward for comparison only
      this.scale=options.scale===undefined?1:options.scale;
      this.dScale=options.dScale===undefined?1:options.dScale;
      this.lag=options.lag===undefined?.002:options.lag;
      this.motors=q.map((x,i)=>{
        const slow=i===2;
        return {id:i+1,model:slow?"W270":"W150",ratio:ratios[i],
          k:(slow?10.6:7.3)/4.4, free:(slow?30:53)*tau/60,
          vmax:[218,218,122,218][i]*speedUnit,acc:[10,10,6,6][i]*214.577*tau/3600,
          current:0,rpmRaw:0,filtered:0,requested:0,torque:0};
      });
      this.rebase(q);
    }
    rebase(q){
      this.motors.forEach((m,i)=>{
        m.ref=m.encoder=pos(i,q[i]);m.rate=0;
      });
    }
    measure(q){return q.map((x,i)=>read(i,pos(i,x)));}
    step(i,q,v,goal,load,drag,mix,inertia,friction,bounds){
      const m=this.motors[i],r=m.ratio;
      const p=Math.round(normal[i][0]+mix*(this.profile[i][0]-normal[i][0]));
      const d=Math.round(normal[i][1]+mix*(this.profile[i][1]-normal[i][1]));
      const remaining=(pos(i,goal)-m.ref)*tick;
      const speed=Math.sign(remaining)*Math.min(m.vmax,Math.sqrt(2*m.acc*Math.abs(remaining)));
      m.rate+=clip(speed-m.rate,-m.acc*dt,m.acc*dt);
      if(Math.abs(remaining)<=Math.abs(m.rate*dt) && m.rate*remaining>=0){
        m.ref=pos(i,goal);m.rate=0;
      }else m.ref+=m.rate*dt/tick;
      const enc=pos(i,q);
      m.filtered+=.2*((enc-m.encoder)*tick/dt-m.filtered);
      m.encoder=enc;
      m.rpmRaw=Math.round(m.filtered/speedUnit);
      // I = 0. D acts on velocity tracking error. Test alternate scalings
      // separately; the device's internal differentiation is not documented.
      const u=p/128*(m.ref-enc)+d/16*this.dScale*(m.rate/speedUnit-m.rpmRaw);
      m.requested=clip(Math.round(this.scale*u+this.biasA[i]/unit),-this.caps[i],this.caps[i]);
      // At 12 V, approximate the speed-dependent voltage headroom. Backdrive
      // can exceed the free speed, so do not clip the mechanical velocity.
      const rpmFrac=r*v/m.free;
      const available=clip(m.requested*unit,4.4*(-1-rpmFrac),4.4*(1-rpmFrac));
      m.current+=(available-m.current)*(1-Math.exp(-dt/this.lag));
      m.torque=m.k*m.current;
      const reflected=inertia+[.001,.001,.003,.001][i]*r*r;
      const dv=dt/reflected;
      v+=(load+r*m.torque-[12,.25,.12,.04][i]*v)*dv;
      v=Math.sign(v)*Math.max(0,Math.abs(v)-friction*drag*dv);
      const next=q+v*dt,value=clip(next,...bounds);
      return [value,value===next?v:0,Math.round(m.current/unit)*unit];
    }
  }
  return {Drive,profiles,normal,probe,cap,unit,pos,read,ratios};
})();
if(typeof module!=="undefined")module.exports=XM540;
