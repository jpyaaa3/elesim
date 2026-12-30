// Top view with Roll fixed at 90 degrees. The combined base and slide
// displacement is imposed. Only the two bend motors are dynamic.
function wallPress(biasDeg,advanceMM,mu,{pd=[[240,260],[180,150]],observe,release=false,drag=1}={}){
  const {Drive}=typeof XM540==="undefined"?require("./xm540"):XM540;
  const rad=Math.PI/180,dt=.001, q=[0,90*rad,0,biasDeg*rad],goal=q.slice(),v=[0,0,0,0];
  const d=new Drive(goal,[[110,8],[950,55],...pd]);
  function geometry(){
    let x=0,y=0,xa=0,ya=0,xb=0,yb=0;
    for(let j=1;j<=10;j++){
      const a=Math.min(j,5)/5,b=Math.max(0,j-5)/5;
      const h=q[2]*a+q[3]*b,dx=.05*Math.cos(h),dy=.05*Math.sin(h);
      x+=dx;y+=dy;xa-=a*dy;ya+=a*dx;xb-=b*dy;yb+=b*dx;
    }
    return {x,y,xa,ya,xb,yb};
  }
  const start=geometry(),gap=.035,wall=start.x+gap,stroke=gap+advanceMM/1000;
  const frames=[];
  let previous=0,peak=0;
  for(let t=0;t<=(release?11000:14000);t++){
    const tIn=Math.min(t,12500-t);
    const ease=x=>.5-.5*Math.cos(Math.PI*Math.max(0,Math.min(1,x)));
    const forward=gap*ease(tIn/1500)+(stroke-gap)*ease((tIn-1500)/4000);
    const p=geometry(),pen=forward+p.x-wall,vy=p.ya*v[2]+p.yb*v[3];
    const vx=(forward-previous)/dt+p.xa*v[2]+p.xb*v[3];
    const N=pen>0 && !(release && t>=7000)?Math.max(0,20000*pen+80*vx):0;
    const friction=-mu*N*Math.tanh(vy/.003);
    peak=Math.max(peak,N);
    if(observe)observe(t,p,q,N,d.motors);
    else if(t%10===0)frames.push({t,forward,x:forward+p.x,y:p.y,a:q[2],b:q[3],N,peak});
    for(let i=2;i<=3;i++){
      const torque=-N*(i===2?p.xa:p.xb)+friction*(i===2?p.ya:p.yb);
      [q[i],v[i]]=d.step(i,q[i],v[i],goal[i],torque,drag,1,i===2?.085:.018,i===2?.06:.035,[-Math.PI,Math.PI]);
    }
    previous=forward;
  }
  return {frames,wall,start};
}
if(typeof module!=="undefined")module.exports=wallPress;
