"use strict";
// Orthographic camera. Rig coordinates use +Z down. The drawing adds the
// illustrative arm radius back to the centreline clearance of the solver.
function makeView(canvas) {
  const g=canvas.getContext("2d"), {chain,tube}=Exploration;
  const {cos,sin,PI}=Math;
  let yaw=.57,pitch=.48,zoom=1,focus=false,drag=null;
  const clamp=(x,l,h)=>Math.min(h,Math.max(l,x));
  canvas.onpointerdown=e=>{
    canvas.setPointerCapture(e.pointerId);
    drag=[e.clientX,e.clientY,yaw,pitch];
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    yaw=drag[2]+(e.clientX-drag[0])*.009;
    pitch=clamp(drag[3]+(e.clientY-drag[1])*.008,-1.55,PI/2);
  };
  canvas.onlostpointercapture=canvas.onpointerup=canvas.onpointercancel=()=>drag=null;
  canvas.onwheel=e=>{
    e.preventDefault();zoom=clamp(zoom*Math.exp(-.0015*e.deltaY),.55,3.5);
  };
  function preset(a,b,close=false){
    yaw=a;pitch=b;zoom=1;focus=close;
  }
  el("iso").onclick=()=>preset(.57,.48);
  el("top").onclick=()=>preset(0,PI/2);
  el("side").onclick=()=>preset(0,0);
  el("close").onclick=()=>preset(.33,.83,true);

  return function render(rig){
    const points=chain(rig.q,rig.base).map(p=>[p.x,p.y,p.z]);
    const actual=points[10],x0=points[0][0],base=rig.base-.68;
    const scale=zoom*(focus?2450:1090);
    const center=focus?[Math.max(0,actual[0]*.52),actual[1]*.55,actual[2]*.55]:
      [-.335+rig.base*.44,.02,.095];
    const cy=cos(yaw),sy=sin(yaw),cp=cos(pitch),sp=sin(pitch);
    function project([x,y,z]){
      x-=center[0];y-=center[1];z-=center[2];
      const near=x*sy-y*cy;
      return [900+scale*(x*cy+y*sy),403+scale*(near*sp+z*cp),near*cp-z*sp];
    }
    function path(arr,fill,edge,width=1){
      g.beginPath();
      for(const p of arr)g.lineTo(p[0],p[1]);
      if(fill){g.closePath();g.fillStyle=fill;g.fill();}
      if(edge){g.strokeStyle=edge;g.lineWidth=width;g.stroke();}
    }
    g.clearRect(0,0,1800,820);
    g.lineCap="round";g.lineJoin="round";
    for(let i=-25;i<=25;i++){
      const c=i%5?"#233644":"#304553";
      for(let k=0;k<2;k++)
        path([-2.5,2.5].map(u=>project(k?[u,i*.1,.445]:[i*.1,u,.445])),null,c,1.35);
    }
    const faces=[];
    function face(ps,color,edge,width=1){
      const a=ps.map(project);
      faces.push([a.reduce((s,p)=>s+p[2],0)/a.length, a,color,edge,width]);
    }
    function paint(){
      faces.sort((a,b)=>a[0]-b[0]);
      for(const [,ps,...style] of faces)path(ps,...style);
      faces.length=0;
    }
    function box(x,y,z,w,h,d,palette){
      const pts=Array.from({length:8},(_,i)=>[x+(i&1?w:-w)/2,y+(i&2?h:-h)/2,z+(i&4?d:-d)/2]);
      for(const [j,indices] of [[2,[4,5,7,6]],[1,[0,1,5,4]],[1,[2,3,7,6]],
                                [2,[0,2,6,4]],[2,[1,3,7,5]],[0,[0,1,3,2]]]){
        face(indices.map(i=>pts[i]),palette[j],"#182e3b",1.5);
      }
    }
    function rod(a,b,r,color,trim="#132633"){
      const u=project(a),v=project(b),w=Math.max(1,r*scale);
      path([u,v],null,trim,w+3);path([u,v],null,color,w);
      path([[u[0],u[1]-w*.22],[v[0],v[1]-w*.22]],null,"#ffffff40",w*.22);
    }
    const pale=["#e2ecf0","#93a9b8","#687f94"],dark=["#587288","#374d61","#22384b"];
    // Four folded legs. Body translation is simulated, leg gait is not.
    for(const sign of [1,-1]){
      for(const dx of [-.145,.145]){
        const hip=[base+dx,sign*.108,.16],knee=[hip[0]+.075,sign*.133,.294];
        const foot=[hip[0]-.035,sign*.141,.425];
        rod(hip,knee,.055,"#839bac");rod(knee,foot,.033,"#59758b");
        rod(knee,knee,.052,"#34495c");rod(foot,foot,.042,"#233949");
        rod(hip,hip,.084,"#c3d3dc");
      }
      if(sign===1){
        box(base,0,.16,.435,.185,.115,pale);
        box(base+.226,0,.145,.038,.144,.066,dark);
        box(base+.247,-.03,.143,.006,.043,.017,["#7debcf","#4ad5c3","#48afbc"]);
        box(base,0,.077,.408,.155,.046,dark);
        paint();
      }
    }
    for(const y of [-.043,.043])rod([base-.155,y,.044],[base+.166,y,.044],.016,"#a1b9c8");
    box(x0-.08,0,0,.16,.124,.085,dark);paint();
    rod([x0-.025,0,0],points[0],.063,"#b7cbd6");
    const end=rig.scene==="blocked"?.105:.395;
    const rings=[];
    for(let i=0;i<=Math.ceil(end/.0125);i++){
      const x=Math.min(end,.0125*i),t=tube(rig.scene,x),r=t.gap+.018;
      rings.push(Array.from({length:33},(_,j)=>[x,t.y+r*cos(j*PI/16),r*sin(j*PI/16)]));
    }
    const ring=(i,color,w)=>path(rings[i].map(project),null,color,w);
    for(let j=0;j<32;j+=2){
      const alpha=.05+.12*Math.pow(cos(j*PI/16+.6),4);
      const stripe=rings.map(r=>r[j]).concat(rings.map(r=>r[j+2]).reverse());
      path(stripe.map(project),"rgba(93,186,255,"+alpha+")");
    }
    const last=rings.length-1;
    if(rig.scene==="blocked")path(rings[last].map(project),"#fc83598a","#ffa26d",4);
    for(let j=0;j<32;j+=4)path(rings.map(r=>project(r[j])),null,"#78c8ff70",2);
    for(let i=4;i<last;i+=4)ring(i,"#85c8ff80",2);
    ring(last,"#9cd5ff",3);
    for(let i=0;i<10;i++){
      const a=points[i],b=points[i+1];
      rod(a,b,.029,i<5?"#2cb89e":"#86e6bc");
      rod(a,a,.034,i===5?"#e1fff2":"#496875");
      const t=tube(rig.scene,b[0]);
      if(b[0]>=0 && (Math.hypot(b[1]-t.y,b[2])>t.gap || b[0]>end))
        rod(b,b,.035,"#ff994c","#ffd497");
    }
    // Two short jaws terminate at the simulated tip.
    for(const sign of [-1,1]){
      const offset=sign*.012;
      const jaw=f=>actual.map((v,i)=>v+f*(points[9][i]-v)+[0,offset*cos(rig.q[1]),-offset*sin(rig.q[1])][i]);
      rod(jaw(.48),jaw(0),.007,"#f0f6ff");
    }
    ring(0,"#bdeaff",4);
    g.setLineDash([9,10]);
    path(chain(rig.goal,rig.base).map(p=>project([p.x,p.y,p.z])),null,"#fff1ab",3);
    g.setLineDash([]);
    function label(p,text,dx,dy,color){
      const [x,y]=project(p),u=x+dx,v=y+dy;
      if(x<0||x>1800||y<0||y>820)return;
      g.font="600 24px sans-serif";g.textAlign="center";
      const w=g.measureText(text).width+32;
      const left=clamp(u,w/2+5,1795-w/2),top=clamp(v,26,794);
      path([[x,y],[left,top]],null,color,1.7);
      g.fillStyle="#0d1b25ec";g.fillRect(left-w/2,top-22,w,44);
      g.fillStyle=color;g.fillText(text,left,top+8);
    }
    if(!focus)label([base,0,.18],"Go2",-230,100,"#cedfed");
    label([x0-.09,0,-.04],"Linear",-60,-100,"#d8ebfb");
    label(points[2],"Bend 1",0,104,"#57d6bf");
    label(points[7],"Bend 2",-15,128,"#bdf5cf");
    label(rings[0][24],"관 입구",0,-112,"#a8daff");
    if(rig.end||rig.wall)label(actual,rig.end?"정면 접촉":"벽 접촉",100,-82,"#ffb375");
  };
}
