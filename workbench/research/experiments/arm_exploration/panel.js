"use strict";
const el=id=>document.getElementById(id);
const render=makeView(document.querySelector("canvas"));
const {Rig,rad}=Exploration;
const keys=new Set(),buttons=[...document.querySelectorAll("[data-key]")];
let pulse=null;
let still=false,rig,paused=false,demo=false;
function cancelPulse(){if(pulse)rig.tipLoadY=0;pulse=null;}
function stop(){cancelPulse();still=false;demo=false;keys.clear();paused=true;}
function reset(){
  cancelPulse();
  still=false;demo=false;keys.clear();paused=false;
  rig=new Rig(el("scene").value,+el("roll").value,+el("drag").value,+el("wall").value);
  const profile=XM540.profiles[el("motor").value];
  if(profile)rig.drive=new XM540.Drive(rig.q,profile);
  el("registers").textContent=profile?
    "모드 5 가설 · 4,000 mA · P/I/D　"+profile.map(([p,d],i)=>
      ["Linear","Roll","Bend1","Bend2"][i]+" "+p+"/0/"+d).join("　"):"기존 등가 모델";
  el("exit").disabled=false;
}
for(const id of ["motor","roll","scene","drag","wall"])el(id).onchange=reset;
el("reset").onclick=reset;el("stop").onclick=stop;
el("exit").onclick=()=>{cancelPulse();still=false;demo=false;keys.clear();paused=false;if(rig.mode==="normal"){rig.enter();el("registers").textContent=rig.drive?"4,000 mA · 선택한 PD 복원":"기존 등가 모델";}else rig.exit();};
function press(k){cancelPulse();if(rig.mode==="explore"){still=false;demo=false;paused=false;keys.add(k);}}
for(const b of buttons){
  b.onpointerdown=e=>{b.setPointerCapture(e.pointerId);press(b.dataset.key);};
  b.onlostpointercapture=b.onpointercancel=b.onpointerup=()=>keys.delete(b.dataset.key);
}
window.onblur=stop;
document.onvisibilitychange=()=>{if(document.hidden)stop();};
window.onkeydown=e=>{
  if(e.key===" "){e.preventDefault();stop();return;}
  if(!e.repeat && !e.altKey && !e.ctrlKey && !e.metaKey && /^[wsik]$/i.test(e.key))press(e.key.toLowerCase());
};
window.onkeyup=e=>keys.delete(e.key.toLowerCase());
el("demo").onclick=()=>{
  if(demo){stop();return;}
  reset();demo=true;
};
el("pulse").onclick=()=>{
  el("roll").value="90";reset();el("close").onclick();
  pulse={speed:0,back:0,prev:Exploration.tip(rig.q,0)};
};
function pulseStep(){
  rig.tipLoadY=rig.n>=500&&rig.n<1500?5:0;
  rig.step();
  const p=Exploration.tip(rig.q,0),u=pulse.prev;
  if(rig.n>1500){
    pulse.speed=Math.max(pulse.speed,Math.hypot(p.x-u.x,p.y-u.y,p.z-u.z)/Exploration.dt);
    pulse.back=Math.max(pulse.back,-p.y*1000);
  }
  pulse.prev=p;
  if(rig.n>=3500)still=true;
}
function draw(){
  render(rig);
  el("demo").textContent=demo?"■ 중지":"▶ 진입 시연";
  const readings=[["본체 이동",rig.base*1000,"mm"],["Linear",rig.q[0]*1000,"mm"],
    ["Bend1",rig.q[2]/rad,"°"],["Bend2",rig.q[3]/rad,"°"],
    ["Linear 전류",rig.amps[0],"A"],["옆벽 반력 합",rig.wall,"N"],["정면 반력",rig.end,"N"]];
  el("data").innerHTML=readings.map(([k,v,u])=>'<div>'+k+'<b>'+v.toFixed(1)+' '+u+'</b></div>').join("");
  el("exit").disabled=!["explore","normal"].includes(rig.mode);
  el("exit").textContent=rig.mode==="normal"?"순응 켜기":"순응 해제";
  const st=el("status");st.className=rig.guard.blocked?"stop":"";
  st.textContent=still?(rig.guard.blocked?"정체 감지 · 시연 정지 · K로 팔을 당길 수 있습니다":"진입 예시 · 시연 버튼을 누르거나 직접 조작하세요"):
    demo?"진입 시연 중":paused?"입력 정지":rig.mode==="normal"?"현재 자세에서 일반 강성 복원 완료":
    rig.mode==="softening"?"현재 자세에서 순응 전환 중":rig.mode!=="explore"?"정지 후 실측 자세로 전환 중":rig.guard.blocked?
    "진행 정체 · 두 전진 입력을 모두 놓으세요. 후퇴는 가능합니다.":(rig.base>=.31||rig.base<=-.12)?"가상 본체 이동 한계 · 반대 방향을 입력하세요":"접촉 순응 · 수동 탐색";
  if(pulse)st.textContent=rig.n<500?"하중 시험 준비":rig.n<=1500?"말단에 5 N 적용 중":
    "해제 후 최고 속도 "+pulse.speed.toFixed(3)+" m/s · 반대편 변위 "+pulse.back.toFixed(2)+" mm";
  if(rig.drive && rig.mode==="normal")el("registers").textContent="일반 PD 복원 · 4,000 mA";
  for(const b of buttons)b.classList.toggle("on",keys.has(b.dataset.key));
}
reset();
if(rig.scene==="curve"){
  for(let i=0;i<6200;i++)rig.step(1,1);
  still=true;
}
let prev=performance.now(),carry=0;
function frame(now){
  if(now-prev>250 && keys.size)stop();
  carry+=Math.min(demo?125:50,now-prev);prev=now;
  while(carry>=1){
    if(demo && (rig.n>=7000 || rig.guard.blocked)){demo=false;still=true;}
    if(still){carry=0;break;}
    if(pulse){pulseStep();carry--;continue;}
    const b=demo?1:keys.has("s")?-1:+keys.has("w"),l=demo?1:keys.has("k")?-1:+keys.has("i");
    const limited=(b>0 && rig.base>=.31)||(b<0 && rig.base<=-.12);
    rig.step(limited?0:b,l,demo||keys.has("w")||keys.has("i"));carry--;
  }
  draw();requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
