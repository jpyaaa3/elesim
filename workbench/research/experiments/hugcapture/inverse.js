// Inverse XY queries on the inscribed fan of contiguous successful radial samples.
const directions=Array.from({length:16},(_,i)=>[Math.cos(i*Math.PI/8),Math.sin(i*Math.PI/8)]);
function prepare(points){
 return points.map(p=>({...p,key:p.w.join(','),full:p.g.every(v=>v>=0),
   vertices:p.d.map((r,i)=>directions[i].map(t=>Math.max(0,r)*t))}));
}
function contains(p,x,y,disc=false){
 const dx=x-p.xy[0],dy=y-p.xy[1],r=Math.hypot(dx,dy);
 if(r>30+1e-8||p.d[0]<0)return false;
 if(disc)return r<=Math.min(...p.d)+1e-8;
 if(r<1e-8)return true;
 const a=(Math.atan2(dy,dx)*8/Math.PI+16)%16;
 if(Math.abs(a-Math.round(a))<1e-9)return r<=p.d[Math.round(a)%16]+1e-8;
 const i=Math.floor(a),j=(i+1)%16;
 if(!p.d[i]||!p.d[j])return false;
 const [u,v]=p.vertices[i],[s,t]=p.vertices[j];
 return dx*(t-v)+dy*(u-s)<=u*t-v*s+1e-8;
}
function query(points,x,y,disc=false){
 const matches=new Map();
 for(const p of points){
  if(!contains(p,x,y,disc))continue;
  let distance=Math.hypot(x-p.xy[0],y-p.xy[1]);
  let margin=Math.min(...p.d)-distance;
  const prev=matches.get(p.key);
  if(!prev||margin>prev.margin)matches.set(p.key,{p,distance,margin});
 }
 return [...matches.values()].sort((a,b)=>b.p.full-a.p.full||b.margin-a.margin||a.distance-b.distance);
}
const W=150,H=230,X=-205,Y=355;
function raster(points,disc=false){
 const counts=new Uint16Array(W*H),seen=new Int32Array(W*H);
 const groups=new Map();
 for(const p of points){
   if(!groups.has(p.key))groups.set(p.key,[]);
   groups.get(p.key).push(p);
 }
 let group=0;
 for(const same of groups.values()){
  group++;
  for(const p of same){
   const cx=p.xy[0]-X-.5,cy=Y-p.xy[1]-.5;
   for(let i=Math.max(0,Math.ceil(cx-30));i<=Math.min(W-1,cx+30);i++)
    for(let j=Math.max(0,Math.ceil(cy-30));j<=Math.min(H-1,cy+30);j++){
     let k=j*W+i;
     if(seen[k]!==group && contains(p,X+i+.5,Y-j-.5,disc)){
      counts[k]++;seen[k]=group;
     }
    }
  }
 }
 return counts;
}
const palette=['#edf2f6','#244caa','#347fca','#54bdbd','#e4ca75','#eb8043','#b72542'];
function bucket(n){return n===0?0:n===1?1:n<5?2:n<10?3:n<20?4:n<40?5:6}
if(typeof module!=='undefined'&&module.exports)module.exports={prepare,contains,query,raster,W,H,X,Y,palette,bucket};
