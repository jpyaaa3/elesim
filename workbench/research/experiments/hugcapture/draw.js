const ink='#173048',blue='#2359bf',red='#be303e';
const ring=[0,2,5,10,15,20,30];
const text=(x,y,s,size=14,align='middle',fill=ink)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" fill="'+fill+'" font-size="'+size+'">'+s+'</text>';
const line=(x,y,X,Y,color='#dbe4ed')=>'<path d="M'+x+' '+y+'L'+X+' '+Y+'" stroke="'+color+'"/>';
const circle=(x,y,r,fill,stroke='none',sw=1)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+sw+'"/>';
function color(f){
 if(f<0)return '#28313f';
 let c=[[35,75,171],[43,168,203],[225,227,201],[241,142,62],[187,36,59]];
 let k=4*Math.min(1,f),i=Math.min(3,Math.floor(k));
 return 'rgb('+c[i].map((x,j)=>Math.round(x+(k-i)*(c[i+1][j]-x))).join(',')+')';
}
function frame(title,sub,inner){
 return '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="620" viewBox="0 0 720 620" font-family="DejaVu Sans, sans-serif"><rect width="720" height="620" fill="white"/>'+text(26,38,title,22,'start')+text(26,65,sub,13,'start','#506b84')+inner+'</svg>';
}
function plot(data,mode='xy',focus=data.aim,metric='min',limit=0,requireAll=false,overlay=true){
 const q=mode==='q',area=metric==='area', raw=metric==='raw';
 let a='',points=data.points.slice(),pos=p=>q?[76+(p.q[0]+95)*6.8,531-(p.q[1]+170)*34]:[76+(p.xy[0]+170)*6.8,531-(p.xy[1]-150)*2.56];
 for(let t=q?-90:-170;t<=(q?-10:-80);t+=10){
  let x=76+(t+(q?95:170))*6.8;
  a+=line(x,90,x,531)+text(x,552,t);
 }
 for(let t=q?-170:160;t<=(q?-158:320);t+=q?2:20){
  let y=531-(t+(q?170:-150))*(q?34:2.56);
  a+=line(76,y,688,y)+text(65,y+4,t,13,'end');
 }
 if(q){
  let anchors=points.filter(p=>Math.max(...p.w)===1);
  a+='<polygon points="'+anchors.map(pos).join(' ')+'" fill="none" stroke="#703aca" stroke-width="2"/>';
 }
 const value=p=>area?p.area:metric==='min'?Math.min(...p.d):raw?Math.min(...p.raw):p.d[+metric];
 // In q view coincident roots are offset horizontally so either remains selectable.
 let peers=new Map();
 for(let p of points){let k=p.q.join();if(!peers.has(k))peers.set(k,[]);peers.get(k).push(p.id)}
 points.sort((p,b)=>(p.id===focus)-(b.id===focus));
 for(let p of points){
  let [x,y]=pos(p),group=peers.get(p.q.join());
  if(q)x+=8*(group.indexOf(p.id)-(group.length-1)/2);
  let v=value(p),n=p.g.filter(g=>g>=0).length, diff=p.g.some((g,i)=>g>=0&&g!==p.p[i]);
  let pass=Math.min(...p.d)>=limit&&(!requireAll||n===97);
  let edge=overlay?(diff?'#301039':n===97?'#00855c':n?'#62748c':p.u.some(Boolean)?'#da9300':'#fff'):'#fff';
  let size=q?4.5:4;
  a+='<g data-id="'+p.id+'" opacity="'+(pass?1:.12)+'"><title>#'+p.id+' / '+v+' / '+n+' verified</title>';
  if(p.id===focus)a+=circle(x,y,9,'none',ink,2);
  a+=circle(x,y,size,color(v/(area?2827:30)),edge,overlay&&n?1.5:.55)+'</g>';
 }
 let levels=area?[0,700,1400,2100,2827]:ring;
 levels.forEach((v,i)=>{let X=100+i*(area?118:80);a+=circle(X,590,7,color(v/(area?2827:30)))+text(X+13,595,v,13,'start')});
 let label=area?'Area (mm²)':raw?'Prediction (mm)':metric==='min'?'All directions (mm)':'Direction '+(+metric*22.5)+'° (mm)';
 return frame((q?'q3 × q4   /   degrees':'X × Y   /   mm')+'     ·     '+label,
 q?'D100    /    q3 horizontal, q4 vertical    /    paired roots shown side by side':'D100    /    nominal object centers    /    tested up to 30 mm    /    no extrapolation',a);
}
function capture(p,overlay=true,extra=[]){
 let a='',cx=360,cy=320;
 for(let r of ring.slice(1))a+=circle(cx,cy,7*r,'none','#e3eaf1')+text(cx+7*r*.981,cy-7*r*.195-2,r,11);
 a+=line(120,cy,600,cy)+line(cx,86,cx,551)+text(620,325,'+X')+text(cx+26,98,'+Y');
 p.p.forEach((bad,i)=>{
  let angle=(i-1)*Math.PI/8,R=i?ring[1+Math.floor((i-1)/16)]*7:0;
  let x=cx+R*Math.cos(angle),y=cy-R*Math.sin(angle),g=p.g[i],r=R===14?2.5:R===35?5:7;
  a+='<g><title>'+R/7+' mm / '+(i?(i-1)%16*22.5:0)+'° / '+(bad?'risk':'pass')+' / '+(['unverified','held','failed'][g+1])+'</title>';
  a+=circle(x,y,r,bad?blue:red,p.u[i]&&g<0?'#e29400':'white',.6);
  if(overlay&&g>=0)a+=circle(x,y,r*.55,g?blue:red,g!==bad?'#111':'white',1.2);
  if(overlay&&g>=0&&g!==bad)a+=line(x-r,y-r,x+r,y+r,'#111')+line(x-r,y+r,x+r,y-r,'#111');
  a+='</g>';
 });
 if(overlay)for(const [r,deg,ok] of extra){let theta=deg*Math.PI/180;a+=circle(cx+7*r*Math.cos(theta),cy-7*r*Math.sin(theta),1.8,ok?"#027951":blue)}
 a+=circle(90,581,7,red)+text(105,586,'pass',14,'start')+circle(185,581,7,blue)+text(200,586,'risk',14,'start')+text(435,586,'outer: prediction   /   inner: Genesis   /   ×: mismatch',13);
 return frame('D100    /    #'+p.id+'    ·    offset XY (mm)','Nominal ('+p.xy.map(v=>v.toFixed(2)).join(', ')+') mm     /     '+p.g.filter(g=>g>=0).length+' of 97 verified',a);
}
if(typeof module!=='undefined'&&module.exports)module.exports={plot,capture};
