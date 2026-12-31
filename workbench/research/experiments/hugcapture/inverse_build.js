const fs=require('fs'),dir=process.argv[2];
const {prepare,query,raster,X,Y,W,H,palette,bucket}=require('./inverse.js');
const src=name=>fs.readFileSync(__dirname+'/'+name,'utf8');
const data=JSON.parse(fs.readFileSync(dir+'/map.json')).points;
const all=prepare(data),full=all.filter(p=>p.full);
fs.writeFileSync(dir+'/inverse.html',src('inverse.html').replace('/*ENGINE*/',()=>src('inverse.js')).replace('/*DATA*/',()=>JSON.stringify(data)));
const a=raster(full),b=raster(all),without=raster(all.filter(p=>p.key!==all[211].key));
for(const [name,s] of [['full',a],['all',b],['without212',without],['disc',raster(all,true)]]){
 const m=Math.max(...s),k=s.indexOf(m);
 console.log(name,'area',s.filter(n=>n>0).length,'many',s.filter(n=>n>1).length,'max',m,X+k%W+.5,Y-Math.floor(k/W)-.5);
}
for(const [x,y] of [[-130,235],[-140,220],[-130,250],[-125,245],[-105,200]]){
 const hits=query(all,x,y);
 console.log(x,y,hits.length,query(full,x,y).length,hits.slice(0,2).map(h=>h.p.id),Math.min(...all.map(p=>Math.hypot(p.xy[0]-x,p.xy[1]-y))));
}
let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1210" height="700" font-family="DejaVu Sans" fill="#16334b"><rect width="100%" height="100%" fill="#fff"/>';
function label(x,y,t,size=14,bold=false){svg+='<text text-anchor="middle" x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+(bold?'bold':'normal')+'">'+t+'</text>'}
label(605,36,'D100    /    Inverse capture coverage',25,true);
label(605,63,'Cylinder center in solver XY (mm)     ·     1 mm grid     ·     Estimated from 16 directions',15);
for(let j=0;j<3;j++){
 let left=66+j*398,top=128;
 label(left+150,102,['Nominal centers','81 fully sampled policies','All 323 policies'][j],18,true);
 svg+='<rect x="'+left+'" y="'+top+'" width="300" height="460" fill="'+palette[0]+'"/>';
 if(j>0){
  const values=j===1?a:b;
  for(let k=0;k<values.length;){
   let end=k+1,band=bucket(values[k]);
   while(end%W&&band===bucket(values[end]))end++;
   if(band)svg+='<rect shape-rendering="crispEdges" x="'+(left+2*(k%W))+'" y="'+(top+2*Math.floor(k/W))+'" width="'+(end-k)*2+'" height="2" fill="'+palette[band]+'"/>';
   k=end;
  }
 }
 for(let y=140;y<=340;y+=20)label(left-23,top+(Y-y)*2+5,y,13);
 for(let x=-200;x<=-60;x+=20)label(left+(x-X)*2,top+482,x,12);
 if(!j)for(let p of all)svg+='<circle cx="'+(left+2*(p.xy[0]-X))+'" cy="'+(top+2*(Y-p.xy[1]))+'" r="2.4" fill="#193f61"/>';
 const u=left+2*(-130-X),v=top+2*(Y-235);
 svg+='<circle cx="'+u+'" cy="'+v+'" r="5" fill="white" stroke="#101822" stroke-width="2"/>';
}
label(175,659,'Policies covering XY',15,true);
['0','1','2 – 4','5 – 9','10 – 19','20 – 39','40+'].forEach((n,i)=>{
 svg+='<rect x="'+(304+120*i)+'" y="642" width="26" height="22" rx="4" fill="'+palette[i]+'"/>';
 label(359+120*i,659,n,14);
});
fs.writeFileSync(dir+'/inverse.svg',svg+'</svg>');
let lines=['x_mm,y_mm,fully_sampled,all_policies,without_212'];
for(let i=0;i<a.length;i++)lines.push([X+i%W+.5,Y-Math.floor(i/W)-.5,a[i],b[i],without[i]].join(','));
fs.writeFileSync(dir+'/inverse.csv',lines.join('\n'));
