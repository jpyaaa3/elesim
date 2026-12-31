const {plot,capture}=require('./draw.js');
const fs=require('fs'), dir=process.argv[2],data=JSON.parse(fs.readFileSync(dir+'/map.json'));
const views={xy:plot(data),q:plot(data,'q'),aim:capture(data.points[data.aim-1],true,data.extra),fragile:capture(data.points[220])};
for(const [name,svg] of Object.entries(views)) {
 if(/NaN|undefined/.test(svg))throw Error(name);
 fs.writeFileSync(dir+'/'+name+'.svg',svg);
}
