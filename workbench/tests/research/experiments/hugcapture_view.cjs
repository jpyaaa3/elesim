const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
 const root=path.resolve(process.argv[2]);
 const chromium= require(root+'/webcheck/node_modules/@sparticuz/chromium');
 const pw=require(root+'/webcheck/node_modules/playwright-core');
 const browser=await pw.chromium.launch({args:chromium.args,executablePath:await chromium.executablePath(),headless:true});
 try{
  const p=await browser.newPage({viewport:{width:1420,height:1024}});
  const errors=[];
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto('file://'+root+'/HugCapture.html');
  assert.equal(await p.locator('g[data-id]').count(),469);
  assert.equal(await p.locator('#delta g').count(),97);
  await p.selectOption('#mode','q');
  await p.selectOption('#metric','area');
  await p.locator('[data-id="221"]').dispatchEvent('click');
  assert.match(await p.innerText('#detail'),/#221/);
  await p.selectOption('#limit','20');
  await p.check('#verified');
  await p.uncheck('#overlay');
  await p.selectOption('#metric','4');
  await p.click('#best');
  assert.match(await p.innerText('#detail'),/#212/);
  assert.ok(await p.locator('g[opacity="0.12"]').count() > 0);
  assert.deepEqual(errors,[]);
  console.log('HugCapture offline controls OK');
 }finally{await browser.close()}
})()
