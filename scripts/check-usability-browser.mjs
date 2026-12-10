import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {createServer} from 'node:http';
import fs from 'node:fs/promises';
import path from 'node:path';
import {chromium} from 'playwright';
const out='.local-validation/usability-browser',root=process.cwd();
// Exercise the deployed policy, including cross-origin BOM downloads.
const headerRules=await fs.readFile(path.join(root,'dist/_headers'),'utf8');
const contentSecurityPolicy=headerRules.match(/Content-Security-Policy: ([^\n]+)/)?.[1];assert(contentSecurityPolicy,'Build the web distribution before running browser regression checks');
const server=createServer(async(req,res)=>{try{let name=decodeURIComponent(new URL(req.url,'http://local').pathname);if(name.startsWith('/api/')){res.writeHead(401,{'content-type':'application/json'});return res.end('{"error":"Sign in required"}');}if(name.endsWith('/'))name+='index.html';let file=path.join(root,name);if(!file.startsWith(root+'/'))throw Error('path');try{await fs.access(file)}catch{file=path.join(root,'web',name);try{await fs.access(file)}catch{file=path.join(root,'dist',name)}}const data=await fs.readFile(file);res.writeHead(200,{'content-security-policy':contentSecurityPolicy,'content-type':file.endsWith('.html')?'text/html':file.endsWith('.js')||file.endsWith('.mjs')?'text/javascript':file.endsWith('.css')?'text/css':file.endsWith('.json')?'application/json':file.endsWith('.wasm')?'application/wasm':'application/octet-stream'});res.end(data)}catch{res.writeHead(404);res.end('not found')}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
await fs.mkdir(out,{recursive:true});
const origin=process.argv[2]||process.env.DEEPBOM_UX_ORIGIN||`http://127.0.0.1:${server.address().port}`,browser=await chromium.launch({headless:true,args:['--no-sandbox']}),results=[];
const context=await browser.newContext({viewport:{width:1440,height:1000},acceptDownloads:true,});
await context.route(origin+'/**',route=>route.continue({headers:{...route.request().headers(),'x-deepbom-usage-test':'1'}}));
try{
 if(!process.env.ONLY_CATALOG) {
 const mobileStart=await context.newPage();await mobileStart.setViewportSize({width:390,height:844});await mobileStart.goto(origin);assert(await mobileStart.locator('#trySampleModel').evaluate(e=>e.getBoundingClientRect().bottom<=innerHeight));await mobileStart.locator('#authOpen').click();await mobileStart.locator('#authBackdrop:not([hidden])').waitFor();await mobileStart.close();results.push({test:'mobile first-screen example and sign in',passed:true});
 for(const method of ['mouse','keyboard']){const p=await context.newPage();await p.goto(origin);if(method==='mouse')await p.locator('#authOpen').click();else{await p.locator('#authOpen').focus();await p.keyboard.press('Enter');}await p.locator('#authBackdrop:not([hidden])').waitFor();results.push({test:'fresh sign in',method,passed:true});await p.close();}
 for(const file of ['gpu_partition_probe.onnx','mnist-8.onnx','mobilenet_v2_1.0_224_quant.tflite','nanofable-1m-fp16.safetensors'].filter(f=>!process.env.ONLY_FILE||f===process.env.ONLY_FILE)){
  const p=await context.newPage();p.setDefaultTimeout(20000);const errors=[];p.on('pageerror',e=>errors.push(e.message));
  await p.goto(origin);await p.locator('#fileInput').setInputFiles('web/samples/'+file);await p.locator('#runAudit:not(:disabled)').waitFor();const stagedEstimate=await p.locator('#analysisEstimate').innerText();assert.match(stagedEstimate,/sec/);await p.locator('#runAudit').click();await p.waitForFunction(()=>/complete|Audit failed/i.test(document.querySelector('#status').textContent),null,{timeout:90000});assert(!/Audit failed/i.test(await p.locator('#status').innerText()));
  assert.match(await p.locator('#analysisEstimate').innerText(),/measured$/);assert.match(await p.locator('#analysisEstimateNote').innerText(),/rendered completion/);results.push({test:'staged estimate replaced by measured full-audit time',file,staged:stagedEstimate,completed:await p.locator('#analysisEstimate').innerText(),passed:true});
  await p.locator('[data-review-summary-action=findings]').click();const ids=await p.locator('#findingsBody [data-finding-id]').evaluateAll(els=>els.map(e=>e.dataset.findingId));
  await p.locator('[data-workflow-step=input][data-navigation-role=workflow]').click();
  await p.locator('[data-review-summary-action=bom]').click();await p.locator('#bomExportVariant').waitFor({state:'visible'});await p.locator('#downloadCycloneDxEvidence').waitFor({state:'visible'});
  await p.locator('[data-module-tab=engineering_report]').click();let pending=p.waitForEvent('download');await p.locator('#downloadEvidenceJson').click();let d=await pending;const evidence=JSON.parse(await fs.readFile(await d.path(),'utf8'));assert.deepEqual(ids.sort(),evidence.findings.map(f=>f.id).sort());
  if(file.endsWith('.tflite')){
   const cli=spawnSync(process.execPath,['bin/deepbom.mjs','audit','web/samples/'+file,'--target','android_mid_a55','--format','envelope'],{encoding:'utf8',maxBuffer:32*1024*1024,timeout:60000});
   assert.equal(cli.status,0,cli.stderr);const cliEvidence=JSON.parse(cli.stdout);
   assert.equal(cliEvidence.identity.sha256,evidence.identity.sha256);
   assert.deepEqual(cliEvidence.findings,evidence.findings,'Web and CLI must emit identical findings for the same artifact and target');
   results.push({test:'web/CLI complete finding parity',file,findings:evidence.findings.length,passed:true});
  }
  if(file==='gpu_partition_probe.onnx'){assert.equal(await p.locator('#saveReportHistory').isChecked(),false);await p.locator('#saveReportHistory').check();await p.waitForFunction(async()=>{const m=await import('/web/lib/report-store.js');return (await m.listSnapshots()).length===1});await p.locator('#saveReportHistory').uncheck();await p.locator('#clearReportsBtn').click();await p.waitForFunction(async()=>{const m=await import('/web/lib/report-store.js');return (await m.listSnapshots()).length===0});results.push({test:'anonymous opt-in local history/save/delete',passed:true});}
  pending=p.waitForEvent('download');await p.locator('#downloadReviewHtml').click();d=await pending;const htmlPath=path.resolve(out,file+'.html');await d.saveAs(htmlPath);
  const offline=await context.newPage();await offline.setViewportSize({width:390,height:844});await offline.goto('file://'+htmlPath);const dimensions=await offline.evaluate(()=>({width:innerWidth,scroll:document.documentElement.scrollWidth}));assert(dimensions.scroll<=dimensions.width+1,JSON.stringify({file,...dimensions}));await offline.close();
  await p.setViewportSize({width:390,height:844});assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await p.screenshot({path:out+'/'+file+'.png',fullPage:true});assert.deepEqual(errors,[]);results.push({test:'analysis/findings/BOM/report/mobile',file,findings:ids.length,passed:true});await p.close();
 }
 }
 const p=await context.newPage();await p.goto(origin+'/evaluate/models/');await p.locator('#modelRows tr').first().waitFor();await p.locator('#modelSearch').fill('Qwen');await p.locator('#bomStandard').selectOption('spdx-3.0.1');await p.locator('#bomVariant').selectOption('extended');const url=p.url();assert(url.includes('q=Qwen')&&url.includes('variant=extended'));await p.reload();assert.equal(await p.locator('#modelSearch').inputValue(),'Qwen');assert.equal(await p.locator('#bomStandard').inputValue(),'spdx-3.0.1');
 p.on('console',msg=>console.log('catalog console',msg.text()));p.on('requestfailed',r=>console.log('catalog request failed',r.url(),r.failure()));
 const first=p.locator('#modelRows tr').first();let pending=p.waitForEvent('download');await first.getByRole('button',{name:'Download BOM',exact:true}).click();const d=await pending.catch(async e=>{console.log(await first.innerText());throw e});assert(d.suggestedFilename().endsWith('spdx-3.0.1.extended.json'));const bom=JSON.parse(await fs.readFile(await d.path(),'utf8'));assert(bom);await p.setViewportSize({width:390,height:844});assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await p.screenshot({path:out+'/model-library-mobile.png',fullPage:true});results.push({test:'model search/deep link/SPDX extended download/mobile',download:d.suggestedFilename(),passed:true});await p.close();
 console.log(JSON.stringify(results));
}finally{await fs.writeFile(out+(process.env.ONLY_CATALOG?'/catalog-results.json':'/browser-results.json'),JSON.stringify(results,null,2));await browser.close();await new Promise(r=>server.close(r));}
