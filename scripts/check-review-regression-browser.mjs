import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {readFile} from 'node:fs/promises';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base='http://127.0.0.1:'+server.address().port,browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1280,height:900},serviceWorkers:'block'}),errors=[];page.on('pageerror',e=>errors.push(e.message));page.setDefaultNavigationTimeout(15000);page.setDefaultTimeout(30000);
await page.route('**/api/auth/**',r=>r.fulfill({status:503,json:{error:'unavailable'}}));
async function checkReportSelectionRaces(){
 for(const kind of ['evidence','optimization']){
  console.log('Checking report selection races:',kind);
  const route=`**/web/samples/${kind}-report-example.json`,sample=await readFile(`dist/web/samples/${kind}-report-example.json`);
  const input=kind==='evidence'?'#request-file':'#report-file',result=kind==='evidence'?'#result':'#report-content';
  await page.goto(base+`/reports/${kind}/`);
  await page.locator('#try-example').click();await page.locator(result).waitFor({state:'visible'});
  assert.equal(await page.locator(input).evaluate(el=>el.files[0]?.name),kind+'-example.json','example selection is absent from the file picker');
  await page.locator(input).setInputFiles({name:'selected-report.json',mimeType:'application/json',buffer:sample});
  if(kind==='evidence'){
   assert(await page.locator(result).isHidden(),'new request leaves stale evidence visible');
   await page.locator('#run').click();await page.locator(result).waitFor({state:'visible'});
   await page.locator('#evidence-files').setInputFiles({name:'selected-original.bin',mimeType:'application/octet-stream',buffer:Buffer.from('new selection')});
   assert(await page.locator(result).isHidden(),'new originals leave stale evidence visible');
  }
  // Mark completion after the fetch/blob continuations, without timing sleeps.
  await page.evaluate(()=>{
   const nativeFetch=window.fetch.bind(window);window.exampleCompleted=0;
   window.fetch=async(...args)=>{
    const response=await nativeFetch(...args);
    if(String(args[0]).includes('-report-example.json')){
     const complete=()=>setTimeout(()=>window.exampleCompleted++,0);
     if(!response.ok)complete();
     else {const blob=response.blob.bind(response);response.blob=async()=>{const value=await blob();complete();return value;};}
    }
    return response;
   };
  });
  for(const status of [200,503]){
   let receive;const received=new Promise(r=>receive=r);
   await page.route(route,r=>receive(r),{times:1});
   await page.locator('#try-example').click();let waitTimer;
   const held=await Promise.race([received,new Promise((_,reject)=>{waitTimer=setTimeout(()=>reject(Error(kind+' example request did not start')),15000);})]).finally(()=>clearTimeout(waitTimer));
   assert(await page.locator(result).isHidden(),'loading an example leaves stale results visible');
   await page.locator(input).setInputFiles({name:'invalid-new-selection.json',mimeType:'application/json',buffer:Buffer.from('{}')});
   if(kind==='evidence')await page.locator('#run').click();
   await page.locator('[data-import-error]').waitFor({state:'attached'});
   const error=await page.locator('[data-import-error] pre').textContent(),completed=await page.evaluate(()=>window.exampleCompleted);
   await held.fulfill({status,contentType:'application/json',body:status===200?sample:'{}'});
   await page.waitForFunction(n=>window.exampleCompleted>n,completed);
   assert(await page.locator(result).isHidden(),kind+' stale example replaced the selected file');
   assert.equal(await page.locator('[data-import-error] pre').count(),1,kind+' stale example cleared the selected file error');
   assert.equal(await page.locator('[data-import-error] pre').textContent(),error,kind+' stale example changed the selected file error');
  }
  // Exercise cancellation while a worker is still pending, without waiting a minute.
  await page.evaluate(()=>{
   window.pendingReportWorker=null;window.validationTimers=new Set();
   const schedule=window.setTimeout.bind(window),cancel=window.clearTimeout.bind(window);
   window.setTimeout=(fn,ms,...args)=>{const id=schedule(fn,ms,...args);if(ms===60000)window.validationTimers.add(id);return id;};
   window.clearTimeout=id=>{window.validationTimers.delete(id);return cancel(id);};
   window.Worker=class{constructor(){window.pendingReportWorker=this;}postMessage(){}terminate(){this.terminated=true;}};
  });
  await page.locator(input).setInputFiles({name:'pending-report.json',mimeType:'application/json',buffer:sample});
  if(kind==='evidence')await page.locator('#run').click();
  await page.waitForFunction(()=>window.pendingReportWorker!==null);
  if(kind==='optimization')assert.equal(await page.evaluate(()=>window.validationTimers.size),1);
  await page.locator(kind==='evidence'?'#evidence-files':input).setInputFiles([]);
  assert(await page.locator(result).isHidden(),kind+' pending validation leaves a result visible');
  assert(await page.evaluate(()=>window.pendingReportWorker.terminated),kind+' validation worker was not terminated');
  assert.equal(await page.evaluate(()=>window.validationTimers.size),0,'cancelled validation leaves its timeout running');
  if(kind==='evidence')await page.evaluate(()=>window.pendingReportWorker.onmessage({data:{}}));
 }
}
try{
 await checkReportSelectionRaces();
 await page.goto(base+'/about/');await page.goto(base+'/web/');await page.getByRole('button',{name:'Compare: fine-tuned update',exact:true}).click();
 const frame=page.frameLocator('#comparisonWorkspace iframe');await frame.locator('#lineageResult').waitFor({state:'visible',timeout:90000});
 const original=await frame.locator('#lineageConclusion').textContent();assert.equal(new URL(page.url()).hash,'#compare');
 console.log('Back from',page.url());await page.goBack();assert.equal(new URL(page.url()).pathname,'/web/');assert(await page.locator('#comparisonWorkspace').isHidden(),'Back leaves the comparison visible');
 console.log('Forward');await page.goForward();assert(await page.locator('#comparisonWorkspace').isVisible());assert.equal(await frame.locator('#lineageConclusion').textContent(),original,'Forward recomputes or discards the result');
 console.log('Back from',page.url());await page.goBack();let guarded=false;console.log('Testing departure guard');page.once('dialog',async d=>{guarded=d.type()==='beforeunload';await d.dismiss();});await page.goBack().catch(()=>{});assert(guarded,'comparison has no departure guard');assert.equal(new URL(page.url()).pathname,'/web/');
 page.on('dialog',d=>d.accept());
 for(const path of ['/web/','/search/','/receipts/','/lineage/','/guides/','/reports/evidence/']){
  await page.goto(base+path);await page.locator('header nav[data-collapsible]').waitFor({state:'attached'});
  const h=await page.locator('body>header').evaluate(el=>{const n=el.querySelector('nav[aria-label="Main navigation"]'),s=getComputedStyle(n);return {height:el.getBoundingClientRect().height,font:parseFloat(s.fontSize),width:el.getBoundingClientRect().width};});
  assert(h.font>=12,path+' small navigation');assert(h.height<=90,path+' wrapped header');console.log(path,h);
 }
 await page.goto(base+'/reports/evidence/');await page.locator('#try-example').click();await page.locator('#result').waitFor({state:'visible',timeout:90000});assert.match(await page.locator('#verdict').textContent(),/Criteria not met/);await page.locator('#run').click();await page.waitForFunction(()=>!document.getElementById('result').hidden);assert(!(await page.locator('#status').textContent()).includes('Select a request'));
 await page.setViewportSize({width:390,height:844});await page.goto(base+'/evaluate/quality/');const cells=page.locator('#risk-based-validation tbody tr:first-child td');assert.equal(await cells.count(),3);assert.deepEqual(await cells.evaluateAll(es=>es.map(e=>e.dataset.label)),['Use','Evidence to consider','Organization decision']);
 await page.goto(base+'/receipts/');assert(await page.locator('.skip-link').evaluate(el=>el.getBoundingClientRect().bottom<=0));for(const id of ['evidence-input','build-review','try-review'])assert((await page.locator('#'+id).boundingBox()).height>=44,id+' touch size');
 assert.deepEqual(errors,[]);console.log('Review regressions: comparison Back/Forward and departure guard, stable shared headers, report selection invalidation and delayed example races, example rerun, mobile table labels and receipt controls passed.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
