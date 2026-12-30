import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {readFile,stat} from 'node:fs/promises';
import {resolve} from 'node:path';
import {createStaticTestServer} from './static-test-server.mjs';
const root=resolve('dist');
const headers=await readFile(resolve(root,'_headers'),'utf8');
assert.match(headers,/\/web\/sw\.js\n  Service-Worker-Allowed: \//);
assert.match(headers,/Cache-Control: private, no-cache, must-revalidate, no-transform/);
const server=createStaticTestServer(root,{directoryIndexes:true,responseHeaders:{'cache-control':'private, no-cache, must-revalidate, no-transform','Service-Worker-Allowed':'/'}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.DEEPBOM_REVIEW_URL||`http://127.0.0.1:${server.address().port}`;
const browser=await chromium.launch({headless:true,args:['--no-sandbox'],ignoreDefaultArgs:['--disable-back-forward-cache']});
const page=await browser.newPage({viewport:{width:1200,height:900}}),errors=[];
page.on('pageerror',e=>errors.push(e.message));
try {
 await page.goto(base+'/');
 await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');
 await page.waitForFunction(()=>navigator.serviceWorker.controller,null,{timeout:60000});
 const registration=await page.evaluate(async()=>({script:navigator.serviceWorker.controller.scriptURL,scope:(await navigator.serviceWorker.ready).scope}));
 assert.equal(registration.script,base+'/web/sw.js');assert.equal(registration.scope,base+'/');
 await page.getByRole('button',{name:'Analyze',exact:true}).click();
 await page.waitForFunction(()=>document.body.dataset.workflowState==='audited',null,{timeout:90000});
 const before=await page.locator('#reviewSummaryPanel').textContent();
 const cancelled=page.waitForEvent('dialog').then(async d=>{assert.equal(d.type(),'beforeunload');await d.dismiss();});
 await page.locator('header a[href="/guides/"]').click({noWaitAfter:true});await cancelled;
 assert.equal(await page.locator('#reviewSummaryPanel').textContent(),before,'Cancelling navigation retains the complete result');
 page.once('dialog',d=>d.accept());await page.goto(base+'/about/');await page.goBack();
 // Empty or mislabelled input is fatal, not a retryable execution failure.
 for(const [name,buffer,expected] of [['empty.onnx',Buffer.alloc(0),/empty/i],['renamed.tflite',await readFile('web/samples/mnist-8.onnx'),/format|extension/i]]){
  await page.locator('#fileInput').setInputFiles({name,mimeType:'application/octet-stream',buffer});
  await page.waitForFunction(()=>document.body.dataset.workflowState==='error');
  assert(await page.locator('#runAudit').isDisabled());assert.match(await page.locator('#analysisPlanStatus').textContent(),expected);
 }
 for(const kind of ['evidence','optimization']){
  await page.goto(base+`/reports/${kind}/`);await page.locator('#try-example').click();
  await page.locator(kind==='evidence'?'#result':'#report-content').waitFor({state:'visible',timeout:60000});
  if(kind==='evidence'){assert.equal(await page.locator('#verdict').textContent(),'Criteria not met');await page.locator('#rows button').first().click();assert.match(await page.locator('#check-summary').textContent(),/2 → 1.*0.25.*DB-CHANGE-REGRESSION/);}
  await page.locator(kind==='evidence'?'#request-file':'#report-file').setInputFiles({name:'wrong.json',mimeType:'application/json',buffer:Buffer.from('{')});
  if(kind==='evidence')await page.locator('#run').click();
  await page.locator('[data-import-error]').waitFor();assert.match(await page.locator(kind==='evidence'?'#status':'#report-status').textContent(),/could not be opened as a DEEPBOM/);
 }
 await page.setViewportSize({width:343,height:850});
 for(const path of ['/search/','/evaluate/regulatory/','/evaluate/quality/','/get-started/']){
  await page.goto(base+path);assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),path);
  assert(await page.getByRole('button',{name:'Menu',exact:true}).isVisible(),path);
  assert(await page.locator('header').evaluate(e=>e.getBoundingClientRect().height<150),path);
  if(path.includes('regulatory'))for(const td of await page.locator('.review-table-wrap td').all()){
   assert(await td.evaluate(e=>e.getBoundingClientRect().width<=innerWidth-20));assert(await td.getAttribute('data-label'));
  }
 }
 assert.deepEqual(errors,[]);console.log('Public review paths passed: root SW, guarded navigation, invalid inputs, both report readers, 343px navigation and labelled review tables.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
