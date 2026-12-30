import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {createStaticTestServer} from './static-test-server.mjs';
const built=process.argv.includes('--dist');
const server=createStaticTestServer(resolve(built?'dist':'.'),{directoryIndexes:true});
if(!built)server.prependListener('request',req=>{if(/^\/(receipts|lineage|evaluate|guides)\//.test(req.url))req.url='/web'+req.url;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const base='http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1440,height:1000},serviceWorkers:'block'}),errors=[],writes=[];
page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.method()!=='GET'&&r.method()!=='HEAD')writes.push(r.url());});
try{
 await page.goto(base+'/receipts/');await page.locator('#try-review').click();
 await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 await page.locator('#model-input').setInputFiles(['web/samples/model-changes/reference.onnx','web/samples/model-changes/extra-layer.onnx']);await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Source contracts checked'),{},{timeout:90000});
 assert.match(await page.locator('#review-output').innerText(),/matches_recorded_artifact/);assert.match(await page.locator('#review-output').innerText(),/not_bound_by_this_record/);
 assert.match(await page.locator('#review-output').innerText(),/fine_tune/);assert(await page.locator('.receipt-timeline li').count());
 for(const format of ['json','html','csv','xlsx','docx','bundle','chain']){const downloaded=page.waitForEvent('download');await page.locator('#download-'+format).click();const d=await downloaded;assert.equal(await d.failure(),null);}
 await page.locator('#standard-filter').selectOption('ai-act');assert.match(await page.locator('#review-output').innerText(),/continue to learn/);
 for(const theme of ['light','dark']){await page.evaluate(t=>document.documentElement.dataset.theme=t,theme);await page.setViewportSize({width:343,height:800});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile overflow');}
 await page.locator('#evidence-input').setInputFiles({name:'invalid.json',mimeType:'application/json',buffer:Buffer.from('{}')});await page.locator('#build-review').click();await page.waitForFunction(()=>document.querySelector('#review-status').textContent.startsWith('Select a DEEPBOM'));
 assert(await page.locator('#review-actions').isHidden(),'stale export remained');assert.equal(errors.length,0,errors.join('\n'));assert.deepEqual(writes,[],'unexpected outbound write');
 console.log('Reviewer browser: example, worker, exports, standards filter, mobile themes, malformed input, stale state and no upload passed.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
