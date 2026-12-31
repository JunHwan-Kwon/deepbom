import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {createStaticTestServer} from './static-test-server.mjs';
const server=createStaticTestServer(resolve('dist'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base='http://127.0.0.1:'+server.address().port,browser=await chromium.launch({headless:true,args:['--no-sandbox']});
const page=await browser.newPage({viewport:{width:1280,height:900},serviceWorkers:'block'}),errors=[];page.on('pageerror',e=>errors.push(e.message));page.setDefaultNavigationTimeout(15000);page.setDefaultTimeout(30000);
await page.route('**/api/auth/**',r=>r.fulfill({status:503,json:{error:'unavailable'}}));
try{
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
 assert.deepEqual(errors,[]);console.log('Review regressions: comparison Back/Forward and departure guard, stable shared headers, example rerun, mobile table labels and receipt controls passed.');
}finally{await browser.close();await new Promise(r=>server.close(r));}
