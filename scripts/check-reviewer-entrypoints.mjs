import assert from 'node:assert/strict';
import {chromium} from 'playwright';
import {resolve} from 'node:path';
import {createStaticTestServer} from './static-test-server.mjs';
const built=process.argv.includes('--dist');
const server=createStaticTestServer(resolve(built?'dist':'.'),{directoryIndexes:true});
if(!built)server.prependListener('request',req=>{if(req.url==='/'||req.url.startsWith('/?')||/^\/(search|guides|evaluate)\//.test(req.url))req.url='/web'+req.url;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const base='http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({args:['--no-sandbox']}),page=await browser.newPage({viewport:{width:1366,height:1000},serviceWorkers:'block'}),errors=[];
page.on('pageerror',e=>errors.push(e.message));page.on('dialog',d=>d.accept());
try{
 await page.goto(base+(built?'/':'/web/'));await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');
 await page.waitForFunction(()=>document.getElementById('artifactEntry').dataset.phase==='ready');await page.locator('#runAudit').click();
 await page.waitForFunction(()=>document.getElementById('artifactEntry').dataset.phase==='complete',null,{timeout:90000});
 await page.locator('[data-workflow-step="output"]').click();await page.locator('[data-module-tab="engineering_report"]').click();
 await page.locator('.individual-export-menu > summary').click();
 assert(await page.locator('#downloadTechnicalAttachment').isEnabled());
 let pending=page.waitForEvent('download',{timeout:60000});await page.locator('#downloadTechnicalAttachment').click();assert.equal(await(await pending).failure(),null);
 await page.goto(base+(built?'/?example=fine-tuned':'/web/?example=fine-tuned'));const frame=page.frameLocator('#comparisonWorkspace iframe');
 await frame.locator('#lineageRun').waitFor({timeout:60000});
 await page.waitForFunction(()=>{const d=document.querySelector('#comparisonWorkspace iframe')?.contentDocument;return d?.getElementById('lineageResult')?.hidden===false||d?.getElementById('lineageRun')?.disabled===false;},null,{timeout:90000});
 if(!await frame.locator('#lineageResult').isVisible())await frame.locator('#lineageRun').click();
 await frame.locator('#lineageChanges h3').waitFor({timeout:90000});
 pending=page.waitForEvent('download',{timeout:60000});await frame.locator('#lineageTechnicalAttachment').click();assert.equal(await(await pending).failure(),null);
 assert.deepEqual(errors,[]);console.log('Reviewer entrypoints: single analysis and two-file comparison produce real technical attachment downloads'+(built?' from bundled deployment.':'.'));
}catch(error){console.error('Entry state:',await page.locator('#entryStateLabel').textContent().catch(()=>''),'page errors:',errors);throw error;}finally{await browser.close();await new Promise(r=>server.close(r));}
