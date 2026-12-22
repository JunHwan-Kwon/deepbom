import assert from 'node:assert/strict';
import path from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';
import { chromium, webkit } from 'playwright';
import { createStaticTestServer } from './static-test-server.mjs';
const server=createStaticTestServer(path.resolve(process.argv.includes('--dist')?'dist':'.'),{directoryIndexes:true});await new Promise(r=>server.listen(0,'127.0.0.1',r));
const base=process.env.DEEPBOM_DRIFT_BASE || `http://127.0.0.1:${server.address().port}`;
const engine=process.env.DEEPBOM_DRIFT_BROWSER || 'chromium';
const browser=await (engine==='webkit'?webkit:chromium).launch({headless:true,...(engine==='webkit'?{executablePath:process.env.DEEPBOM_WEBKIT_EXECUTABLE}: {})});
const context=await browser.newContext({acceptDownloads:true,serviceWorkers:"block"});const page=await context.newPage();const errors=[],posts=[];
page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.method()==='POST')posts.push(r.url())});
await context.route('**/api/**',r=>r.fulfill({status:401,contentType:'application/json',body:'{"error":"Sign in required"}'}));
const dir=process.env.DEEPBOM_DRIFT_OUTPUT || '.local-validation/public-drift/browser';await mkdir(dir,{recursive:true});
try {
 await page.goto(base+(process.env.DEEPBOM_DRIFT_BASE?'/':'/web/'));
 await page.locator('#fileInput').setInputFiles('web/samples/mobilenet_v2_1.0_224_quant.tflite');await page.locator('#runAudit:not(:disabled)').click();await page.waitForFunction(()=>document.body.dataset.workflowState==='audited',null,{timeout:120000});
 await page.locator('[data-navigation-role=workflow][data-workflow-step=output]').click();
 await page.locator('[data-module-tab=runtime_basin]').click();
 assert.equal(await page.locator('#perturbationGrid .skeleton').count(),0);
 assert.equal(await page.locator('#runtimeBasinGrid .skeleton').count(),0);
 assert(await page.locator('#perturbationPanelAction').isVisible());
 assert.equal(await page.locator('#inputDriftResult').isVisible(),false);
 await page.locator('#perturbationPanelAction').click();
 await page.waitForFunction(()=>/complete|could not complete/.test(document.querySelector('#inputDriftStatus').textContent),null,{timeout:120000});
 assert.match(await page.locator('#inputDriftStatus').textContent(),/complete\. Two runs/);
 assert.equal(await page.locator('#authBackdrop').isVisible(),false);
 assert.equal(await page.locator('#inputDriftResult .deepbom-metric').count(),1);
 assert(!/Run Variance|Freq Profile|Position Sensitivity|passed/i.test(await page.locator('#inputDriftResult').textContent()));
 const d=page.waitForEvent('download');await page.locator('#inputDriftDownload').click();const downloaded=await d;const stream=await downloaded.createReadStream();let json='';for await(const c of stream)json+=c;const result=JSON.parse(json);
 assert.equal(result.schema,'deepbom.input_drift_observation.v1');assert.equal(result.model.sha256,'f08d447cde49b4e0446428aa921aff0a14ea589fa9c5817b31f83128e9a43c1d');
 assert.equal(result.timing.samples_per_input,1);assert(result.inputs[0].changed_values>0);assert(result.outputs[0].count>0);assert(!('severity' in result.outputs[0]));
 await page.setViewportSize({width:390,height:844});await page.locator('#themeToggle').click();assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.locator('[data-module-run-panel=runtime_basin]').screenshot({path:dir+'/'+engine+'-result.png'});
 await page.evaluate(()=>{document.querySelector('#perturbationPanelAction').click();document.querySelector('#inputDriftCancel').click();});await page.waitForFunction(()=>document.querySelector('#inputDriftStatus').textContent.startsWith('Stopped.'),null,{timeout:60000});assert.equal(await page.locator('#inputDriftDownload').isVisible(),false);
 await page.locator('#fileInput').setInputFiles('web/samples/mnist-8.onnx');await page.locator('#runAudit:not(:disabled)').click();await page.waitForFunction(()=>document.body.dataset.workflowState==='audited',null,{timeout:120000});
 assert.equal(await page.locator('#inputDriftResult').isVisible(),false);assert.equal(await page.locator('#perturbationPanelAction').isVisible(),false);assert.equal(await page.locator('#perturbationGrid .deepbom-metric').count(),0);
 assert.deepEqual(errors,[]);assert.deepEqual(posts,[]);await writeFile(dir+'/'+engine+'.json',JSON.stringify({status:'passed',base,result,errors,posts},null,2));console.log('Anonymous input drift UI passed: real MobileNet, exported observation, no upload/auth, no empty cards, cancellation, format transition and mobile dark theme.');
} catch(error) {await writeFile(dir+'/'+engine+'-error.json',JSON.stringify({error:error.message,errors,ui:await page.evaluate(()=>({note:document.querySelector('#runtimeBasinPanelNote')?.textContent,button:document.querySelector('#perturbationPanelAction')?.outerHTML,panels:[...document.querySelectorAll('[data-module-run-panel]')].map(e=>({id:e.dataset.moduleRunPanel,hidden:e.hidden,classes:e.className})),workspace:document.body.dataset.workspace})),status:await page.locator('#inputDriftStatus').textContent().catch(()=>''),result:await page.locator('#inputDriftResult').textContent().catch(()=>'' )},null,2));throw error;}
finally {await browser.close();await new Promise(r=>server.close(r));}
