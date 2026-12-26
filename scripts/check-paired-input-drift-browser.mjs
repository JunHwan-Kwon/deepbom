import assert from 'node:assert/strict';
import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';
import {chromium} from 'playwright';
import {createStaticTestServer} from './static-test-server.mjs';
import {preferredProcedureIndex} from '../web/lib/comparison-procedures.js';
const source=process.argv.includes('--source');
const server=createStaticTestServer(resolve(source?'.':'dist'),{directoryIndexes:true});
if(source)server.prependListener('request',req=>{if(/^\/(search|evaluate|guides)\//.test(req.url))req.url='/web'+req.url;});
await new Promise(r=>server.listen(0,'127.0.0.1',r));const base=process.env.LIVE_URL||'http://127.0.0.1:'+server.address().port;
const browser=await chromium.launch({headless:true,args:['--no-sandbox']});const context=await browser.newContext({serviceWorkers:'block',extraHTTPHeaders:{'x-deepbom-usage-test':'1'}});const page=await context.newPage();const errors=[],posts=[];
page.on('pageerror',e=>errors.push(e.message));page.on('request',r=>{if(r.method()!=='GET')posts.push(r.url());});
async function download(id){const pending=page.waitForEvent('download');await page.locator('#'+id).click();return readFile(await(await pending).path(),'utf8');}
try{
 await page.goto(base+'/search/?mode=compare');
 if(!source)assert(!String(await page.locator('script[type=importmap]').textContent()).includes('/node_modules/'),'deployed import maps must use vendor assets');
 await page.locator('#lineageBaseline').setInputFiles(process.env.DEEPBOM_DRIFT_REFERENCE||'web/samples/mnist-8.onnx');
 await page.locator('#lineageCandidate').setInputFiles(process.env.DEEPBOM_DRIFT_DEPLOYMENT||'web/samples/mnist-8.onnx');
 await page.locator('#lineageRun:not(:disabled)').click();
 await page.waitForFunction(()=>document.querySelector('#lineageResult').hidden===false,null,{timeout:300000});
 const suite=JSON.parse(await download('lineageSuiteDownload'));
 const expected=preferredProcedureIndex(suite.outcomes);
 assert.equal(await page.locator('#lineageDetail').inputValue(),String(expected));
 assert.equal(suite.selected_receipt,suite.entries[expected].receipt.receipt_sha256);
 const html=await download('lineageReviewDownload');assert(html.indexOf('Results for every tested procedure')<html.indexOf('1. Files and calculation'));assert(html.includes(suite.entries[expected].receipt.receipt_sha256));
 for(const [name,value]of Object.entries(JSON.parse(process.env.DEEPBOM_DRIFT_DIMENSIONS||'{}')))await page.locator('#pairedDriftDimensions label').filter({hasText:name}).locator('input').fill(String(value));
 assert.equal(await page.locator('#pairedDriftBaseline').inputValue(),'seeded');assert(await page.locator('#pairedDriftRun').isDisabled());await page.locator('#pairedDriftConfirm').check();await page.locator('#pairedDriftRun').click();
 await page.waitForFunction(()=>!document.querySelector('#pairedDriftRun').disabled,null,{timeout:180000});
 assert.match(await page.locator('#pairedDriftStatus').textContent(),/complete/);
 const result=JSON.parse(await download('pairedDriftDownload'));assert.equal(result.schema,'deepbom.paired_input_drift.v1');assert.equal(result.reference.runtime.package,'onnxruntime-web');assert(result.reference.outputs[0].real);assert(result.deployment.outputs[0].real);
 assert.equal(result.reference.model.sha256,suite.entries[expected].receipt.baseline.sha256);assert.equal(result.deployment.model.sha256,suite.entries[expected].receipt.candidate.sha256);
 assert.match(await page.locator('#pairedDriftResult > p').first().textContent(),/Baseline output/);assert.equal(result.reference.input_source,'synthetic_seeded_baseline');
 const runtimeHtml=await download('lineageReviewDownload');assert(runtimeHtml.includes('Optional paired input drift'));assert(runtimeHtml.includes(result.generated_at));
 const popupPromise=page.waitForEvent('popup');await page.locator('#lineageReviewPrint').click();const popup=await popupPromise;
 await popup.waitForLoadState('domcontentloaded');assert.match(await popup.locator('body').textContent(),/Optional paired input drift/);assert((await popup.content()).includes(suite.selected_receipt));assert.equal(await popup.locator('.procedure-results tbody tr').count(),suite.outcomes.length);
 await popup.close();
 await page.setViewportSize({width:390,height:844});await page.emulateMedia({colorScheme:'dark'});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),JSON.stringify(await page.evaluate(()=>[...document.querySelectorAll('body *')].filter(n=>n.getBoundingClientRect().right>innerWidth+1&&getComputedStyle(n).position!=='absolute').slice(0,15).map(n=>[n.tagName,n.id,n.className,n.getBoundingClientRect().right]))));
 const dir=process.env.DEEPBOM_DRIFT_OUTPUT_DIR||'.local-validation/drift-receipt-fix';await mkdir(dir,{recursive:true});await page.locator('#pairedDrift').screenshot({path:dir+'/paired-drift.png'});await writeFile(dir+'/paired-drift.json',JSON.stringify({selected:expected,outcomes:suite.outcomes,result},null,2));
 await page.locator('#pairedDriftBaseline').selectOption('zero');assert(await page.locator('#pairedDriftDownload').isHidden());assert.equal(await page.locator('#pairedDriftResult').textContent(),'');
 await page.locator('#lineageCandidate').setInputFiles({name:'replacement.onnx',mimeType:'application/octet-stream',buffer:await readFile('web/samples/mnist-8.onnx')});await page.locator('#pairedDrift').waitFor({state:'hidden'});
 assert.deepEqual(errors,[]);assert.deepEqual(posts,[]);
 console.log('Paired drift browser, exports, mobile, reset and privacy passed.');
}catch(error){console.error({error:error.message,errors,lineage:await page.locator('#lineageStatus').textContent(),drift:await page.locator('#pairedDriftStatus').textContent()});throw error;}
finally{await browser.close();await new Promise(r=>server.close(r));}
