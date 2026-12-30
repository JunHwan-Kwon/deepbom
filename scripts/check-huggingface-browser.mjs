import {browserTestSite} from './browser-launch.mjs';
import { model, node, externalTensor, valueInfo } from './onnx-proto-fixture.mjs';
import assert from 'node:assert/strict';
import { readFile, mkdir } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { chromium } from 'playwright';
const site=await browserTestSite(process.argv[2]);
const base=site.url;
const output = '.local-validation/calculation-hf-usability-20261208'; await mkdir(output, { recursive: true });
const revision = 'c'.repeat(40), sha = bytes => createHash('sha256').update(bytes).digest('hex');
const onnx = await readFile('scripts/fixtures/artifact-metadata/observable.onnx');
const tensorHeader = Buffer.from(JSON.stringify({weight: {dtype: 'F32',shape:[1],data_offsets:[0,4]}}));
const prefix = Buffer.alloc(8); prefix.writeBigUInt64LE(BigInt(tensorHeader.length));
const tensor = Buffer.concat([prefix,tensorHeader,Buffer.from([0,0,128,63])]);
const config = Buffer.from(JSON.stringify({model_type:'llama',hidden_size:1,num_hidden_layers:1,num_attention_heads:1,vocab_size:1}));
const externalModel = Buffer.from(model([node('Add','add',['x','w'],['y'])],[externalTensor('w',1,[1,1],[['location','data/weights.bin'],['length','4']])],[valueInfo('x',1,[1,1])],[valueInfo('y',1,[1,1])],13));
const collections = {onnx:{'model.onnx':onnx}, external:{'model.onnx':externalModel,'data/weights.bin':Buffer.from([0,0,128,63])}, safe:{'model.safetensors':tensor,'config.json':config}, large:{'model.gguf':Buffer.alloc(1)}};
const browser = await chromium.launch({headless:true,args:['--no-sandbox']});
const page = await browser.newPage({viewport:{width:1440,height:1050}});const errors=[];
page.on('pageerror', error => errors.push(error.message));
const workers=[]; page.on('worker', worker => workers.push(worker.url()));
await page.route('https://huggingface.co/**', async route => {
 const url = new URL(route.request().url());
 if(url.pathname.includes('/test/denied/')) return route.fulfill({status:403,body:'denied'});
 if(url.pathname.includes('/test/slow/')) { await new Promise(resolve=>setTimeout(resolve,1500)); return route.fulfill({status:503,body:'slow'}).catch(()=>{}); }
 const kind=url.pathname.split('/').find(value=>Object.hasOwn(collections,value));
 assert(kind, `unexpected request ${url.pathname}`);const files=collections[kind];
 if(url.pathname.startsWith('/api/models/')) return route.fulfill({json:{id:`test/${kind}`,sha:revision,siblings:Object.entries(files).map(([rfilename,bytes])=>({rfilename,size:kind==='large'?300*1024*1024:bytes.length,lfs:{sha256:sha(bytes)}}))}});
 assert(url.pathname.includes(`/resolve/${revision}/`));const filename=decodeURIComponent(url.pathname.split(`/resolve/${revision}/`)[1]);
 assert(files[filename],filename);return route.fulfill({body:files[filename],headers:{'content-type':'application/octet-stream'}});
});
try{
 await page.goto(base,{waitUntil:'domcontentloaded'});
 async function openSourceControls(){
  const replace=page.locator('[data-review-summary-action=replace]');if(await replace.isVisible())await replace.click();
  const advanced=page.locator('.advanced-artifact-inputs');if(!await advanced.evaluate(e=>e.open))await advanced.locator('> summary').click();
  if(!await page.locator('#huggingFacePicker').evaluate(el=>el.open))await page.locator('#huggingFacePicker > summary').click();
  await page.waitForFunction(()=>document.querySelector('#huggingFacePicker')?.dataset.ready==='true');
 }
 await openSourceControls();
 async function discover(repo){await openSourceControls();await page.locator('[data-hf-input]').fill(repo);await page.locator('[data-hf-lookup]').click();await page.waitForFunction(()=>!document.querySelector('[data-hf-lookup]').disabled);}
 async function analyze(){await page.locator('[data-hf-load]').click();await page.waitForFunction(()=>/Loaded \d+ file/.test(document.querySelector('[data-hf-status]').textContent),null,{timeout:60000});await page.waitForFunction(()=>/audit run complete|Audit failed/i.test(document.querySelector('#status').textContent),null,{timeout:60000});assert.match(await page.locator('#status').textContent(),/audit run complete/i);}
 await discover('https://huggingface.co/test/onnx/blob/main/model.onnx');
 assert.match(await page.locator('[data-hf-command]').textContent(),new RegExp(revision));await analyze();
 assert(workers.filter(url=>url.includes('static-audit-worker')).length >= 2, 'ONNX preflight and analysis must use separate background workers');
 await openSourceControls();const receiptWait=page.waitForEvent('download');await page.locator('[data-hf-receipt]').click();const receiptFile=await receiptWait;
 const receipt=JSON.parse(await readFile(await receiptFile.path(),'utf8'));assert.equal(receipt.files[0].sha256,sha(onnx));assert.equal(receipt.revision,revision);
 await discover('test/external');await analyze();assert.match(await page.locator('#onnxExternalDataStatus').textContent(),/verified/i);
 await discover('test/safe');await analyze();assert.match(await page.locator('#selectedModelMeta').textContent(),/config.json/);
 await openSourceControls();const safeWait=page.waitForEvent('download');await page.locator('[data-hf-receipt]').click();const safeFile=await safeWait;const safeReceipt=JSON.parse(await readFile(await safeFile.path(),'utf8'));assert.equal(safeReceipt.files.length,2);
 await discover('test/large');assert(await page.locator('[data-hf-load]').isDisabled());assert.match(await page.locator('[data-hf-status]').textContent(),/larger than 256/);
 await discover('test/denied');assert.match(await page.locator('[data-hf-status]').textContent(),/not found, or access is required/);assert(await page.locator('[data-hf-choices]').isHidden());
 await page.locator('[data-hf-input]').fill('test/slow');await page.locator('[data-hf-lookup]').click();await page.locator('[data-hf-cancel]').click();await page.waitForFunction(()=>!document.querySelector('[data-hf-lookup]').disabled);assert.match(await page.locator('[data-hf-status]').textContent(),/Cancelled/);
 await discover('test/onnx');assert(await page.locator('[data-hf-load]').isEnabled());
 await page.setViewportSize({width:390,height:844});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'mobile overflow');
 await page.locator('#huggingFacePicker').screenshot({path:output+'/huggingface-mobile.png'});
 assert.deepEqual(errors,[]);console.log(JSON.stringify({status:'pass',onnx_analysis:true,onnx_background_preflight:true,onnx_nested_external_weights:true,safetensors_with_config:true,source_receipt:true,large_model_cli:true,gated_error:true,cancel_and_retry:true,mobile:true,pageErrors:errors}));
}finally{await browser.close();await site.close();}
